import asyncio
import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import tts
from app.config import Settings
from app.main import app
from app.protocol import INTENT_IDS, NO_INTENT, REPLY_MAX_SECONDS
from app.replies import CANNED, NO_INTENT_REPLY, QUESTION_PLACEHOLDER, REPLIES, reply_text
from app.tts import TTSService

PCM = bytes(12800)
# Captured at import, before conftest replaces TTSService.load with a fake for every test.
REAL_LOAD = TTSService.__dict__["load"].__func__


class Voice:
    def __init__(self, samples, rate=22050):
        self.config = SimpleNamespace(sample_rate=rate)
        self.samples = samples

    def synthesize(self, text):
        yield SimpleNamespace(audio_int16_array=self.samples)


def test_synthesize_resamples_to_16k_with_headroom():
    pcm = TTSService(Voice(np.full(22050, 10000, np.int16))).synthesize("x")
    audio = np.frombuffer(pcm, "<i2")
    assert len(audio) == 16000
    assert abs(int(np.median(audio)) - 8000) <= 1


def test_synthesize_caps_reply_and_handles_silence():
    long = Voice(np.ones(16000 * (REPLY_MAX_SECONDS + 2), np.int16), rate=16000)
    assert len(TTSService(long).synthesize("x")) == REPLY_MAX_SECONDS * 32000
    empty = SimpleNamespace(config=SimpleNamespace(sample_rate=16000), synthesize=lambda t: [])
    assert TTSService(empty).synthesize("") == b""


def test_speak_uses_cache_for_canned_phrases():
    service = TTSService(Voice(np.ones(100, np.int16), rate=16000))
    service.cache["cached"] = b"\x01\x00"
    assert asyncio.run(service.speak("cached")) == (b"\x01\x00", 0.0)
    pcm, seconds = asyncio.run(service.speak("new"))
    assert len(pcm) == 200 and seconds >= 0


def test_load_synthesizes_every_canned_reply(monkeypatch, tmp_path):
    model = tmp_path / "v.onnx"
    model.touch()
    (tmp_path / "v.onnx.json").touch()
    piper = pytest.importorskip("piper")
    loader = Mock(return_value=Voice(np.ones(5, np.int16)))
    monkeypatch.setattr(piper.PiperVoice, "load", loader)
    service = REAL_LOAD(TTSService, str(model))
    loader.assert_called_once_with(model, tmp_path / "v.onnx.json")
    assert set(service.cache) == set(CANNED)


def test_voice_files(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(
        "huggingface_hub.hf_hub_download", lambda repo, name: calls.append((repo, name)) or name
    )
    _, config = tts.voice_files("vi_VN-25hours_single-low")
    assert calls == [
        (tts.VOICE_REPO, "vi/vi_VN/25hours_single/low/vi_VN-25hours_single-low.onnx"),
        (tts.VOICE_REPO, "vi/vi_VN/25hours_single/low/vi_VN-25hours_single-low.onnx.json"),
    ]
    assert config.name == "vi_VN-25hours_single-low.onnx.json"
    assert tts.voice_files("vi_VN-vivos-x_low")[0].parent.as_posix() == "vi/vi_VN/vivos/x_low"
    with pytest.raises(ValueError, match="needs"):
        tts.voice_files(str(tmp_path / "missing.onnx"))
    with pytest.raises(ValueError, match="Piper voice name"):
        tts.voice_files("vais1000")


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [("TTS_ENABLED", "maybe", "TTS_ENABLED"), ("TTS_VOICE", "vais1000", "TTS_VOICE")],
)
def test_settings_reject_bad_tts_config(monkeypatch, key, value, message):
    monkeypatch.setenv(key, value)
    with pytest.raises(ValueError, match=message):
        Settings.load()


def test_settings_defaults(monkeypatch):
    settings = Settings.load()
    assert (settings.tts_enabled, settings.tts_voice) == (True, "vi_VN-vais1000-medium")
    monkeypatch.setenv("TTS_ENABLED", "false")
    monkeypatch.setenv("TTS_VOICE", "~/voices/v.onnx")
    settings = Settings.load()
    assert not settings.tts_enabled and settings.tts_voice.endswith("/voices/v.onnx")


def test_reply_text():
    assert asyncio.run(reply_text(NO_INTENT, "")) == NO_INTENT_REPLY
    assert asyncio.run(reply_text(INTENT_IDS["open_question"], "Vì sao?")) == QUESTION_PLACEHOLDER
    assert asyncio.run(reply_text(INTENT_IDS["greeting"], "")) == REPLIES["greeting"]


def classify(service, label):
    service.classifier = Mock(threshold=None)
    service.classifier.classify.return_value = {"label": label, "score": 0.9}


def test_repeat_replays_the_last_reply_on_this_connection(client, service, ws_reply, speech):
    with client.websocket_connect("/ws/asr") as ws:
        classify(service, "repeat_response")
        ws.send_bytes(PCM)
        ws.send_text("END")
        assert ws_reply(ws) == ("5", speech(REPLIES["repeat_response"]))
        classify(service, "open_question")
        ws.send_bytes(PCM)
        ws.send_text("END")
        assert ws_reply(ws) == ("3", speech(QUESTION_PLACEHOLDER))
        classify(service, "repeat_response")
        ws.send_bytes(PCM)
        ws.send_text("END")
        assert ws_reply(ws) == ("5", speech(QUESTION_PLACEHOLDER))
    with client.websocket_connect("/ws/asr") as ws:
        ws.send_bytes(PCM)
        ws.send_text("END")
        assert ws_reply(ws) == ("5", speech(REPLIES["repeat_response"]))


def test_tts_failure_still_sends_the_intent(client, service, ws_reply, monkeypatch):
    classify(service, "greeting")
    monkeypatch.setattr(app.state.tts, "speak", Mock(side_effect=RuntimeError("voice")))
    with client.websocket_connect("/ws/asr", subprotocols=["asr-json"]) as ws:
        ws.send_bytes(PCM)
        ws.send_text("END")
        text, audio = ws_reply(ws)
    assert audio == b"" and json.loads(text)["reply"] is None
    (clip,) = client.get("/dashboard/recordings").json()
    assert not clip["has_reply"]
    assert client.get(f"/dashboard/recordings/{clip['id']}.wav?reply=true").status_code == 404


def test_tts_disabled_echoes_filtered_audio(monkeypatch, service, ws_reply):
    monkeypatch.setenv("TTS_ENABLED", "false")
    load = Mock()
    monkeypatch.setattr(TTSService, "load", load)
    monkeypatch.setattr("app.asr.ASRService.load", lambda settings: service)
    with TestClient(app) as client, client.websocket_connect("/ws/asr") as ws:
        ws.send_bytes(PCM)
        ws.send_text("END")
        assert ws_reply(ws) == ("-1", PCM)
    load.assert_not_called()


def test_tts_load_failure_aborts_startup(monkeypatch, service):
    monkeypatch.setattr("app.asr.ASRService.load", lambda settings: service)
    monkeypatch.setattr(TTSService, "load", Mock(side_effect=RuntimeError("no voice")))
    with pytest.raises(RuntimeError, match="no voice"), TestClient(app):
        pass
    assert service.model is None
