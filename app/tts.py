import asyncio
import logging
import time
from math import gcd
from pathlib import Path

import numpy as np

from .config import RATE, VOICE_NAME
from .protocol import REPLY_MAX_SECONDS
from .replies import CANNED
from .tts_text import spoken

log = logging.getLogger(__name__)

VOICE_REPO = "rhasspy/piper-voices"
# Piper normalizes to full scale. Leave headroom for resampling overshoot and the amplifier.
GAIN = 0.8


def voice_files(voice: str) -> tuple[Path, Path]:
    """A local .onnx path (with its .onnx.json beside it), or a voice name from VOICE_REPO."""
    path = Path(voice).expanduser()
    if path.suffix == ".onnx":
        config = path.with_name(path.name + ".json")
        if not path.is_file() or not config.is_file():
            raise ValueError(f"TTS voice needs {path.name} and {config.name}")
        return path, config
    match = VOICE_NAME.fullmatch(voice)
    if not match:
        raise ValueError("TTS_VOICE must be a Piper voice name or a local .onnx file")
    from huggingface_hub import hf_hub_download

    folder = "/".join(
        (match["lang"], f"{match['lang']}_{match['region']}", match["dataset"], match["quality"])
    )
    # hf_hub_download falls back to the cache when offline or when the Hub is unreachable.
    model = hf_hub_download(VOICE_REPO, f"{folder}/{voice}.onnx")
    return Path(model), Path(hf_hub_download(VOICE_REPO, f"{folder}/{voice}.onnx.json"))


class TTSService:
    def __init__(self, voice):
        self.voice = voice
        self.cache: dict[str, bytes] = {}

    @classmethod
    def load(cls, voice: str):
        from piper import PiperVoice

        model, config = voice_files(voice)
        log.info("Loading TTS voice %s", model.name)
        service = cls(PiperVoice.load(model, config))
        start = time.perf_counter()
        for text in CANNED:
            service.cache[text] = service.synthesize(text)
        log.info("Synthesized %d canned replies in %.3fs", len(CANNED), time.perf_counter() - start)
        return service

    def synthesize(self, text: str) -> bytes:
        # Numbers, times and symbols as words, so Piper says them the same way every time.
        chunks = [chunk.audio_int16_array for chunk in self.voice.synthesize(spoken(text))]
        if not chunks:
            return b""
        audio = np.concatenate(chunks).astype(np.float32) * GAIN
        rate = self.voice.config.sample_rate
        if rate != RATE:
            from scipy.signal import resample_poly

            step = gcd(RATE, rate)
            audio = resample_poly(audio, RATE // step, rate // step)
        limit = REPLY_MAX_SECONDS * RATE
        if len(audio) > limit:
            log.warning("Reply is %.1fs; cut to %ds", len(audio) / RATE, REPLY_MAX_SECONDS)
            audio = audio[:limit]
        return np.clip(np.round(audio), -32768, 32767).astype("<i2").tobytes()

    async def speak(self, text: str) -> tuple[bytes, float]:
        """PCM16 at RATE, and the seconds spent synthesizing (0 for a cached phrase)."""
        if text in self.cache:
            return self.cache[text], 0.0
        start = time.perf_counter()
        pcm = await asyncio.to_thread(self.synthesize, text)
        return pcm, time.perf_counter() - start
