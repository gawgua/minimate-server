from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app.focus import (
    ALMOST_DONE,
    CANCELLED,
    NO_SESSION,
    PAUSED,
    RESUMED,
    TIME_UNCLEAR,
    TOO_LONG,
    FocusCommand,
    FocusState,
    focus_reply,
    parse_command,
    parse_state,
    say_duration,
    say_number,
)
from app.replies import CANNED, REPLIES

PCM = bytes(12800)
FALLBACK = REPLIES["focus_session_control"]


@pytest.mark.parametrize(
    ("said", "seconds"),
    [
        ("bắt đầu 25 phút", 1500),
        ("đặt hai mươi lăm phút", 1500),
        ("25phút", 1500),
        ("mười lăm phút", 900),
        ("mười phút", 600),
        ("mười một phút", 660),
        ("hai mươi mốt phút", 1260),
        ("hai mươi tư phút", 1440),
        ("bốn mươi lăm phút", 2700),
        ("năm phút", 300),
        ("ba mươi giây", 30),
        ("một tiếng", 3600),
        ("1 giờ", 3600),
        ("một tiếng rưỡi", 5400),
        ("nửa tiếng", 1800),
        ("một tiếng ba mươi phút", 5400),
        ("Bắt đầu 10 phút nhé!", 600),
        ("bắt đầu phiên tập trung", 300),
        ("hai tiếng", 7200),
    ],
)
def test_start(said, seconds):
    assert parse_command(said) == FocusCommand("start", seconds)


@pytest.mark.parametrize(
    ("said", "action"),
    [
        ("tạm dừng", "pause"),
        ("tạm dừng phiên học đi", "pause"),
        ("tiếp tục", "resume"),
        ("chạy tiếp nào", "resume"),
        ("dừng lại", "stop"),
        ("hủy phiên tập trung", "stop"),
        ("kết thúc", "stop"),
    ],
)
def test_actions(said, action):
    assert parse_command(said) == FocusCommand(action)


def test_unreadable_time():
    assert parse_command("đặt phút").action == "unclear"


def test_wire():
    assert FocusCommand("start", 300).wire() == "FOCUS start 300"
    assert FocusCommand("pause").wire() == "FOCUS pause"


def test_state():
    assert parse_state("FOCUS running 750") == FocusState("running", 750)
    assert parse_state("FOCUS idle 0") == FocusState("idle", 0)
    for bad in ("FOCUS", "FOCUS running", "FOCUS running x", "FOCUS later 5", "FOCUS idle 0 1"):
        assert parse_state(bad) is None


@pytest.mark.parametrize(
    ("n", "said"),
    [
        (0, "không"),
        (5, "năm"),
        (10, "mười"),
        (11, "mười một"),
        (14, "mười bốn"),
        (15, "mười lăm"),
        (20, "hai mươi"),
        (21, "hai mươi mốt"),
        (24, "hai mươi tư"),
        (25, "hai mươi lăm"),
        (45, "bốn mươi lăm"),
        (59, "năm mươi chín"),
    ],
)
def test_say_number(n, said):
    assert say_number(n) == said


def test_say_duration():
    assert say_duration(300) == "năm phút"
    assert say_duration(3600) == "một giờ"
    assert say_duration(750) == "mười hai phút ba mươi giây"
    assert say_duration(3600 + 15 * 60 + 30) == "một giờ mười lăm phút ba mươi giây"


def reply(label, said, state):
    return focus_reply(label, said, state, REPLIES[label])


def test_start_reply():
    text, command = reply("focus_session_control", "bắt đầu 25 phút", None)
    assert text == "Được rồi, bắt đầu hai mươi lăm phút."
    assert command == FocusCommand("start", 1500)
    # Starting again replaces a running session.
    assert reply("focus_session_control", "năm phút", FocusState("running", 90))[1] is not None


def test_start_limits():
    assert reply("focus_session_control", "hai tiếng", None) == (TOO_LONG, None)
    assert reply("focus_session_control", "một tiếng", None)[1] == FocusCommand("start", 3600)
    assert reply("focus_session_control", "đặt phút", None) == (TIME_UNCLEAR, None)


def test_control_follows_device_state():
    running, paused, idle = (FocusState(k, 600) for k in ("running", "paused", "idle"))
    assert reply("focus_session_control", "tạm dừng", running) == (PAUSED, FocusCommand("pause"))
    assert reply("focus_session_control", "tiếp tục", paused) == (RESUMED, FocusCommand("resume"))
    assert reply("focus_session_control", "hủy", running) == (CANCELLED, FocusCommand("stop"))
    assert reply("focus_session_control", "hủy", paused) == (CANCELLED, FocusCommand("stop"))
    for said in ("tạm dừng", "tiếp tục", "hủy"):
        assert reply("focus_session_control", said, idle) == (NO_SESSION, None)
    assert reply("focus_session_control", "tạm dừng", paused)[1] is None
    assert reply("focus_session_control", "tiếp tục", running)[1] is None


def test_control_without_state_uses_fixed_reply():
    assert reply("focus_session_control", "hủy", None) == (FALLBACK, FocusCommand("stop"))


def test_check_reply():
    fixed = REPLIES["check_focus_session"]
    assert reply("check_focus_session", "còn bao lâu", None) == (fixed, None)
    assert reply("check_focus_session", "", FocusState("idle", 0)) == (NO_SESSION, None)
    assert reply("check_focus_session", "", FocusState("running", 750)) == (
        "Còn mười hai phút ba mươi giây nữa nhé.",
        None,
    )
    assert reply("check_focus_session", "", FocusState("paused", 300)) == (
        "Đang tạm dừng, còn năm phút nữa.",
        None,
    )
    assert reply("check_focus_session", "", FocusState("running", 0)) == (ALMOST_DONE, None)


def test_fixed_phrases_are_pre_synthesized():
    for phrase in (NO_SESSION, PAUSED, RESUMED, CANCELLED, TIME_UNCLEAR, TOO_LONG, ALMOST_DONE):
        assert phrase in CANNED


def converse(client, service, speech, said, label, sends, caps=True):
    """Runs one recording through a device-style connection. Returns (texts, audio)."""
    service.model.transcribe.return_value = [
        SimpleNamespace(text=f"language Vietnamese<asr_text>{said}")
    ]
    ids = {"check_focus_session": 0, "focus_session_control": 1}
    classifier = Mock(threshold=None)
    classifier.classify.return_value = {"id": ids[label], "label": label, "score": 0.9}
    service.classifier = classifier
    texts, audio = [], bytearray()
    with client.websocket_connect("/ws/asr") as ws:
        if caps:
            ws.send_text("CAP focus")
        for frame in sends:
            ws.send_text(frame)
        ws.send_bytes(PCM)
        ws.send_text("END")
        while True:
            message = ws.receive()
            if "bytes" in message and message["bytes"] is not None:
                audio.extend(message["bytes"])
                continue
            texts.append(message["text"])
            if message["text"].lstrip("-").isdigit():
                return texts, bytes(audio)


def test_start_sends_command_before_audio(client, service, speech):
    texts, audio = converse(
        client, service, speech, "bắt đầu hai mươi lăm phút", "focus_session_control",
        ["FOCUS idle 0"],
    )  # fmt: skip
    assert texts == ["FOCUS start 1500", "1"]
    assert audio == speech("Được rồi, bắt đầu hai mươi lăm phút.")


def test_check_uses_reported_state(client, service, speech):
    texts, audio = converse(
        client, service, speech, "còn bao lâu", "check_focus_session", ["FOCUS running 750"]
    )
    assert texts == ["0"]
    assert audio == speech("Còn mười hai phút ba mươi giây nữa nhé.")


def test_device_without_capability_gets_only_the_old_frames(client, service, speech):
    texts, audio = converse(
        client, service, speech, "bắt đầu năm phút", "focus_session_control", [], caps=False
    )
    assert texts == ["1"]
    assert audio == speech(FALLBACK)


def test_no_command_when_nothing_to_do(client, service, speech):
    texts, audio = converse(
        client, service, speech, "tạm dừng", "focus_session_control", ["FOCUS idle 0"]
    )
    assert texts == ["1"]
    assert audio == speech(NO_SESSION)
