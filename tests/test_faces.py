from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app import reminders as R
from app.faces import FACE_NAMES, reply_face
from app.focus import FocusCommand

PCM = bytes(12800)


@pytest.mark.parametrize(
    ("label", "reminder", "command", "focus", "face"),
    [
        ("greeting", None, None, None, "greeting"),
        ("open_question", None, None, None, "answer"),
        ("out_of_scope", None, None, None, "unsupported"),
        ("repeat_response", None, None, None, "repeat"),
        (None, None, None, None, "unclear"),
        ("check_focus_session", None, None, "Còn năm phút nữa nhé.", "check_focus"),
        ("focus_session_control", None, FocusCommand("start", 300), "x", "focus_start"),
        ("focus_session_control", None, FocusCommand("stop"), "x", "focus_cancel"),
        ("focus_session_control", None, FocusCommand("pause"), "x", "speaking"),
        ("focus_session_control", None, None, "Hiện chưa có phiên tập trung nào.", "unclear"),
        (
            "schedule_reminder",
            "Được rồi, mình sẽ nhắc bạn học bài lúc tám giờ tối.",
            None,
            None,
            "reminder_set",
        ),
        (
            "schedule_reminder",
            "Mình đã lưu lời nhắc học bài lúc tám giờ tối rồi.",
            None,
            None,
            "reminder_set",
        ),
        ("schedule_reminder", "Bạn có một lời nhắc: học bài.", None, None, "reminder_list"),
        ("schedule_reminder", "Mình tìm thấy hai lời nhắc: …", None, None, "reminder_list"),
        ("schedule_reminder", R.NONE_SAVED, None, None, "reminder_list"),
        ("schedule_reminder", R.DELETED, None, None, "success"),
        ("schedule_reminder", R.SKIPPED, None, None, "success"),
        ("schedule_reminder", R.KEPT, None, None, "speaking"),
        ("schedule_reminder", R.EDIT_UNSUPPORTED, None, None, "unsupported"),
        ("schedule_reminder", R.NO_TIME, None, None, "unclear"),
        (
            "schedule_reminder",
            "Xóa lời nhắc học bài nhé? Bạn nói đồng ý để xóa.",
            None,
            None,
            "unclear",
        ),
    ],
)
def test_reply_face(label, reminder, command, focus, face):
    assert reply_face(label, reminder, command, focus) == face
    assert face in FACE_NAMES


def test_face_frame_only_for_cap_face(client, service, ws_reply):
    service.classifier = Mock(threshold=None)
    service.classifier.classify.return_value = {"label": "greeting", "score": 0.97}
    service.model.transcribe.return_value = [SimpleNamespace(text="Xin chào")]
    with client.websocket_connect("/ws/asr") as ws:
        ws.send_text("CAP face")
        ws.send_bytes(PCM)
        ws.send_text("END")
        assert ws.receive_text() == "FACE greeting"  # Before any audio.
        intent, audio = ws_reply(ws)
        assert intent == "2" and audio
    with client.websocket_connect("/ws/asr") as ws:
        ws.send_bytes(PCM)
        ws.send_text("END")
        assert ws_reply(ws)[0] == "2"
