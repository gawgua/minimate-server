"""Which of the device's 16 expressions (minimate_expr_v6.h) goes with a reply.

Sent as `FACE <name>` before the reply audio, only to devices that sent `CAP face`. Without it the
device picks a face from the intent ID alone.
"""

from . import reminders as R

FACE_NAMES = (
    "idle",
    "listening",
    "processing",
    "speaking",
    "error",
    "greeting",
    "success",
    "focus_start",
    "focus_cancel",
    "check_focus",
    "reminder_set",
    "reminder_list",
    "repeat",
    "answer",
    "unclear",
    "unsupported",
)
INTENT_FACES = {
    "check_focus_session": "check_focus",
    "focus_session_control": "speaking",
    "greeting": "greeting",
    "open_question": "answer",
    "out_of_scope": "unsupported",
    "repeat_response": "repeat",
    "schedule_reminder": "reminder_set",
}
FOCUS_FACES = {"start": "focus_start", "stop": "focus_cancel"}


def reminder_face(text: str) -> str:
    if text.startswith(("Được rồi, mình sẽ nhắc", "Mình đã lưu")):
        return "reminder_set"
    if text.startswith(("Bạn có ", "Mình tìm thấy")) or text in (R.NONE_SAVED, R.NONE_THAT_DAY):
        return "reminder_list"
    if text in (R.DELETED, R.SKIPPED):
        return "success"
    if text in (R.KEPT, R.DRAFT_CANCELLED):
        return "speaking"
    if text in (R.EDIT_UNSUPPORTED, R.NEGATED):
        return "unsupported"
    return "unclear"  # A question back to the user, or a time or name it could not use.


def reply_face(label: str | None, reminder_text: str | None, command, focus_text) -> str:
    """The face for one reply, from the strongest evidence of what happened."""
    if reminder_text is not None:
        return reminder_face(reminder_text)
    if command is not None:
        return FOCUS_FACES.get(command.action, "speaking")
    if focus_text is not None and label != "check_focus_session":
        return "unclear"  # No session to act on, or a time it could not read.
    return INTENT_FACES.get(label, "unclear")
