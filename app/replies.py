from .focus import FOCUS_PHRASES
from .protocol import INTENT_LABELS, NO_INTENT
from .reminders import REMINDER_PHRASES

# What MiniMate says for each intent. Edit freely; every phrase is synthesized once at startup.
REPLIES = {
    "check_focus_session": "Để mình kiểm tra phiên học nhé.",
    "focus_session_control": "Được rồi, mình làm ngay.",
    "greeting": "Chào bạn, mình là MiniMate!",
    "out_of_scope": "Xin lỗi, việc này mình chưa làm được.",
    # Used only when there is nothing earlier on this connection to repeat.
    "repeat_response": "Mình chưa nói gì để nhắc lại cả.",
    "schedule_reminder": "Được rồi, mình sẽ nhắc bạn.",
}
NO_INTENT_REPLY = "Xin lỗi, mình chưa nghe rõ. Bạn nói lại nhé."
QUESTION_PLACEHOLDER = "Để mình tìm nhé."
CANNED = (
    *REPLIES.values(),
    NO_INTENT_REPLY,
    QUESTION_PLACEHOLDER,
    *FOCUS_PHRASES,
    *REMINDER_PHRASES,
)
assert set(REPLIES) | {"open_question"} == set(INTENT_LABELS)


async def answer_question(transcript: str) -> str:
    # Placeholder until an LLM answers open questions.
    return QUESTION_PLACEHOLDER


async def reply_text(intent_id: int, transcript: str) -> str:
    if intent_id == NO_INTENT:
        return NO_INTENT_REPLY
    label = INTENT_LABELS[intent_id]
    if label == "open_question":
        return await answer_question(transcript)
    return REPLIES[label]
