import re
import unicodedata
from dataclasses import dataclass

DEFAULT_FOCUS_SECONDS = 300
MAX_FOCUS_SECONDS = 3600  # Mirrored by the sketch's FOCUS_MAX_SECONDS.
FOCUS_INTENTS = ("check_focus_session", "focus_session_control")

NO_SESSION = "Hiện chưa có phiên tập trung nào."
ALREADY_PAUSED = "Phiên đã tạm dừng rồi."
ALREADY_RUNNING = "Phiên đang chạy rồi."
PAUSED = "Đã tạm dừng."
RESUMED = "Tiếp tục nào."
CANCELLED = "Đã hủy phiên tập trung."
TIME_UNCLEAR = "Mình chưa nghe rõ thời gian. Bạn nói lại nhé."
TOO_LONG = "Mình chỉ đặt được tối đa một giờ thôi."
ALMOST_DONE = "Sắp hết giờ rồi."
FOCUS_PHRASES = (
    NO_SESSION,
    ALREADY_PAUSED,
    ALREADY_RUNNING,
    PAUSED,
    RESUMED,
    CANCELLED,
    TIME_UNCLEAR,
    TOO_LONG,
    ALMOST_DONE,
)

DIGITS = {
    "không": 0,
    "một": 1,
    "mốt": 1,
    "hai": 2,
    "ba": 3,
    "bốn": 4,
    "tư": 4,
    "năm": 5,
    "lăm": 5,
    "sáu": 6,
    "bảy": 7,
    "tám": 8,
    "chín": 9,
}
HOUR_UNITS = {"giờ", "tiếng", "h"}
MINUTE_UNITS = {"phút", "p", "ph", "phut"}
SECOND_UNITS = {"giây", "s"}
UNIT_SECONDS = {
    **dict.fromkeys(HOUR_UNITS, 3600),
    **dict.fromkeys(MINUTE_UNITS, 60),
    **dict.fromkeys(SECOND_UNITS, 1),
}
PAUSE_WORDS = ("tạm dừng", "tạm ngưng", "tạm nghỉ", "pause")
RESUME_WORDS = ("tiếp tục", "chạy tiếp", "làm tiếp", "học tiếp", "resume")
STOP_WORDS = ("dừng", "ngưng", "kết thúc", "hủy", "huỷ", "tắt", "thôi", "xong", "stop", "cancel")


@dataclass(frozen=True)
class FocusCommand:
    action: str  # start, pause, resume, stop, or unclear (a time unit with no readable number).
    seconds: int | None = None

    def wire(self) -> str:
        if self.action == "start":
            return f"FOCUS start {self.seconds}"
        return f"FOCUS {self.action}"


@dataclass(frozen=True)
class FocusState:
    kind: str  # idle, running, or paused.
    remaining: int


def parse_state(text: str) -> FocusState | None:
    """Parses the device's `FOCUS <idle|running|paused> <seconds>` frame."""
    parts = text.split()
    if len(parts) != 3 or parts[0] != "FOCUS" or parts[1] not in ("idle", "running", "paused"):
        return None
    if not parts[2].isdigit():
        return None
    return FocusState(parts[1], int(parts[2]))


def words(transcript: str) -> list[str]:
    text = unicodedata.normalize("NFC", transcript).lower()
    text = re.sub(r"(\d)([^\W\d_])", r"\1 \2", text)
    return re.sub(r"[^\w\s]|_", " ", text).split()


def read_number(tokens: list[str], i: int) -> tuple[int, int] | None:
    """Reads a Vietnamese number word or digits at tokens[i]. Returns (value, next index)."""
    token = tokens[i]
    if token.isdigit():
        return int(token), i + 1
    nxt = tokens[i + 1] if i + 1 < len(tokens) else ""
    if token == "mười":
        if nxt in DIGITS and nxt not in ("không", "tư"):
            return 10 + DIGITS[nxt], i + 2
        return 10, i + 1
    if token in DIGITS and nxt == "mươi":
        value = DIGITS[token] * 10
        last = tokens[i + 2] if i + 2 < len(tokens) else ""
        if last in DIGITS and last != "không":
            return value + DIGITS[last], i + 3
        return value, i + 2
    if token in DIGITS and token not in ("mốt", "lăm"):
        return DIGITS[token], i + 1
    return None


def read_duration(tokens: list[str]) -> tuple[int | None, bool]:
    """Returns (seconds or None, whether a time unit was spoken)."""
    total, found, i = 0, False, 0
    spoke_unit = any(token in UNIT_SECONDS for token in tokens)
    while i < len(tokens):
        token = tokens[i]
        if token == "nửa" and i + 1 < len(tokens) and tokens[i + 1] in HOUR_UNITS:
            total, found, i = total + 1800, True, i + 2
            continue
        number = read_number(tokens, i)
        if number and number[1] < len(tokens) and tokens[number[1]] in UNIT_SECONDS:
            value, unit_at = number
            unit = tokens[unit_at]
            total += value * UNIT_SECONDS[unit]
            found, i = True, unit_at + 1
            if unit in HOUR_UNITS and i < len(tokens) and tokens[i] == "rưỡi":
                total, i = total + 1800, i + 1
            continue
        i += 1
    return (total if found else None), spoke_unit


def parse_command(transcript: str) -> FocusCommand:
    tokens = words(transcript)
    text = " ".join(tokens)
    if any(phrase in text for phrase in PAUSE_WORDS):
        return FocusCommand("pause")
    if any(phrase in text for phrase in RESUME_WORDS):
        return FocusCommand("resume")
    if any(phrase in text for phrase in STOP_WORDS):
        return FocusCommand("stop")
    seconds, spoke_unit = read_duration(tokens)
    if seconds is None and spoke_unit:
        return FocusCommand("unclear")
    return FocusCommand("start", seconds if seconds else DEFAULT_FOCUS_SECONDS)


def say_number(n: int) -> str:
    """Spells 0 to 59 in Vietnamese so TTS doesn't depend on reading digits."""
    ones = ("không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín")
    if n < 10:
        return ones[n]
    tens, unit = divmod(n, 10)
    head = "mười" if tens == 1 else f"{ones[tens]} mươi"
    if unit == 0:
        return head
    tail = {1: "mốt" if tens > 1 else "một", 4: "bốn" if tens == 1 else "tư", 5: "lăm"}
    return f"{head} {tail.get(unit, ones[unit])}"


def say_duration(seconds: int) -> str:
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    parts = []
    if hours:
        parts.append(f"{say_number(hours)} giờ")
    if minutes:
        parts.append(f"{say_number(minutes)} phút")
    if secs:
        parts.append(f"{say_number(secs)} giây")
    return " ".join(parts) or "không giây"


def focus_reply(
    label: str, transcript: str, state: FocusState | None, fallback: str
) -> tuple[str, FocusCommand | None]:
    """The spoken reply for a focus intent, and the command to send the device, if any.

    state is what the device last reported, or None if it never did. fallback is the fixed reply
    for that case.
    """
    if label == "check_focus_session":
        if state is None:
            return fallback, None
        if state.kind == "idle":
            return NO_SESSION, None
        if state.remaining < 1:
            return ALMOST_DONE, None
        left = say_duration(state.remaining)
        if state.kind == "paused":
            return f"Đang tạm dừng, còn {left} nữa.", None
        return f"Còn {left} nữa nhé.", None
    command = parse_command(transcript)
    if command.action == "unclear":
        return TIME_UNCLEAR, None
    if command.action == "start":
        if command.seconds > MAX_FOCUS_SECONDS:
            return TOO_LONG, None
        return f"Được rồi, bắt đầu {say_duration(command.seconds)}.", command
    if state is None:
        return fallback, command
    if state.kind == "idle":
        return NO_SESSION, None
    if command.action == "pause":
        return (ALREADY_PAUSED, None) if state.kind == "paused" else (PAUSED, command)
    if command.action == "resume":
        return (ALREADY_RUNNING, None) if state.kind == "running" else (RESUMED, command)
    return CANCELLED, command
