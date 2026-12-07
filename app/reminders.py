"""Reminder dialogue: Joint v3 sub-action and slots in, a stored reminder and a spoken reply out.

The model finds what to do (create, lookup, delete) and the task. Dates and times are read
from the transcript with fixed rules, so a wrong guess never becomes a wrong alarm.
"""

import re
import unicodedata
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

from .focus import read_number, say_number, words
from .storage import Reminder, ReminderStore

REMINDER_INTENT = "schedule_reminder"
LIST_LIMIT = 3

# Hours each spoken period may mean. Shared boundaries may be named by either neighbour.
PERIOD_HOURS = {
    "sáng": frozenset(range(1, 12)),
    "trưa": frozenset((11, 12, 13)),
    "chiều": frozenset(range(13, 19)),
    "tối": frozenset(range(18, 23)),
    "đêm": frozenset((22, 23, 0, 1, 2, 3)),
}
PERIOD_ALIASES = {"khuya": "đêm"}
WEEKDAYS = {"hai": 0, "ba": 1, "tư": 2, "bốn": 2, "năm": 3, "sáu": 4, "bảy": 5}
CLOCK_UNITS = ("giờ", "h")
RELATIVE_UNITS = {"phút": 60, "p": 60, "tiếng": 3600, "giờ": 3600, "h": 3600}
YES = {"đồng ý", "có", "ừ", "ok", "okay", "vâng", "đúng", "đúng rồi", "xóa đi", "xoá đi", "được"}
NO = {"không", "thôi", "đừng", "giữ lại", "khỏi", "bỏ qua"}
ONE_TIME = ("lần này", "lần tới", "lần đó", "lần sau", "lần gần nhất", "chỉ lần", "một lần")
WHOLE_SERIES = ("cả lịch", "cả chuỗi", "tất cả", "hủy hết", "xóa hết", "luôn", "cả", "toàn bộ")
DRAFT_SECONDS = 120  # A half-finished reminder waits this long for the missing part.
CHOICE_LIMIT = 5

CREATED = "Được rồi, mình sẽ nhắc bạn {task} {when}."
DUPLICATE = "Mình đã lưu lời nhắc {task} {when} rồi."
NO_TASK = "Bạn muốn mình nhắc việc gì?"
NO_TIME = "Bạn muốn mình nhắc lúc mấy giờ?"
PAST = "Thời điểm đó đã qua rồi. Bạn muốn nhắc lúc nào khác?"
PERIOD_MISMATCH = "Giờ đó không khớp với buổi bạn nói. Bạn nói lại giờ nhé."
BAD_DATE = "Ngày đó không hợp lệ. Bạn nói lại ngày nhé."
TOO_MANY = "Bạn hãy nói một thời điểm thôi nhé."
NEGATED = "Được, mình không đặt lời nhắc nào."
DRAFT_CANCELLED = "Đã hủy yêu cầu vừa rồi."
EDIT_UNSUPPORTED = "Mình chưa sửa được lời nhắc. Bạn xóa lời nhắc cũ rồi tạo lại nhé."
NONE_SAVED = "Bạn chưa có lời nhắc nào."
NONE_THAT_DAY = "Hôm đó bạn không có lời nhắc nào."
NOT_FOUND = "Mình không tìm thấy lời nhắc đó."
PICK = "Bạn muốn xóa số mấy? Bạn có thể nói tất cả."
PICK_AGAIN = "Mình chưa nghe rõ số. Bạn nói số thứ tự, hoặc nói thôi để giữ lại."
SCOPE = "Bạn muốn bỏ lần tới hay hủy cả lịch?"
DELETED = "Đã xóa lời nhắc."
SKIPPED = "Đã bỏ lần nhắc tới. Lịch lặp vẫn được giữ."
KEPT = "Đã giữ lại lời nhắc."
REMINDER_PHRASES = (
    NO_TASK,
    NO_TIME,
    PAST,
    PERIOD_MISMATCH,
    BAD_DATE,
    TOO_MANY,
    NEGATED,
    DRAFT_CANCELLED,
    EDIT_UNSUPPORTED,
    NONE_SAVED,
    NONE_THAT_DAY,
    NOT_FOUND,
    PICK,
    PICK_AGAIN,
    SCOPE,
    DELETED,
    SKIPPED,
    KEPT,
)


class TimeError(ValueError):
    """A time the user said that can't become a reminder. The message is spoken."""


@dataclass(frozen=True)
class When:
    due: datetime
    repeat: str | None = None  # daily or weekly


@dataclass
class Draft:
    """A reminder still missing its task or time, kept for the next turn."""

    task: str | None
    hint: str  # Earlier words with a date or period but no clock, e.g. "tối mai".
    since: datetime


@dataclass
class Dialogue:
    """Per-connection reminder state carried between turns."""

    draft: Draft | None = None
    # Delete: matches to choose from, the chosen ones, and what the next answer means.
    candidates: list[Reminder] = field(default_factory=list)
    chosen: list[Reminder] = field(default_factory=list)
    awaiting: str | None = None  # pick, confirm or scope

    def clear_delete(self) -> None:
        self.candidates, self.chosen, self.awaiting = [], [], None


def normalize(text: str) -> str:
    return unicodedata.normalize("NFC", text).lower()


def phrase_in(tokens: list[str], phrase: str) -> bool:
    return f" {phrase} " in f" {' '.join(tokens)} "


def tokens_of(text: str) -> list[str]:
    # Split "8h30" and "20h" so hour and minute read as separate tokens.
    return words(re.sub(r"(\d)([^\W\d_]+)(\d)", r"\1 \2 \3", normalize(text)))


def read_relative(tokens: list[str], spans: list | None = None) -> list[int]:
    """Seconds for each "sau N phút", "N tiếng nữa" or "nửa tiếng nữa" in the utterance.

    Each reader can also append the (start, end) token range it used to spans.
    """
    found, i = [], 0
    while i < len(tokens):
        start = i + 1 if tokens[i] == "sau" else i
        if start < len(tokens) and tokens[start] == "nửa":
            number = (0.5, start + 1)
        else:
            number = read_number(tokens, start) if start < len(tokens) else None
        if number and number[1] < len(tokens) and tokens[number[1]] in RELATIVE_UNITS:
            unit_at = number[1]
            after = tokens[unit_at + 1] if unit_at + 1 < len(tokens) else ""
            later = tokens[unit_at + 2] if unit_at + 2 < len(tokens) else ""
            if (
                start > i
                or after in ("nữa", "sau")
                or (after == "rưỡi" and later in ("nữa", "sau"))
            ):
                seconds = number[0] * RELATIVE_UNITS[tokens[unit_at]]
                end = unit_at + 1
                if after == "rưỡi":
                    seconds += RELATIVE_UNITS[tokens[unit_at]] // 2
                    end += 1
                if end < len(tokens) and tokens[end] in ("nữa", "sau"):
                    end += 1
                found.append(int(seconds))
                if spans is not None:
                    spans.append((i, end))
                i = unit_at + 1
                continue
        i += 1
    return found


def read_clocks(tokens: list[str], spans: list | None = None) -> list[tuple[int, int]]:
    """Every "8 giờ", "8 giờ 30", "8 giờ rưỡi", "8 giờ kém 15", "20h45" in the utterance."""
    found, i = [], 0
    while i < len(tokens):
        number = read_number(tokens, i)
        if not number or number[1] >= len(tokens) or tokens[number[1]] not in CLOCK_UNITS:
            i += 1
            continue
        hour, j = number[0], number[1] + 1
        minute = 0
        if j < len(tokens) and tokens[j] == "rưỡi":
            minute, j = 30, j + 1
        elif j < len(tokens) and tokens[j] == "kém":
            less = read_number(tokens, j + 1) if j + 1 < len(tokens) else None
            if less:
                hour, minute, j = hour - 1, 60 - less[0], less[1]
        else:
            after = read_number(tokens, j) if j < len(tokens) else None
            if after and (after[1] >= len(tokens) or tokens[after[1]] not in RELATIVE_UNITS):
                minute, j = after[0], after[1]
            elif after and tokens[after[1]] in ("phút", "p"):
                minute, j = after[0], after[1] + 1
        found.append((hour % 24, minute))
        if spans is not None:
            spans.append((i, j))
        i = j
    return found


def read_periods(tokens: list[str], spans: list | None = None) -> set[str]:
    periods = set()
    for i, token in enumerate(tokens):
        name = PERIOD_ALIASES.get(token, token)
        if name in PERIOD_HOURS and not (name == "sáng" and i and tokens[i - 1] == "chào"):
            periods.add(name)
            if spans is not None:
                spans.append((i - 1 if i and tokens[i - 1] in ("buổi", "ban") else i, i + 1))
    return periods


def read_dates(text: str, tokens: list[str], today: date, spans: list | None = None) -> list[date]:
    found = []

    def used(start, end):
        if spans is not None:
            spans.append((start, end))

    for day, month, year in re.findall(r"(\d{1,2})/(\d{1,2})(?:/(\d{4}))?", text):
        found.append(calendar_day(int(day), int(month), int(year) if year else None, today))
    i = 0
    while i < len(tokens):
        token, nxt = tokens[i], tokens[i + 1] if i + 1 < len(tokens) else ""
        if token == "ngày" and nxt and not phrase_in(tokens[i : i + 2], "ngày mai"):
            number = read_number(tokens, i + 1)
            if number and number[1] < len(tokens) and tokens[number[1]] == "tháng":
                month = read_number(tokens, number[1] + 1)
                if month:
                    found.append(calendar_day(number[0], month[0], None, today))
                    used(i, month[1])
                    i = month[1]
                    continue
        if (token == "thứ" and (nxt in WEEKDAYS or nxt.isdigit())) or (
            token == "chủ" and nxt == "nhật"
        ):
            weekday = (
                6 if token == "chủ" else WEEKDAYS.get(nxt, int(nxt) - 2 if nxt.isdigit() else -1)
            )
            end = i + 2
            if 0 <= weekday <= 6:
                if tokens[end : end + 2] in (["tuần", "sau"], ["tuần", "tới"]):
                    # That weekday in the week after this one (weeks start on Monday).
                    days = 7 - today.weekday() + weekday
                    end += 2
                else:
                    days = (weekday - today.weekday()) % 7
                found.append(today + timedelta(days=days))
                used(i, end)
            i = end
            continue
        if token == "nay" or (token == "hôm" and nxt == "nay"):
            found.append(today)
            used(i, i + (2 if token == "hôm" else 1))
            i += 2 if token == "hôm" else 1
            continue
        before = i - 1 if i and tokens[i - 1] in ("ngày", "hôm") else i
        if token == "mai":
            found.append(today + timedelta(days=1))
            used(before, i + 1)
        elif token == "kia" or (token == "mốt" and before < i):
            found.append(today + timedelta(days=2))
            used(before, i + 1)
        i += 1
    return list(dict.fromkeys(found))


def calendar_day(day: int, month: int, year: int | None, today: date) -> date:
    try:
        chosen = date(year or today.year, month, day)
        if year is None and chosen < today:
            chosen = date(today.year + 1, month, day)
    except ValueError:
        raise TimeError(BAD_DATE) from None
    return chosen


def read_repeat(tokens: list[str]) -> str | None:
    for word in ("mỗi", "hằng", "hàng"):
        if phrase_in(tokens, f"{word} ngày") or phrase_in(tokens, f"{word} tối"):
            return "daily"
        if phrase_in(tokens, f"{word} sáng") or phrase_in(tokens, f"{word} chiều"):
            return "daily"
        if phrase_in(tokens, f"{word} tuần"):
            return "weekly"
    return None


def candidate_hours(hour: int, period: str | None) -> list[int]:
    if period is None:
        return [hour] if hour == 0 or hour > 12 else sorted({hour % 12 + 12, hour % 12 or 12})
    options = {hour} if hour == 0 or hour > 12 else {hour % 12, hour % 12 + 12}
    matches = sorted(options & PERIOD_HOURS[period])
    if not matches:
        raise TimeError(PERIOD_MISMATCH)
    return matches


def parse_when(transcript: str, now: datetime) -> When | None:
    """Reads one reminder time from the transcript. None means no time was said."""
    text, tokens = normalize(transcript), tokens_of(transcript)
    relative, clocks = read_relative(tokens), read_clocks(tokens)
    if len(relative) > 1 or (relative and clocks) or len(clocks) > 1:
        raise TimeError(TOO_MANY)
    if relative:
        return When((now + timedelta(seconds=relative[0])).replace(microsecond=0))
    repeat = read_repeat(tokens)
    periods = read_periods(tokens)
    if len(periods) > 1:
        raise TimeError(PERIOD_MISMATCH)
    dates = read_dates(text, tokens, now.date())
    if len(dates) > 1:
        raise TimeError(TOO_MANY)
    if not clocks:
        return None
    hour, minute = clocks[0]
    if not 0 <= minute <= 59:
        raise TimeError(NO_TIME)
    hours = candidate_hours(hour, next(iter(periods), None))
    if dates:
        moments = [
            datetime.combine(dates[0], now.timetz()).replace(hour=h, minute=minute) for h in hours
        ]
        moments = [m.replace(second=0, microsecond=0) for m in moments]
        future = [m for m in moments if m > now]
        if not future:
            raise TimeError(PAST)
        return When(min(future), repeat)
    for days in range(2):
        day = now.date() + timedelta(days=days)
        moments = [
            datetime.combine(day, now.timetz()).replace(
                hour=h, minute=minute, second=0, microsecond=0
            )
            for h in hours
        ]
        future = [m for m in moments if m > now]
        if future:
            return When(min(future), repeat)
    raise TimeError(PAST)


def next_occurrence(due: datetime, repeat: str | None, now: datetime) -> datetime | None:
    if repeat not in ("daily", "weekly"):
        return None
    step = timedelta(days=1 if repeat == "daily" else 7)
    while due <= now:
        due += step
    return due


def clean_task(task: str) -> str:
    task = re.sub(r"^(?:phải|cần|muốn|sẽ|đi|là|về việc|việc)\s+", "", task.strip(' ,.!?"“”'))
    return task.strip()


def task_from(slots) -> str | None:
    parts = [text for label, text in slots or () if label == "TASK"]
    task = clean_task(" ".join(parts))
    return task if any(ch.isalpha() for ch in task) else None


# Rules for models that only give the intent (RoBERTa v4, TF-IDF), adapted from the fallback
# patterns in Hiep's slot_normalizer.py. Joint v3 also falls back to them when it finds no task.
# "lịch" alone is a schedule; "lịch sử" is history and "lịch thi đấu" someone else's schedule.
CAL = r"lịch(?! (?:sử|sự|lãm|thi đấu|thi|vạn niên)\b)"
DELETE_WORDS = re.compile(rf"\b(?:xóa|xoá|hủy|huỷ|bỏ)\b.*\b(?:nhắc|hẹn|{CAL})")
LOOKUP_WORDS = re.compile(
    rf"\b(?:xem|liệt kê|đọc|kiểm tra|nghe)\b.*\b(?:nhắc|{CAL})"
    rf"|\b(?:nhắc lại|đọc lại)\b.*\b(?:lời nhắc|{CAL})"
    r"|\bcó (?:lịch|việc|lời nhắc|hẹn)\b.*\bgì\b"
    r"|\bnhững (?:lời nhắc|việc)\b|\blịch (?:trình )?(?:hôm nay|ngày mai|tuần)\b"
)
# Words around the task that are not part of it. Leading and trailing lists differ, so "đi học"
# keeps its "đi" while "… nhé đi" loses it.
LEADING = {
    "hẹn",
    "cuộc",
    "nhắc",
    "nhở",
    "tôi",
    "mình",
    "em",
    "tớ",
    "anh",
    "chị",
    "bạn",
    "con",
    "cậu",
    "minimate",
    "ơi",
    "giúp",
    "hộ",
    "giùm",
    "dùm",
    "nhớ",
    "hãy",
    "phải",
    "cần",
    "muốn",
    "sẽ",
    "là",
    "để",
    "rằng",
    "lúc",
    "vào",
    "đặt",
    "tạo",
    "lời",
    "lịch",
    "cho",
    "xóa",
    "xoá",
    "hủy",
    "huỷ",
    "bỏ",
    "việc",
    "về",
    "đến",
    "giờ",
    "và",
}
TRAILING = {
    "nhé",
    "nha",
    "nhá",
    "đi",
    "ạ",
    "với",
    "giúp",
    "hộ",
    "giùm",
    "dùm",
    "lúc",
    "vào",
    "nhắc",
    "nhớ",
    "nữa",
    "ơi",
    "minimate",
    "vậy",
    "thì",
    "và",
    "là",
    "khi",
    "đó",
    "này",
    "lời",
    "cho",
}
REPEAT_WORDS = {"ngày", "tuần", "sáng", "trưa", "chiều", "tối"}
PEOPLE = {"tôi", "mình", "em", "tớ", "anh", "chị", "bạn", "con", "cậu"}
SPEAKER = {"tôi", "mình", "tớ"}


def rule_action(transcript: str) -> str:
    text = normalize(transcript)
    if DELETE_WORDS.search(text):
        return "reminder_delete"
    if LOOKUP_WORDS.search(text):
        return "reminder_lookup"
    return "reminder_create"


def time_spans(tokens: list[str]) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    read_relative(tokens, spans)
    read_clocks(tokens, spans)
    read_periods(tokens, spans)
    try:
        read_dates("", tokens, date.today(), spans)
    except TimeError:
        pass  # An impossible date still marks its words; parse_when reports it.
    for i, token in enumerate(tokens[:-1]):
        if token in ("mỗi", "hằng", "hàng") and tokens[i + 1] in REPEAT_WORDS:
            spans.append((i, i + 2))
    # "nhắc tôi" separates the task from the rest, as a time phrase does.
    for i, token in enumerate(tokens):
        if token == "nhắc":
            end = i + 1
            if end < len(tokens) and tokens[end] == "nhở":
                end += 1
            if end < len(tokens) and tokens[end] in PEOPLE:
                end += 1
            spans.append((i, end))
    return spans


def rule_task(transcript: str) -> str | None:
    """The task left after removing time words and filler, e.g. "học bài"."""
    text = re.sub(r"\d{1,2}/\d{1,2}(?:/\d{4})?", ",", normalize(transcript))
    runs = []
    for segment in re.split(r"[,.;:!?\n]", text):
        tokens = tokens_of(segment)
        used = [False] * len(tokens)
        for start, end in time_spans(tokens):
            used[start:end] = [True] * (end - start)
        run = []
        for token, is_time in zip([*tokens, ""], [*used, True]):
            if is_time:
                runs.append(run)
                run = []
            else:
                run.append(token)
    best = []
    for run in runs:
        while run and run[0] in LEADING:
            run = run[1:]
        # "… cho tôi" (for me) is not part of the task; "gọi điện cho bạn" is.
        while run and (
            run[-1] in TRAILING or (len(run) > 1 and run[-2] == "cho" and run[-1] in SPEAKER)
        ):
            run = run[:-2] if run[-1] in SPEAKER else run[:-1]
        if len(run) > len(best):
            best = run
    return " ".join(best) or None


def say_clock(moment: datetime) -> str:
    hour, minute = moment.hour, moment.minute
    period = (
        "đêm"
        if hour <= 3 or hour >= 22
        else "sáng"
        if hour <= 10
        else "trưa"
        if hour <= 12
        else "chiều"
        if hour <= 17
        else "tối"
    )
    spoken = f"{say_number(hour % 12 or 12)} giờ"
    if minute == 30:
        spoken += " rưỡi"
    elif minute:
        # "mười giờ năm" could mean 10:50; a single-digit minute says "phút".
        spoken += f" {say_number(minute)}" + (" phút" if minute < 10 else "")
    return f"{spoken} {period}"


def say_when(moment: datetime, now: datetime, repeat: str | None = None) -> str:
    """Spoken Vietnamese for a local time, e.g. "lúc tám giờ tối hôm nay"."""
    moment = moment.astimezone(now.tzinfo)
    clock = say_clock(moment)
    if repeat == "daily":
        return f"lúc {clock} mỗi ngày"
    days = (moment.date() - now.date()).days
    if repeat == "weekly":
        return f"lúc {clock} {say_weekday(moment)} hàng tuần"
    if days == 0:
        day = "hôm nay"
    elif days == 1:
        day = "ngày mai"
    elif days == 2:
        day = "ngày kia"
    elif days < 7:
        day = say_weekday(moment)
    else:
        day = f"ngày {say_number(moment.day)} tháng {say_number(moment.month)}"
    return f"lúc {clock} {day}"


def say_weekday(moment: datetime) -> str:
    names = ("thứ hai", "thứ ba", "thứ tư", "thứ năm", "thứ sáu", "thứ bảy", "chủ nhật")
    return names[moment.weekday()]


def negated(tokens: list[str]) -> bool:
    return any(phrase_in(tokens, p) for p in ("đừng", "không cần", "khỏi", "không phải nhắc"))


def answer(tokens: list[str]) -> str | None:
    if any(phrase_in(tokens, p) for p in NO):
        return "no"
    if any(phrase_in(tokens, p) for p in YES):
        return "yes"
    return None


# Wording that makes a request a reminder whatever the intent model said (after Hiep's
# slot_normalizer CREATE/DELETE/LOOKUP and task_manager's "nhắc lại lịch" override).
PERSON = "(?:tôi|mình|tớ|em|anh|chị|bạn|cậu|con)"
# "nhắc tôi câu vừa rồi" asks to repeat, so a person followed by these is not a reminder.
NOT_A_TASK = r"(?! (?:câu|lại|điều|cái|chuyện|những gì|vừa|nãy)\b)"
# A schedule that belongs to the user: "lịch của tôi", "lịch ngày mai", "lịch đã lưu".
OWN_CAL = rf"(?:lời nhắc|lịch nhắc|lịch (?:của {PERSON}|hôm nay|ngày mai|ngày kia|tuần này|tuần sau|đã lưu|hẹn|trình))"
EXPLICIT = re.compile(
    rf"\bnhắc(?: nhở)? {PERSON}\b{NOT_A_TASK}"
    r"|\b(?:tạo|đặt) (?:lời nhắc|lịch nhắc|nhắc nhở|lịch hẹn|lời hẹn|cuộc hẹn|hẹn)\b"
    r"|\bghi vào lịch\b"
    r"|\b(?:xóa|xoá|hủy|huỷ|bỏ) (?:giúp \w+ )?(?:hết |tất cả |toàn bộ |các |những |mọi )*"
    r"(?:lời nhắc|lịch nhắc|lịch hẹn|lời hẹn|cuộc hẹn)\b"
    rf"|\b(?:nhắc lại|đọc lại|xem|liệt kê)\b.*\b{OWN_CAL}\b"
)
EDIT = re.compile(rf"\b(?:sửa|đổi|dời|chuyển)\b.*\b(?:lời nhắc|lịch nhắc|{CAL}|nhắc)")
FOCUS_WORDS = re.compile(r"\b(?:phiên|tập trung|bộ đếm|đồng hồ|pomodoro)\b")


def explicit_reminder(transcript: str) -> bool:
    text = normalize(transcript)
    return bool(EXPLICIT.search(text) or EDIT.search(text)) and not (
        FOCUS_WORDS.search(text) and not re.search(r"\b(?:lời nhắc|lịch)\b", text)
    )


def respond(
    store: ReminderStore,
    dialogue: Dialogue,
    transcript: str,
    label: str | None,
    intent: dict | None,
    now: datetime,
) -> str | None:
    """The reply when this turn belongs to the reminder dialogue, else None.

    A pending delete question or a half-finished reminder is answered first. Then a
    schedule_reminder intent, or explicit reminder wording under any intent, is handled.
    """
    intent = intent or {}
    if dialogue.awaiting:
        reply = continue_delete(store, dialogue, transcript, now)
        if reply is not None:
            return reply
    if dialogue.draft and (now - dialogue.draft.since).total_seconds() > DRAFT_SECONDS:
        dialogue.draft = None
    if dialogue.draft:
        reply = continue_draft(store, dialogue, transcript, label, intent, now)
        if reply is not None:
            return reply
    if label == REMINDER_INTENT or explicit_reminder(transcript):
        return handle(store, dialogue, transcript, intent, now)
    return None


def handle(
    store: ReminderStore,
    dialogue: Dialogue,
    transcript: str,
    intent: dict,
    now: datetime,
) -> str:
    """Runs one new reminder request and returns the reply to speak."""
    dialogue.draft = None
    dialogue.clear_delete()
    if EDIT.search(normalize(transcript)):
        return EDIT_UNSUPPORTED
    tokens = tokens_of(transcript)
    # Joint v3 gives the action and the task. Models that only give the intent use the rules.
    sub_action = intent.get("sub_action") or ""
    action = sub_action if sub_action.startswith("reminder_") else rule_action(transcript)
    task = (task_from(intent.get("slots")) if action == sub_action else None) or rule_task(
        transcript
    )
    if action == "reminder_lookup":
        return lookup(store, transcript, now)
    if action == "reminder_delete":
        return start_delete(store, dialogue, transcript, task, now)
    if negated(tokens):
        return NEGATED
    return create(store, dialogue, task, transcript, "", now)


def create(
    store: ReminderStore,
    dialogue: Dialogue,
    task: str | None,
    transcript: str,
    hint: str,
    now: datetime,
) -> str:
    """Saves the reminder, or keeps what is known as a draft and asks for the rest."""
    try:
        when = parse_when(f"{hint} {transcript}".strip(), now)
    except TimeError as exc:
        dialogue.draft = Draft(task, "", now)
        return str(exc)
    if when is None:
        dialogue.draft = Draft(task, time_hint(f"{hint} {transcript}"), now)
        return NO_TIME if task else f"{NO_TASK} Và lúc mấy giờ?"
    if task is None:
        dialogue.draft = Draft(None, f"{hint} {transcript}".strip(), now)
        return NO_TASK
    dialogue.draft = None
    spoken = say_when(when.due, now, when.repeat)
    if duplicate(store, task, when):
        return DUPLICATE.format(task=task, when=spoken)
    store.add(task, when.due, transcript, repeat_rule=when.repeat, timezone=str(now.tzinfo))
    return CREATED.format(task=task, when=spoken)


def time_hint(text: str) -> str:
    """Only the date, period and repeat words of text, to combine with a later clock time."""
    tokens = tokens_of(text)
    spans = []
    read_periods(tokens, spans)
    try:
        read_dates("", tokens, date.today(), spans)
    except TimeError:
        return ""
    for i, token in enumerate(tokens[:-1]):
        if token in ("mỗi", "hằng", "hàng") and tokens[i + 1] in REPEAT_WORDS:
            spans.append((i, i + 2))
    return " ".join(" ".join(tokens[a:b]) for a, b in sorted(spans))


def continue_draft(
    store: ReminderStore,
    dialogue: Dialogue,
    transcript: str,
    label: str | None,
    intent: dict,
    now: datetime,
) -> str | None:
    """Fills a half-finished reminder from this turn. None when the turn is something else."""
    draft = dialogue.draft
    tokens = tokens_of(transcript)
    if " ".join(tokens) in NO or " ".join(tokens) in ("thôi bỏ đi", "không cần", "thôi khỏi"):
        dialogue.draft = None
        return DRAFT_CANCELLED
    if explicit_reminder(transcript):
        return None  # A new request replaces the draft.
    if label == REMINDER_INTENT and draft.task and rule_task(transcript):
        return None  # The model hears a new reminder with its own task.
    spans = time_spans(tokens)
    says_time = any(tokens[a] != "nhắc" for a, _ in spans)
    if draft.task is None:
        if label not in (None, REMINDER_INTENT, "out_of_scope") and not says_time:
            return None
        task = task_from(intent.get("slots")) or rule_task(transcript)
        if task is None and not says_time:
            return None
        return create(store, dialogue, task or None, transcript, draft.hint, now)
    if not says_time:
        return None
    return create(store, dialogue, draft.task, transcript, draft.hint, now)


def duplicate(store: ReminderStore, task: str, when: When) -> bool:
    for reminder in store.scheduled(limit=500):
        if normalize(reminder.content) != normalize(task) or reminder.repeat_rule != when.repeat:
            continue
        if when.repeat is None and reminder.due_at == when.due:
            return True
        if when.repeat is not None and same_slot(reminder.due_at, when.due, when.repeat):
            return True
    return False


def same_slot(a: datetime, b: datetime, repeat: str) -> bool:
    a = a.astimezone(b.tzinfo)
    same_time = (a.hour, a.minute) == (b.hour, b.minute)
    return same_time and (repeat == "daily" or a.weekday() == b.weekday())


def matching(store: ReminderStore, task: str | None, transcript: str, now: datetime) -> list:
    """Scheduled reminders that fit the task, and the date or clock time when one is said."""
    found = store.scheduled(limit=200)
    if task is not None:
        wanted = normalize(task)
        found = [
            r for r in found if wanted in normalize(r.content) or normalize(r.content) in wanted
        ]
    tokens = tokens_of(transcript)
    try:
        days = set(read_dates(normalize(transcript), tokens, now.date()))
    except TimeError:
        days = set()
    periods = read_periods(tokens)
    period = next(iter(periods)) if len(periods) == 1 else None
    clocks = set()
    for hour, minute in read_clocks(tokens):
        try:
            hours = candidate_hours(hour, period)
        except TimeError:
            hours = []
        clocks |= {(h, minute) for h in hours}
    if days:
        found = [r for r in found if r.due_at.astimezone(now.tzinfo).date() in days]
    if clocks:
        found = [
            r
            for r in found
            if (r.due_at.astimezone(now.tzinfo).hour, r.due_at.astimezone(now.tzinfo).minute)
            in clocks
        ]
    return found


def describe(reminder: Reminder, now: datetime) -> str:
    return f"{reminder.content} {say_when(reminder.due_at, now, reminder.repeat_rule)}"


# Words that name reminders in general, not one task: "xóa hết lịch hẹn", "xóa các lời nhắc".
GENERAL_WORDS = {
    "hết",
    "tất",
    "cả",
    "toàn",
    "bộ",
    "các",
    "những",
    "mọi",
    "lịch",
    "lời",
    "nhắc",
    "hẹn",
    "cuộc",
    "nhở",
    "trình",
    "đã",
    "lưu",
}
ALL_WORDS = ("hết", "tất cả", "toàn bộ", "mọi")


def specific_task(task: str | None) -> str | None:
    """The task without general words, or None when nothing specific is left."""
    words = (task or "").split()
    while words and words[0] in GENERAL_WORDS:
        words = words[1:]
    return " ".join(words) or None


def start_delete(
    store: ReminderStore, dialogue: Dialogue, transcript: str, task: str | None, now: datetime
) -> str:
    task = specific_task(task)
    found = matching(store, task, transcript, now)
    if found and any(phrase_in(tokens_of(transcript), w) for w in ALL_WORDS):
        return choose(dialogue, found, now)  # "Xóa hết": every match, after one yes.
    if not found:
        return NOT_FOUND if task or store.scheduled(limit=1) else NONE_SAVED
    if len(found) == 1:
        return choose(dialogue, found, now)
    dialogue.candidates = found[:CHOICE_LIMIT]
    dialogue.awaiting = "pick"
    items = "; ".join(
        f"số {say_number(i)}, {describe(r, now)}" for i, r in enumerate(dialogue.candidates, 1)
    )
    more = (
        f" và {say_count(len(found) - CHOICE_LIMIT)} lời nhắc khác"
        if len(found) > CHOICE_LIMIT
        else ""
    )
    return f"Mình tìm thấy {say_count(len(found))} lời nhắc{more}: {items}. {PICK}"


def choose(dialogue: Dialogue, chosen: list[Reminder], now: datetime) -> str:
    """Asks the last question before deleting the chosen reminders."""
    dialogue.chosen = chosen
    if len(chosen) == 1 and chosen[0].repeat_rule:
        dialogue.awaiting = "scope"
        return f"Lời nhắc {describe(chosen[0], now)}. {SCOPE}"
    dialogue.awaiting = "confirm"
    if len(chosen) == 1:
        return f"Xóa lời nhắc {describe(chosen[0], now)} nhé? Bạn nói đồng ý để xóa."
    names = ", ".join(r.content for r in chosen)
    return f"Xóa {say_count(len(chosen))} lời nhắc: {names} nhé? Bạn nói đồng ý để xóa."


def picked(tokens: list[str], count: int) -> list[int] | None:
    """1-based numbers said for a list of count items; all of them for "tất cả" or "cả hai"."""
    if any(phrase_in(tokens, p) for p in ("tất cả", "hết", "toàn bộ")):
        return list(range(1, count + 1))
    numbers, i = [], 0
    while i < len(tokens):
        number = read_number(tokens, i)
        if number is None:
            i += 1
            continue
        value, i = number
        if tokens[i - 2 : i - 1] == ["cả"] and value == count:
            return list(range(1, count + 1))
        if 1 <= value <= count and value not in numbers:
            numbers.append(value)
    return numbers or None


def continue_delete(
    store: ReminderStore, dialogue: Dialogue, transcript: str, now: datetime
) -> str | None:
    """Answers the pending delete question. None when the turn is something else."""
    tokens = tokens_of(transcript)
    reply = answer(tokens)
    scope_said = dialogue.awaiting == "scope" and any(
        phrase_in(tokens, p) for p in (*ONE_TIME, *WHOLE_SERIES)
    )
    if reply == "no" and not scope_said:
        dialogue.clear_delete()
        return KEPT
    if dialogue.awaiting == "pick":
        numbers = picked(tokens, len(dialogue.candidates))
        if numbers:
            return choose(dialogue, [dialogue.candidates[n - 1] for n in numbers], now)
        if explicit_reminder(transcript) or reply is None:
            dialogue.clear_delete()
            return None
        return PICK_AGAIN
    if dialogue.awaiting == "scope":
        reminder = dialogue.chosen[0]
        if any(phrase_in(tokens, p) for p in ONE_TIME):
            dialogue.clear_delete()
            following = next_occurrence(reminder.due_at, reminder.repeat_rule, reminder.due_at)
            store.reschedule(reminder.id, following)
            return SKIPPED
        if any(phrase_in(tokens, p) for p in WHOLE_SERIES):
            dialogue.clear_delete()
            store.set_status(reminder.id, "cancelled")
            return DELETED
        dialogue.clear_delete()
        return None
    if reply == "yes":
        for reminder in dialogue.chosen:
            store.set_status(reminder.id, "cancelled")
        dialogue.clear_delete()
        return DELETED
    dialogue.clear_delete()
    return None


def lookup(store: ReminderStore, transcript: str, now: datetime) -> str:
    reminders = store.scheduled(limit=200)
    try:
        days = set(read_dates(normalize(transcript), tokens_of(transcript), now.date()))
    except TimeError as exc:
        return str(exc)
    if days:
        reminders = [
            r
            for r in reminders
            if r.repeat_rule == "daily" or r.due_at.astimezone(now.tzinfo).date() in days
        ]
        if not reminders:
            return NONE_THAT_DAY
    return listing(reminders, now)


def say_count(n: int) -> str:
    return say_number(n) if n < 60 else str(n)


def listing(reminders: list[Reminder], now: datetime) -> str:
    if not reminders:
        return NONE_SAVED
    items = "; ".join(describe(r, now) for r in reminders[:LIST_LIMIT])
    reply = f"Bạn có {say_count(len(reminders))} lời nhắc: {items}."
    if len(reminders) > LIST_LIMIT:
        reply += f" Và {say_count(len(reminders) - LIST_LIMIT)} lời nhắc khác."
    return reply


def delivery_text(reminder: Reminder) -> str:
    return f"Đến giờ rồi. Nhắc bạn: {reminder.content}."
