from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from app import reminders as R
from app.reminders import Dialogue, TimeError, parse_when, respond, say_when
from app.storage import ReminderStore

VN = ZoneInfo("Asia/Ho_Chi_Minh")
NOW = datetime(2026, 12, 7, 21, 50, 30, tzinfo=VN)  # A Monday evening.


def at(day, hour, minute=0):
    return datetime(2026, 12, day, hour, minute, tzinfo=VN)


@pytest.mark.parametrize(
    ("said", "due", "repeat"),
    [
        ("Nhắc mình tám giờ tối mai học bài", at(8, 20), None),
        ("nhắc tôi lúc 7 giờ sáng mai", at(8, 7), None),
        ("tám giờ tối", at(8, 20), None),  # Tonight's 20:00 has passed.
        ("lúc 10 giờ", at(7, 22), None),  # The next 10 o'clock.
        ("lúc 9 giờ", at(8, 9), None),
        ("11 giờ sáng", at(8, 11), None),
        ("8h30 sáng thứ ba", at(8, 8, 30), None),
        ("20h45", at(8, 20, 45), None),
        ("lúc 8 giờ rưỡi tối", at(8, 20, 30), None),
        ("mười giờ kém mười lăm tối", at(7, 21, 45) + timedelta(days=1), None),
        ("hai mươi mốt giờ", at(8, 21), None),
        ("ngày 15/12 lúc 9 giờ sáng", at(15, 9), None),
        ("ngày hai mươi tháng mười hai lúc tám giờ sáng", at(20, 8), None),
        ("năm giờ chiều ngày mốt", at(9, 17), None),
        ("chủ nhật lúc 3 giờ chiều", at(13, 15), None),
        ("mỗi ngày lúc sáu giờ sáng", at(8, 6), "daily"),
        ("hằng tuần lúc 7 giờ tối", at(8, 19), "weekly"),
        ("sau ba mươi phút", at(7, 22, 20) + timedelta(seconds=30), None),
        ("một phút sau nhắc tôi uống nước", at(7, 21, 51) + timedelta(seconds=30), None),
        ("hai tiếng nữa", at(7, 23, 50) + timedelta(seconds=30), None),
        ("nửa tiếng nữa", at(7, 22, 20) + timedelta(seconds=30), None),
    ],
)
def test_parse_when(said, due, repeat):
    when = parse_when(said, NOW)
    assert (when.due, when.repeat) == (due, repeat)


@pytest.mark.parametrize(
    ("said", "error"),
    [
        ("tám giờ tối nay", R.PAST),
        ("7 giờ tối hôm nay", R.PAST),
        ("3 giờ sáng chiều mai", R.PERIOD_MISMATCH),
        ("8 giờ sáng hay 9 giờ sáng", R.TOO_MANY),
        ("sau 5 phút lúc 9 giờ", R.TOO_MANY),
        ("31/2 lúc 8 giờ", R.BAD_DATE),
        ("2 giờ đêm hôm qua chiều", R.PERIOD_MISMATCH),
    ],
)
def test_parse_when_refuses(said, error):
    with pytest.raises(TimeError, match=error):
        parse_when(said, NOW)


def test_no_time_said():
    assert parse_when("nhắc tôi học bài", NOW) is None
    assert parse_when("ngày mai nhắc tôi học bài", NOW) is None


@pytest.mark.parametrize(
    ("moment", "repeat", "spoken"),
    [
        (at(7, 22, 20), None, "lúc mười giờ hai mươi đêm hôm nay"),
        (at(8, 20), None, "lúc tám giờ tối ngày mai"),
        (at(9, 17, 30), None, "lúc năm giờ rưỡi chiều ngày kia"),
        (at(11, 12), None, "lúc mười hai giờ trưa thứ sáu"),
        (at(25, 0, 15), None, "lúc mười hai giờ mười lăm đêm ngày hai mươi lăm tháng mười hai"),
        (at(7, 22, 5), None, "lúc mười giờ năm phút đêm hôm nay"),
        (at(8, 6), "daily", "lúc sáu giờ sáng mỗi ngày"),
        (at(13, 9), "weekly", "lúc chín giờ sáng chủ nhật hàng tuần"),
    ],
)
def test_say_when(moment, repeat, spoken):
    assert say_when(moment, NOW, repeat) == spoken


def test_next_occurrence():
    assert R.next_occurrence(at(7, 6), "daily", NOW) == at(8, 6)
    assert R.next_occurrence(at(1, 6), "weekly", NOW) == at(8, 6)
    assert R.next_occurrence(at(7, 6), None, NOW) is None


@pytest.fixture
def store():
    store = ReminderStore.open(":memory:")
    yield store
    store.close()


def joint(sub_action, *slots):
    return {
        "label": "schedule_reminder",
        "sub_action": sub_action,
        "slots": [list(s) for s in slots],
    }


ROBERTA = {"label": "schedule_reminder", "score": 0.97}


class Talk:
    """One connection's turns: say(text) returns the reminder reply or None."""

    def __init__(self, store, now=NOW):
        self.store, self.dialogue, self.now = store, Dialogue(), now

    def say(self, text, label="schedule_reminder", intent=ROBERTA):
        return respond(self.store, self.dialogue, text, label, intent, self.now)


def saved(store):
    return [(r.content, r.due_at, r.repeat_rule) for r in store.scheduled()]


def test_create_with_joint_slots(store):
    reply = Talk(store).say(
        "Nhắc mình tám giờ tối mai học bài.",
        intent=joint("reminder_create", ("TIME", "tám giờ"), ("TASK", "phải học bài")),
    )
    assert reply == "Được rồi, mình sẽ nhắc bạn học bài lúc tám giờ tối ngày mai."
    [reminder] = store.scheduled()
    assert (reminder.content, reminder.due_at, reminder.timezone) == (
        "học bài",
        at(8, 20),
        "Asia/Ho_Chi_Minh",
    )
    assert reminder.transcript == "Nhắc mình tám giờ tối mai học bài."


def test_missing_time_is_asked_and_filled_next_turn(store):
    talk = Talk(store)
    assert talk.say("Nhắc tôi học bài.") == R.NO_TIME
    assert store.scheduled() == []
    # The follow-up has no reminder intent of its own.
    reply = talk.say("tám giờ tối mai", label="out_of_scope")
    assert reply == "Được rồi, mình sẽ nhắc bạn học bài lúc tám giờ tối ngày mai."
    assert saved(store) == [("học bài", at(8, 20), None)]
    assert talk.dialogue.draft is None


def test_period_said_first_carries_to_the_clock(store):
    talk = Talk(store)
    assert talk.say("Tối mai nhắc tôi gọi điện cho mẹ.") == R.NO_TIME
    assert talk.say("8 giờ", label="out_of_scope") == (
        "Được rồi, mình sẽ nhắc bạn gọi điện cho mẹ lúc tám giờ tối ngày mai."
    )


def test_missing_task_is_asked(store):
    talk = Talk(store)
    assert talk.say("Nhắc tôi lúc 8 giờ tối mai.") == R.NO_TASK
    assert talk.say("Uống thuốc.", label="out_of_scope") == (
        "Được rồi, mình sẽ nhắc bạn uống thuốc lúc tám giờ tối ngày mai."
    )


def test_past_time_keeps_the_task(store):
    talk = Talk(store)
    assert talk.say("Nhắc tôi tám giờ tối nay học bài.") == R.PAST
    assert talk.say("Chín giờ tối mai.", label="out_of_scope") == (
        "Được rồi, mình sẽ nhắc bạn học bài lúc chín giờ tối ngày mai."
    )


def test_draft_can_be_cancelled_or_left(store):
    talk = Talk(store)
    talk.say("Nhắc tôi học bài.")
    assert talk.say("Thôi.", label="out_of_scope") == R.DRAFT_CANCELLED
    talk.say("Nhắc tôi học bài.")
    # Unrelated speech is not taken as the missing time, and the draft stays for a while.
    assert talk.say("Xin chào", label="greeting") is None
    assert talk.say("Lúc chín giờ tối mai", label="out_of_scope").startswith("Được rồi")
    talk.say("Nhắc tôi học bài.")
    talk.now = NOW + timedelta(minutes=3)
    assert talk.say("chín giờ tối mai", label="out_of_scope") is None  # The draft expired.


def test_duplicate_is_not_saved_twice(store):
    talk = Talk(store)
    talk.say("Nhắc tôi tám giờ tối mai học bài.")
    assert talk.say("Nhắc tôi học bài lúc tám giờ tối mai.") == (
        "Mình đã lưu lời nhắc học bài lúc tám giờ tối ngày mai rồi."
    )
    talk.say("Mỗi ngày lúc sáu giờ sáng nhắc tôi tập thể dục.")
    assert talk.say("Nhắc tôi tập thể dục lúc 6 giờ sáng hằng ngày.").startswith("Mình đã lưu")
    assert len(store.scheduled()) == 2


@pytest.mark.parametrize(
    ("said", "reply"),
    [
        ("tám giờ tối nay nhắc tôi học bài", R.PAST),
        ("đừng nhắc tôi học bài lúc 9 giờ", R.NEGATED),
        ("đổi lời nhắc học bài sang 9 giờ", R.EDIT_UNSUPPORTED),
        ("dời lịch nhắc học bài", R.EDIT_UNSUPPORTED),
    ],
)
def test_refusals_store_nothing(store, said, reply):
    assert Talk(store).say(said) == reply
    assert store.scheduled() == []


def test_explicit_wording_overrides_the_intent(store):
    talk = Talk(store)
    # RoBERTa called it a focus command; "nhắc tôi" makes it a reminder.
    reply = talk.say("Nhắc tôi tập trung ôn bài lúc 8 giờ tối mai", label="focus_session_control")
    assert reply is None  # Focus words win: "tập trung" without "lời nhắc".
    reply = talk.say("Nhắc tôi nộp bài lúc 8 giờ tối mai", label="greeting")
    assert reply == "Được rồi, mình sẽ nhắc bạn nộp bài lúc tám giờ tối ngày mai."
    assert talk.say("Nhắc lại lịch của tôi đi", label="repeat_response").startswith("Bạn có một")
    assert talk.say("Nhắc lại đi", label="repeat_response") is None
    assert talk.say("Bắt đầu tập trung 25 phút", label="focus_session_control") is None


def test_lookup_lists_and_filters_by_day(store):
    talk = Talk(store)
    assert talk.say("xem lời nhắc") == R.NONE_SAVED
    store.add("học bài", at(8, 20), "x")
    store.add("tập thể dục", at(8, 6), "x", repeat_rule="daily")
    store.add("nộp bài", at(15, 9), "x")
    store.add("gọi mẹ", at(20, 9), "x")
    everything = talk.say("xem lời nhắc")
    assert everything.startswith("Bạn có bốn lời nhắc: tập thể dục lúc sáu giờ sáng mỗi ngày;")
    assert everything.endswith("Và một lời nhắc khác.")
    assert talk.say("ngày mai có lịch gì") == (
        "Bạn có hai lời nhắc: tập thể dục lúc sáu giờ sáng mỗi ngày;"
        " học bài lúc tám giờ tối ngày mai."
    )
    store.set_status(2, "cancelled")
    assert talk.say("ngày kia có lịch gì") == R.NONE_THAT_DAY


def test_delete_one_asks_then_needs_yes(store):
    kept = store.add("gọi mẹ", at(8, 9), "x")
    target = store.add("học bài", at(8, 20), "x")
    talk = Talk(store)
    assert talk.say("Xóa lời nhắc học bài") == (
        "Xóa lời nhắc học bài lúc tám giờ tối ngày mai nhé? Bạn nói đồng ý để xóa."
    )
    assert store.get(target.id).status == "scheduled"
    assert talk.say("Đồng ý.", label="out_of_scope") == R.DELETED
    assert store.get(target.id).status == "cancelled"
    assert store.get(kept.id).status == "scheduled"
    assert talk.say("Đồng ý.", label="out_of_scope") is None


def test_delete_no_keeps_and_other_speech_drops_the_question(store):
    target = store.add("học bài", at(8, 20), "x")
    talk = Talk(store)
    talk.say("Xóa lời nhắc học bài")
    assert talk.say("Thôi không xóa nữa.", label="out_of_scope") == R.KEPT
    talk.say("Xóa lời nhắc học bài")
    assert talk.say("Xin chào", label="greeting") is None
    assert talk.dialogue.awaiting is None
    assert store.get(target.id).status == "scheduled"


def test_delete_several_offers_numbered_choices(store):
    store.add("gọi mẹ", at(8, 9), "x")
    store.add("học bài", at(8, 20), "x")
    store.add("nộp bài", at(9, 7), "x")
    talk = Talk(store)
    assert talk.say("Xóa lời nhắc") == (
        "Mình tìm thấy ba lời nhắc: số một, gọi mẹ lúc chín giờ sáng ngày mai;"
        " số hai, học bài lúc tám giờ tối ngày mai; số ba, nộp bài lúc bảy giờ sáng ngày kia."
        f" {R.PICK}"
    )
    assert talk.say("ừ", label="out_of_scope") == R.PICK_AGAIN
    assert talk.say("Số một và số ba", label="out_of_scope") == (
        "Xóa hai lời nhắc: gọi mẹ, nộp bài nhé? Bạn nói đồng ý để xóa."
    )
    assert talk.say("Đồng ý", label="out_of_scope") == R.DELETED
    assert [r.content for r in store.scheduled()] == ["học bài"]


def test_delete_all_and_by_day_or_clock(store):
    store.add("học bài", at(8, 20), "x")
    store.add("học bài", at(9, 20), "x")
    store.add("gọi mẹ", at(9, 8), "x")
    talk = Talk(store)
    assert talk.say("Xóa lời nhắc học bài ngày kia").startswith(
        "Xóa lời nhắc học bài lúc tám giờ tối ngày kia"
    )
    talk.say("không", label="out_of_scope")
    assert talk.say("Xóa lời nhắc lúc 8 giờ sáng").startswith("Xóa lời nhắc gọi mẹ")
    talk.say("không", label="out_of_scope")
    assert talk.say("Xóa lời nhắc học bài").startswith("Mình tìm thấy hai lời nhắc")
    assert talk.say("tất cả", label="out_of_scope").startswith("Xóa hai lời nhắc")
    assert talk.say("ok", label="out_of_scope") == R.DELETED
    assert [r.content for r in store.scheduled()] == ["gọi mẹ"]


@pytest.mark.parametrize(
    ("scope", "reply", "status", "due"),
    [
        ("chỉ lần tới thôi", R.SKIPPED, "scheduled", at(9, 6)),
        ("hủy cả lịch", R.DELETED, "cancelled", at(8, 6)),
    ],
)
def test_delete_repeating_asks_scope(store, scope, reply, status, due):
    reminder = store.add("tập thể dục", at(8, 6), "x", repeat_rule="daily")
    talk = Talk(store)
    assert talk.say("Xóa lời nhắc tập thể dục") == (
        f"Lời nhắc tập thể dục lúc sáu giờ sáng mỗi ngày. {R.SCOPE}"
    )
    assert talk.say(scope, label="out_of_scope") == reply
    again = store.get(reminder.id)
    assert (again.status, again.due_at) == (status, due)


def test_delete_not_found_or_empty(store):
    talk = Talk(store)
    assert talk.say("Xóa lời nhắc") == R.NONE_SAVED
    store.add("học bài", at(8, 20), "x")
    delete_swim = joint("reminder_delete", ("TASK", "đi bơi"))
    assert talk.say("xóa lời nhắc đi bơi", intent=delete_swim) == R.NOT_FOUND


def test_delivery_text():
    reminder = R.Reminder(1, "học bài", at(8, 20), None, "Asia/Ho_Chi_Minh", "scheduled", "", NOW)
    assert R.delivery_text(reminder) == "Đến giờ rồi. Nhắc bạn: học bài."


@pytest.mark.parametrize(
    ("said", "action", "task"),
    [
        ("Nhắc mình tám giờ tối mai học bài.", "reminder_create", "học bài"),
        ("Chín giờ tối mai tôi phải đi học, bạn nhớ nhắc tôi.", "reminder_create", "đi học"),
        ("Một tiếng rưỡi nữa nhắc tôi đón em", "reminder_create", "đón em"),
        ("Sáu giờ sáng mỗi ngày nhắc tôi tập thể dục.", "reminder_create", "tập thể dục"),
        ("thứ ba tuần sau lúc 7 giờ tối nhắc tôi họp nhóm", "reminder_create", "họp nhóm"),
        ("Ngày 15/12 lúc 9 giờ sáng nhắc tôi nộp đồ án", "reminder_create", "nộp đồ án"),
        ("Minimate ơi, 20h45 nhắc em ôn thi môn toán nha", "reminder_create", "ôn thi môn toán"),
        ("Nhắc tôi gọi điện cho bạn lúc 8 giờ tối", "reminder_create", "gọi điện cho bạn"),
        ("Nhắc tôi lúc 8 giờ", "reminder_create", None),
        ("Hủy lời nhắc gọi điện cho mẹ", "reminder_delete", "gọi điện cho mẹ"),
        ("Xem các lời nhắc của tôi.", "reminder_lookup", "xem các"),
        ("Ngày mai tôi có lịch trình gì?", "reminder_lookup", "có lịch trình gì"),
    ],
)
def test_rules_for_intent_only_models(said, action, task):
    assert R.rule_action(said) == action
    assert R.rule_task(said) == task


def test_next_week_weekday():
    assert parse_when("thứ ba tuần sau lúc 7 giờ tối", NOW).due == at(15, 19)
    assert parse_when("chủ nhật tuần tới 9 giờ sáng", NOW).due == at(20, 9)
    assert parse_when("thứ ba lúc 7 giờ tối", NOW).due == at(8, 19)


def test_intent_only_model_runs_reminders(store):
    talk = Talk(store)
    assert talk.say("Nhắc tôi gọi điện cho mẹ lúc 8 giờ tối mai") == (
        "Được rồi, mình sẽ nhắc bạn gọi điện cho mẹ lúc tám giờ tối ngày mai."
    )
    assert talk.say("Xem các lời nhắc của tôi") == (
        "Bạn có một lời nhắc: gọi điện cho mẹ lúc tám giờ tối ngày mai."
    )
    assert talk.say("Xóa lời nhắc gọi điện cho mẹ").startswith("Xóa lời nhắc gọi điện cho mẹ")
    assert talk.say("đồng ý", label="out_of_scope") == R.DELETED
    assert store.scheduled() == []


def test_joint_without_task_falls_back_to_rules(store):
    intent = joint("reminder_create", ("TIME", "8 giờ"))
    reply = Talk(store).say("8 giờ tối mai nhắc tôi tưới cây", intent=intent)
    assert reply == "Được rồi, mình sẽ nhắc bạn tưới cây lúc tám giờ tối ngày mai."


def test_joint_non_reminder_sub_action_uses_rules(store):
    # Overridden to a reminder by wording, Joint's focus sub-action is not a reminder action.
    intent = {"label": "focus_session_control", "sub_action": "focus_start", "slots": []}
    reply = Talk(store).say("Nhắc tôi nộp bài lúc 8 giờ tối mai", "focus_session_control", intent)
    assert reply == "Được rồi, mình sẽ nhắc bạn nộp bài lúc tám giờ tối ngày mai."


@pytest.mark.parametrize(
    ("said", "label"),
    [
        ("Xem lịch sử nhà Trần có gì hay?", "open_question"),
        ("Đọc lại lịch sử bài học.", "repeat_response"),
        ("Bạn nhắc tôi câu vừa rồi được không?", "repeat_response"),
        ("Nhắc lại câu trả lời đi.", "repeat_response"),
        ("Xem lịch thi đấu bóng đá.", "out_of_scope"),
        ("Hủy lịch họp với sếp trên Google Calendar.", "out_of_scope"),
        ("Bắt đầu tập trung 25 phút.", "focus_session_control"),
        ("Đổi lịch sử thành môn phụ được không?", "open_question"),
    ],
)
def test_other_requests_are_left_alone(store, said, label):
    assert Talk(store).say(said, label=label) is None


@pytest.mark.parametrize(
    "said",
    ["Xem lịch của tôi", "Nhắc lại lịch ngày mai", "Xem các lời nhắc", "Đọc lại lịch đã lưu"],
)
def test_own_schedule_wording_is_a_lookup(store, said):
    assert Talk(store).say(said, label="out_of_scope") in (R.NONE_SAVED, R.NONE_THAT_DAY)


def test_appointment_wording(store):
    # Sentences said to the board on 2026-12-08 that failed before.
    talk = Talk(store)
    assert talk.say("Đặt lịch hẹn khám bác sĩ cho tôi lúc tám giờ ngày mai.") == (
        "Được rồi, mình sẽ nhắc bạn khám bác sĩ lúc tám giờ sáng ngày mai."
    )
    talk.say("Nhắc tôi gọi điện cho mẹ lúc 9 giờ tối mai.")
    assert talk.say("Xóa hết lịch hẹn cho tôi.") == (
        "Xóa hai lời nhắc: khám bác sĩ, gọi điện cho mẹ nhé? Bạn nói đồng ý để xóa."
    )
    assert talk.say("Đồng ý.", label="out_of_scope") == R.DELETED
    assert store.scheduled() == []


@pytest.mark.parametrize(
    "said", ["xóa hết lời hẹn", "Hủy cuộc hẹn khám bác sĩ.", "Xóa lịch hẹn khám bác sĩ."]
)
def test_delete_appointment_even_when_model_says_focus(store, said):
    talk = Talk(store)
    talk.say("Đặt lịch hẹn khám bác sĩ lúc 8 giờ sáng mai.")
    assert talk.say(said, label="focus_session_control").startswith("Xóa lời nhắc khám bác sĩ")


def test_new_reminder_replaces_a_draft(store):
    talk = Talk(store)
    assert talk.say("Nhắc tôi học bài.") == R.NO_TIME
    assert talk.say("Đặt lịch hẹn khám bác sĩ lúc 8 giờ sáng mai.") == (
        "Được rồi, mình sẽ nhắc bạn khám bác sĩ lúc tám giờ sáng ngày mai."
    )
