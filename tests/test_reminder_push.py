import asyncio
import json
import time
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app.main import app
from app.reminder_push import DeviceLink, ReminderDispatcher, chime
from app.storage import ReminderStore

NOW = datetime(2026, 12, 7, 14, 50, tzinfo=UTC)
PCM = bytes(12800)


class FakeSocket:
    """Records frames; answers each `REMIND END` with the given acknowledgement."""

    def __init__(self, reply="OK"):
        self.frames = []
        self.reply = reply
        self.link = None

    async def send_text(self, text):
        self.frames.append(text)
        if text == "REMIND END" and self.reply:
            rid = self.frames[0].split()[1]
            asyncio.get_running_loop().call_soon(
                self.link.acknowledge, f"REMIND {self.reply} {rid}"
            )

    async def send_bytes(self, data):
        assert 0 < len(data) <= 1600
        self.frames.append(data)


class FakeTTS:
    async def speak(self, text):
        return text.encode(), 0.0


@pytest.fixture
def store():
    store = ReminderStore.open(":memory:")
    yield store
    store.close()


def setup(store, reply="OK", **options):
    ws = FakeSocket(reply)
    link = DeviceLink(ws, "10.0.0.2")
    ws.link = link
    clock = Mock(return_value=NOW)
    dispatcher = ReminderDispatcher(store, FakeTTS(), clock=clock, ack_seconds=0.2, **options)
    dispatcher.add(link)
    return SimpleNamespace(ws=ws, link=link, dispatcher=dispatcher, clock=clock)


def status(store, reminder):
    return store.get(reminder.id).status


def deliveries(store):
    return [
        tuple(r) for r in store.connection.execute("SELECT status, error FROM reminder_deliveries")
    ]


def test_due_reminder_is_pushed_and_finished(store):
    reminder = store.add("học bài", NOW - timedelta(seconds=1), "x")
    store.add("ngủ", NOW + timedelta(hours=1), "x")
    run = setup(store)
    asyncio.run(run.dispatcher.tick())
    frames = run.ws.frames
    assert frames[0] == f"REMIND {reminder.id}" and frames[-1] == "REMIND END"
    audio = b"".join(f for f in frames if isinstance(f, bytes))
    assert audio == chime() + "Đến giờ rồi. Nhắc bạn: học bài.".encode()
    assert status(store, reminder) == "done"
    assert deliveries(store) == [("delivered", None)]
    asyncio.run(run.dispatcher.tick())
    assert len([f for f in run.ws.frames if f == "REMIND END"]) == 1


def test_daily_reminder_moves_to_tomorrow(store):
    reminder = store.add("tập thể dục", NOW - timedelta(minutes=1), "x", repeat_rule="daily")
    asyncio.run(setup(store).dispatcher.tick())
    again = store.get(reminder.id)
    assert (again.status, again.due_at) == ("scheduled", reminder.due_at + timedelta(days=1))


@pytest.mark.parametrize("reply", ["BUSY", None])
def test_busy_or_silent_device_retries_later(store, reply):
    reminder = store.add("học bài", NOW, "x")
    run = setup(store, reply)
    asyncio.run(run.dispatcher.tick())
    assert status(store, reminder) == "scheduled" and deliveries(store) == []
    run.ws.frames.clear()
    asyncio.run(run.dispatcher.tick())
    assert run.ws.frames == []  # Waits out the retry delay.
    run.clock.return_value = NOW + timedelta(seconds=16)
    run.ws.reply = "OK"
    asyncio.run(run.dispatcher.tick())
    assert status(store, reminder) == "done"


def test_busy_link_and_no_device_wait(store):
    reminder = store.add("học bài", NOW, "x")
    run = setup(store)
    run.link.busy = True
    asyncio.run(run.dispatcher.tick())
    run.dispatcher.remove(run.link)
    asyncio.run(run.dispatcher.tick())
    assert run.ws.frames == [] and status(store, reminder) == "scheduled"


def test_late_reminder_is_missed(store):
    once = store.add("học bài", NOW - timedelta(minutes=11), "x")
    daily = store.add("uống thuốc", NOW - timedelta(minutes=11), "x", repeat_rule="daily")
    run = setup(store)
    asyncio.run(run.dispatcher.tick())
    assert run.ws.frames == []
    assert status(store, once) == "done"
    assert store.get(daily.id).due_at == daily.due_at + timedelta(days=1)
    assert deliveries(store) == [("failed", "missed"), ("failed", "missed")]


def test_claimed_occurrence_is_not_repeated(store):
    reminder = store.add("học bài", NOW, "x")
    store.claim_delivery(reminder.id, reminder.due_at)  # An earlier run stopped mid-delivery.
    run = setup(store)
    asyncio.run(run.dispatcher.tick())
    assert run.ws.frames == [] and status(store, reminder) == "done"


def test_acknowledge_ignores_other_ids():
    link = DeviceLink(FakeSocket(None), "x")

    async def scenario():
        task = asyncio.create_task(link.push(7, b"\0\0", timeout=0.2))
        await asyncio.sleep(0)
        link.acknowledge("REMIND OK 8")
        link.acknowledge("REMIND MAYBE 7")
        assert not task.done()
        link.acknowledge("REMIND OK 7")
        return await task

    assert asyncio.run(scenario()) is True


def wait_for(check, seconds=5):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if check():
            return
        time.sleep(0.05)
    raise AssertionError("Condition never became true")


def test_websocket_creates_and_delivers_reminder(client, service, ws_reply):
    service.classifier = Mock(threshold=None)
    service.classifier.classify.return_value = {
        "label": "schedule_reminder",
        "score": 0.96,
        "sub_action": "reminder_create",
        "sub_score": 0.97,
        "slots": [["RELATIVE", "một phút sau"], ["TASK", "uống nước"]],
    }
    service.model.transcribe.return_value = [
        SimpleNamespace(text="Một phút sau nhắc tôi uống nước.")
    ]
    store = app.state.reminders
    with client.websocket_connect("/ws/asr") as ws:
        ws.send_text("CAP remind")
        ws.send_bytes(PCM)
        ws.send_text("END")
        intent, audio = ws_reply(ws)
        assert intent == "6" and audio
        [saved] = store.scheduled()
        assert saved.content == "uống nước"
        clip = client.get("/dashboard/recordings").json()[0]
        assert clip["result"]["reminder"].startswith("Được rồi, mình sẽ nhắc bạn uống nước lúc")
        assert clip["result"]["intent"]["slots"][1] == ["TASK", "uống nước"]

        store.reschedule(saved.id, datetime.now(UTC) - timedelta(seconds=1))
        assert ws.receive_text() == f"REMIND {saved.id}"
        end, pushed = ws_reply(ws)
        assert end == "REMIND END" and pushed.startswith(chime())
        ws.send_text(f"REMIND OK {saved.id}")
        wait_for(lambda: store.get(saved.id).status == "done")


def test_device_without_cap_gets_no_reminders(client, service, ws_reply):
    store = app.state.reminders
    reminder = store.add("học bài", datetime.now(UTC) - timedelta(seconds=1), "x")
    with client.websocket_connect("/ws/asr", subprotocols=["asr-json"]) as ws:
        time.sleep(1.5)
        ws.send_bytes(PCM)
        ws.send_text("END")
        assert json.loads(ws_reply(ws)[0])["text"] == "Xin chào"
    assert store.get(reminder.id).status == "scheduled"
