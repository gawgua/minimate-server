import sqlite3
from datetime import UTC, datetime, timedelta, timezone
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from app.asr import ASRService
from app.main import app
from app.storage import MIGRATIONS, ReminderStore

VN = timezone(timedelta(hours=7))
EIGHT_PM = datetime(2026, 12, 8, 20, 0, tzinfo=VN)


@pytest.fixture
def store(tmp_path):
    store = ReminderStore.open(str(tmp_path / "data" / "minimate.db"))
    yield store
    store.close()


def test_schema_and_reopen(tmp_path):
    path = tmp_path / "nested" / "minimate.db"
    ReminderStore.open(str(path)).close()
    store = ReminderStore.open(str(path))
    version = store.connection.execute("PRAGMA user_version").fetchone()[0]
    tables = {
        row[0]
        for row in store.connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }
    store.close()
    assert version == len(MIGRATIONS)
    assert {"reminders", "reminder_deliveries"} <= tables


def test_newer_schema_is_refused(tmp_path):
    path = tmp_path / "minimate.db"
    with sqlite3.connect(path) as connection:
        connection.execute(f"PRAGMA user_version = {len(MIGRATIONS) + 1}")
    with pytest.raises(RuntimeError, match="newer"):
        ReminderStore.open(str(path))


def test_add_and_read(store):
    reminder = store.add("  học bài ", EIGHT_PM, "nhắc mình tám giờ tối học bài")
    assert reminder.content == "học bài"
    assert reminder.due_at == EIGHT_PM and reminder.due_at.tzinfo == UTC
    assert (reminder.status, reminder.repeat_rule, reminder.timezone) == (
        "scheduled",
        None,
        "Asia/Ho_Chi_Minh",
    )
    assert store.get(reminder.id) == reminder
    assert store.get(reminder.id + 1) is None


@pytest.mark.parametrize(
    ("content", "due_at", "message"),
    [(" ", EIGHT_PM, "empty"), ("học bài", datetime(2026, 12, 8, 20), "timezone-aware")],
)
def test_add_rejects_bad_input(store, content, due_at, message):
    with pytest.raises(ValueError, match=message):
        store.add(content, due_at, "x")


def test_scheduled_due_and_status(store):
    later = store.add("ngủ", EIGHT_PM + timedelta(hours=2), "x")
    first = store.add("học bài", EIGHT_PM, "x", repeat_rule="daily")
    assert [r.id for r in store.scheduled()] == [first.id, later.id]
    assert store.due(EIGHT_PM - timedelta(seconds=1)) == []
    assert [r.id for r in store.due(EIGHT_PM)] == [first.id]
    assert store.set_status(first.id, "done")
    assert [r.id for r in store.scheduled()] == [later.id]
    assert not store.set_status(999, "cancelled")
    with pytest.raises(ValueError, match="status"):
        store.set_status(later.id, "snoozed")


def test_each_occurrence_is_delivered_once(store):
    reminder = store.add("học bài", EIGHT_PM, "x")
    assert store.claim_delivery(reminder.id, EIGHT_PM)
    assert not store.claim_delivery(reminder.id, EIGHT_PM)
    store.finish_delivery(reminder.id, EIGHT_PM, error="speaker failed")
    row = store.connection.execute("SELECT status, error FROM reminder_deliveries").fetchone()
    assert tuple(row) == ("failed", "speaker failed")
    with pytest.raises(sqlite3.IntegrityError):
        store.claim_delivery(999, EIGHT_PM)
    store.connection.execute("DELETE FROM reminders")
    assert store.connection.execute("SELECT COUNT(*) FROM reminder_deliveries").fetchone()[0] == 0


def test_lifespan_opens_and_closes_database(monkeypatch, tmp_path, service):
    monkeypatch.setattr(ASRService, "load", Mock(return_value=service))
    with TestClient(app):
        store = app.state.reminders
        assert (tmp_path / "data" / "minimate.db").is_file()
        assert store.add("học bài", EIGHT_PM, "x").id == 1
    assert app.state.reminders is None
    with pytest.raises(sqlite3.ProgrammingError):
        store.connection.execute("SELECT 1")


def test_bad_database_aborts_startup(monkeypatch, tmp_path, service):
    (tmp_path / "not-a-db").write_bytes(b"x" * 4096)
    monkeypatch.setenv("DB_PATH", str(tmp_path / "not-a-db"))
    loader = Mock(return_value=service)
    monkeypatch.setattr(ASRService, "load", loader)
    with pytest.raises(sqlite3.DatabaseError), TestClient(app):
        pytest.fail("App should not start")
    loader.assert_not_called()
