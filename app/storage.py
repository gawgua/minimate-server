import sqlite3
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

REMINDER_STATUSES = ("scheduled", "done", "cancelled")
DELIVERY_STATUSES = ("pending", "delivered", "failed")

# Each entry upgrades the schema by one PRAGMA user_version. Append; never edit a shipped one.
MIGRATIONS = (
    """
    CREATE TABLE reminders (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        content TEXT NOT NULL CHECK (content <> ''),
        due_at TEXT NOT NULL,
        repeat_rule TEXT,
        timezone TEXT NOT NULL DEFAULT 'Asia/Ho_Chi_Minh',
        status TEXT NOT NULL DEFAULT 'scheduled'
            CHECK (status IN ('scheduled', 'done', 'cancelled')),
        transcript TEXT NOT NULL,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    );
    CREATE INDEX reminders_due ON reminders (status, due_at);
    CREATE TABLE reminder_deliveries (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        reminder_id INTEGER NOT NULL REFERENCES reminders (id) ON DELETE CASCADE,
        scheduled_at TEXT NOT NULL,
        status TEXT NOT NULL CHECK (status IN ('pending', 'delivered', 'failed')),
        error TEXT,
        delivered_at TEXT,
        UNIQUE (reminder_id, scheduled_at)
    );
    """,
)


def utc_text(moment: datetime) -> str:
    """Timestamps are stored as UTC ISO 8601 so text order is time order."""
    if moment.tzinfo is None:
        raise ValueError("Reminder times must be timezone-aware")
    return moment.astimezone(UTC).isoformat(timespec="seconds")


def now_utc() -> datetime:
    return datetime.now(UTC)


@dataclass(frozen=True)
class Reminder:
    id: int
    content: str
    due_at: datetime
    repeat_rule: str | None
    timezone: str
    status: str
    transcript: str
    created_at: datetime

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> "Reminder":
        return cls(
            row["id"],
            row["content"],
            datetime.fromisoformat(row["due_at"]),
            row["repeat_rule"],
            row["timezone"],
            row["status"],
            row["transcript"],
            datetime.fromisoformat(row["created_at"]),
        )


class ReminderStore:
    """SQLite store for reminders and their deliveries. One connection, guarded by a lock."""

    def __init__(self, connection: sqlite3.Connection):
        self.connection = connection
        self._lock = threading.Lock()

    @classmethod
    def open(cls, path: str) -> "ReminderStore":
        if path != ":memory:":
            Path(path).expanduser().parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(path, check_same_thread=False, timeout=5)
        try:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute("PRAGMA journal_mode = WAL")
            migrate(connection)
        except Exception:
            connection.close()
            raise
        return cls(connection)

    def close(self):
        with self._lock:
            self.connection.close()

    def add(
        self,
        content: str,
        due_at: datetime,
        transcript: str,
        repeat_rule: str | None = None,
        timezone: str = "Asia/Ho_Chi_Minh",
    ) -> Reminder:
        content = content.strip()
        if not content:
            raise ValueError("Reminder content must not be empty")
        stamp = utc_text(now_utc())
        with self._lock, self.connection:
            cursor = self.connection.execute(
                "INSERT INTO reminders (content, due_at, repeat_rule, timezone, transcript,"
                " created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (content, utc_text(due_at), repeat_rule, timezone, transcript, stamp, stamp),
            )
        return self.get(cursor.lastrowid)

    def get(self, reminder_id: int) -> Reminder | None:
        with self._lock:
            row = self.connection.execute(
                "SELECT * FROM reminders WHERE id = ?", (reminder_id,)
            ).fetchone()
        return Reminder.from_row(row) if row else None

    def scheduled(self, limit: int = 50) -> list[Reminder]:
        with self._lock:
            rows = self.connection.execute(
                "SELECT * FROM reminders WHERE status = 'scheduled' ORDER BY due_at, id LIMIT ?",
                (limit,),
            ).fetchall()
        return [Reminder.from_row(row) for row in rows]

    def due(self, now: datetime) -> list[Reminder]:
        with self._lock:
            rows = self.connection.execute(
                "SELECT * FROM reminders WHERE status = 'scheduled' AND due_at <= ?"
                " ORDER BY due_at, id",
                (utc_text(now),),
            ).fetchall()
        return [Reminder.from_row(row) for row in rows]

    def set_status(self, reminder_id: int, status: str) -> bool:
        if status not in REMINDER_STATUSES:
            raise ValueError(f"Unknown reminder status: {status}")
        with self._lock, self.connection:
            cursor = self.connection.execute(
                "UPDATE reminders SET status = ?, updated_at = ? WHERE id = ?",
                (status, utc_text(now_utc()), reminder_id),
            )
        return cursor.rowcount == 1

    def reschedule(self, reminder_id: int, due_at: datetime) -> bool:
        with self._lock, self.connection:
            cursor = self.connection.execute(
                "UPDATE reminders SET due_at = ?, updated_at = ? WHERE id = ?",
                (utc_text(due_at), utc_text(now_utc()), reminder_id),
            )
        return cursor.rowcount == 1

    def release_delivery(self, reminder_id: int, scheduled_at: datetime) -> None:
        """Forget a pending claim, so the occurrence can be delivered again later."""
        with self._lock, self.connection:
            self.connection.execute(
                "DELETE FROM reminder_deliveries"
                " WHERE reminder_id = ? AND scheduled_at = ? AND status = 'pending'",
                (reminder_id, utc_text(scheduled_at)),
            )

    def claim_delivery(self, reminder_id: int, scheduled_at: datetime) -> bool:
        """Record that one occurrence is being delivered. False if it was already claimed."""
        with self._lock, self.connection:
            cursor = self.connection.execute(
                "INSERT OR IGNORE INTO reminder_deliveries (reminder_id, scheduled_at, status)"
                " VALUES (?, ?, 'pending')",
                (reminder_id, utc_text(scheduled_at)),
            )
        return cursor.rowcount == 1

    def finish_delivery(
        self, reminder_id: int, scheduled_at: datetime, error: str | None = None
    ) -> None:
        status = "failed" if error else "delivered"
        with self._lock, self.connection:
            self.connection.execute(
                "UPDATE reminder_deliveries SET status = ?, error = ?, delivered_at = ?"
                " WHERE reminder_id = ? AND scheduled_at = ?",
                (status, error, utc_text(now_utc()), reminder_id, utc_text(scheduled_at)),
            )


def migrate(connection: sqlite3.Connection) -> None:
    version = connection.execute("PRAGMA user_version").fetchone()[0]
    if version > len(MIGRATIONS):
        raise RuntimeError(
            f"Database schema version {version} is newer than this server ({len(MIGRATIONS)})"
        )
    for number, script in enumerate(MIGRATIONS[version:], start=version + 1):
        # executescript commits first, so each step runs in its own explicit transaction.
        connection.executescript(f"BEGIN; {script} PRAGMA user_version = {number}; COMMIT;")
