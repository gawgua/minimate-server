import asyncio
import logging
from datetime import timedelta

import numpy as np

from .config import RATE
from .reminders import delivery_text, next_occurrence
from .storage import Reminder, ReminderStore, now_utc

log = logging.getLogger(__name__)

TICK_SECONDS = 1.0
GRACE = timedelta(minutes=10)  # Later than this, a reminder counts as missed.
RETRY = timedelta(seconds=15)  # After a busy or silent device.
ACK_SECONDS = 30.0
CHUNK_BYTES = 1600


def chime() -> bytes:
    """Two soft tones that announce a reminder before the speech, as PCM16 at 16 kHz."""
    parts = []
    for hz in (880, 660):
        t = np.arange(int(RATE * 0.15)) / RATE
        fade = np.minimum(1, np.minimum(t, t[::-1]) / 0.01)
        parts += [0.3 * np.sin(2 * np.pi * hz * t) * fade, np.zeros(int(RATE * 0.06))]
    parts.append(np.zeros(int(RATE * 0.15)))
    return (np.concatenate(parts) * 32767).astype("<i2").tobytes()


class DeviceLink:
    """One connected device that announced `CAP remind`."""

    def __init__(self, ws, address: str):
        self.ws = ws
        self.address = address
        # Held while a reply or a reminder is sent, so their frames never interleave.
        self.send_lock = asyncio.Lock()
        self.busy = False  # A recording is arriving or its reply is on the way.
        self.ack: asyncio.Future | None = None
        self.ack_id: int | None = None

    def acknowledge(self, text: str) -> None:
        """Handles `REMIND OK <id>` and `REMIND BUSY <id>` from the device."""
        parts = text.split()
        if (
            len(parts) == 3
            and parts[1] in ("OK", "BUSY")
            and self.ack is not None
            and not self.ack.done()
            and parts[2] == str(self.ack_id)
        ):
            self.ack.set_result(parts[1] == "OK")

    async def push(self, reminder_id: int, audio: bytes, timeout: float) -> bool:
        """Sends `REMIND <id>`, the audio, `REMIND END`. True once the device starts playing."""
        async with self.send_lock:
            if self.busy:
                return False
            self.ack = asyncio.get_running_loop().create_future()
            self.ack_id = reminder_id
            await self.ws.send_text(f"REMIND {reminder_id}")
            for start in range(0, len(audio), CHUNK_BYTES):
                await self.ws.send_bytes(audio[start : start + CHUNK_BYTES])
            await self.ws.send_text("REMIND END")
        try:
            return await asyncio.wait_for(self.ack, timeout)
        except TimeoutError:
            return False
        finally:
            self.ack = None

    def close(self) -> None:
        if self.ack is not None and not self.ack.done():
            self.ack.set_result(False)


class ReminderDispatcher:
    """Delivers due reminders to connected devices, at most once per occurrence."""

    def __init__(
        self,
        store: ReminderStore,
        tts=None,
        clock=now_utc,
        grace: timedelta = GRACE,
        retry: timedelta = RETRY,
        ack_seconds: float = ACK_SECONDS,
    ):
        self.store = store
        self.tts = tts
        self.clock = clock
        self.grace = grace
        self.retry = retry
        self.ack_seconds = ack_seconds
        self.links: list[DeviceLink] = []
        self.retry_at: dict[int, object] = {}

    def add(self, link: DeviceLink) -> None:
        if link not in self.links:
            self.links.append(link)

    def remove(self, link: DeviceLink) -> None:
        if link in self.links:
            self.links.remove(link)
        link.close()

    async def run(self, interval: float = TICK_SECONDS) -> None:
        while True:
            try:
                await self.tick()
            except Exception:
                log.exception("Reminder delivery failed")
            await asyncio.sleep(interval)

    async def tick(self) -> None:
        now = self.clock()
        for reminder in await asyncio.to_thread(self.store.due, now):
            await self.deliver(reminder, now)

    async def deliver(self, reminder: Reminder, now) -> None:
        if now - reminder.due_at > self.grace:
            log.warning("Reminder %d missed: no device took it in time", reminder.id)
            if self.store.claim_delivery(reminder.id, reminder.due_at):
                self.store.finish_delivery(reminder.id, reminder.due_at, error="missed")
            self.advance(reminder, now)
            return
        if self.retry_at.get(reminder.id, now) > now:
            return
        link = next((link for link in self.links if not link.busy), None)
        if link is None:
            return
        if not self.store.claim_delivery(reminder.id, reminder.due_at):
            # An earlier run claimed it and stopped before moving the reminder on.
            self.advance(reminder, now)
            return
        try:
            delivered = await link.push(reminder.id, await self.audio(reminder), self.ack_seconds)
        except Exception:
            log.exception("Could not send reminder %d to %s", reminder.id, link.address)
            delivered = False
        if delivered:
            self.store.finish_delivery(reminder.id, reminder.due_at)
            self.retry_at.pop(reminder.id, None)
            self.advance(reminder, now)
            log.info("Reminder %d delivered to %s: %s", reminder.id, link.address, reminder.content)
        else:
            self.store.release_delivery(reminder.id, reminder.due_at)
            self.retry_at[reminder.id] = self.clock() + self.retry
            log.info("Reminder %d not taken by %s; retrying", reminder.id, link.address)

    def advance(self, reminder: Reminder, now) -> None:
        following = next_occurrence(reminder.due_at, reminder.repeat_rule, now)
        if following is None:
            self.store.set_status(reminder.id, "done")
        else:
            self.store.reschedule(reminder.id, following)

    async def audio(self, reminder: Reminder) -> bytes:
        speech = b""
        if self.tts is not None:
            try:
                speech, _ = await self.tts.speak(delivery_text(reminder))
            except Exception:
                log.exception("Text to speech failed for reminder %d", reminder.id)
        return chime() + speech
