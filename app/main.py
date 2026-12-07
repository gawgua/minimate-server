import asyncio
import logging
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime
from itertools import count
from zoneinfo import ZoneInfo

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse

from .asr import ASRService
from .audio import clean_pcm16, pcm16_to_float32
from .config import MODEL_ID, RATE, Settings
from .dashboard import HISTORY_LIMIT, LOG_LIMIT, Clip, DeviceLog
from .dashboard import router as dashboard_router
from .faces import reply_face
from .focus import FOCUS_INTENTS, focus_reply, parse_state
from .logging_config import configure_logging
from .protocol import (
    DIAGNOSTIC_SUBPROTOCOL,
    INTENT_IDS,
    INTENT_LABELS,
    LOG_PREFIX,
    MAX_LOG_CHARS,
    NO_INTENT,
    Recording,
)
from .reminder_push import DeviceLink, ReminderDispatcher
from .reminders import REMINDER_INTENT, Dialogue, respond
from .replies import REPLIES, reply_text
from .simulate import router as simulate_router
from .storage import ReminderStore
from .tts import TTSService

log = logging.getLogger(__name__)
RETURN_CHUNK_BYTES = 1600


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        settings = Settings.load()
        configure_logging(settings.log_level)
        app.state.settings = settings
        store = ReminderStore.open(settings.db_path)
    except Exception:
        log.exception("Database startup failed")
        raise
    log.info("Using database %s", settings.db_path)
    try:
        service = await asyncio.to_thread(ASRService.load, settings)
    except Exception:
        log.exception("ASR startup failed")
        store.close()
        raise
    try:
        tts = (
            await asyncio.to_thread(TTSService.load, settings.tts_voice)
            if settings.tts_enabled
            else None
        )
    except Exception:
        log.exception("TTS startup failed")
        await service.close()
        store.close()
        raise
    app.state.tts = tts
    app.state.service = service
    app.state.reminders = store
    dispatcher = ReminderDispatcher(store, tts)
    app.state.dispatcher = dispatcher
    delivery = asyncio.create_task(dispatcher.run())
    app.state.recordings.clear()
    app.state.device_logs.clear()
    try:
        yield
    finally:
        delivery.cancel()
        await asyncio.gather(delivery, return_exceptions=True)
        app.state.dispatcher = None
        await service.close()
        app.state.recordings.clear()
        app.state.device_logs.clear()
        app.state.service = None
        app.state.tts = None
        app.state.reminders = None
        store.close()


app = FastAPI(title="ESP32 Vietnamese ASR", lifespan=lifespan)
app.state.service = None
app.state.tts = None
app.state.reminders = None
app.state.dispatcher = None
app.state.recordings = deque(maxlen=HISTORY_LIMIT)
app.state.device_logs = deque(maxlen=LOG_LIMIT)
log_seq = count(1)
app.include_router(dashboard_router)
app.include_router(simulate_router)


@app.get("/")
async def info():
    return {"service": app.title, "websocket": "/ws/asr", "sample_rate": RATE}


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "model": getattr(getattr(app.state, "settings", None), "model_id", MODEL_ID),
    }


@app.get("/ready")
async def ready():
    service = app.state.service
    available = service is not None and service.ready
    return JSONResponse({"ready": available}, status_code=200 if available else 503)


@app.websocket("/ws/asr")
async def asr_socket(ws: WebSocket):
    diagnostics = DIAGNOSTIC_SUBPROTOCOL in ws.scope.get("subprotocols", ())
    await ws.accept(subprotocol=DIAGNOSTIC_SUBPROTOCOL if diagnostics else None)
    service = app.state.service
    if service is None or not service.ready:
        await ws.close(code=1013)
        return
    settings = app.state.settings
    device = ws.client.host if ws.client else "unknown"
    recording = Recording(settings.min_samples, settings.max_samples)
    tts = app.state.tts
    last_reply = None  # (text, pcm) of the last spoken reply, for repeat_response.
    focus_capable = False  # The device announced it runs the focus timer (`CAP focus`).
    face_capable = False  # The device draws the face the server names (`CAP face`).
    focus_state = None  # What the device last reported with `FOCUS <state> <seconds>`.
    store, dispatcher = app.state.reminders, app.state.dispatcher
    zone = ZoneInfo(settings.timezone)
    dialogue = Dialogue()  # A delete waiting for yes or no.
    link = DeviceLink(ws, device)  # Registered for pushed reminders after `CAP remind`.

    async def send_error(message: str):
        link.busy = False
        async with link.send_lock:
            if diagnostics:
                await ws.send_json({"error": message})
            else:
                await ws.send_text(str(NO_INTENT))

    log.info("Client connected")
    try:
        while service.ready:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                return
            try:
                if msg.get("bytes") is not None:
                    link.busy = True  # No reminder interrupts a recording or its reply.
                    recording.append(msg["bytes"])
                    continue
                text = msg.get("text")
                if text is not None and text.startswith(LOG_PREFIX):
                    # Device logs never touch the current recording.
                    message = text[len(LOG_PREFIX) :][:MAX_LOG_CHARS]
                    app.state.device_logs.append(DeviceLog(next(log_seq), device, message))
                    log.info("Device %s: %s", device, message)
                    continue
                if text == "CAP focus":
                    focus_capable = True
                    continue
                if text == "CAP face":
                    face_capable = True
                    continue
                if text == "CAP remind":
                    dispatcher.add(link)
                    continue
                if text is not None and text.startswith("REMIND "):
                    link.acknowledge(text)
                    continue
                if text is not None and text.startswith("FOCUS "):
                    focus_state = parse_state(text) or focus_state
                    continue
                if text != "END":
                    continue
                pcm = recording.finish()
            except ValueError as exc:
                await send_error(str(exc))
                continue
            if pcm is None:
                link.busy = False
                continue
            link.busy = True
            filtered_pcm = await asyncio.to_thread(clean_pcm16, pcm, settings.highpass_hz)
            duration = len(pcm) / (2 * RATE)
            clip = Clip(pcm, filtered_pcm)
            app.state.recordings.append(clip)
            log.info("Recording received: %.3fs", duration)
            if log.isEnabledFor(logging.DEBUG):
                original = pcm16_to_float32(pcm)
                magnitudes = np.abs(original)
                peak = np.max(magnitudes)
                signal_rms = np.std(original)
                clipped = np.count_nonzero(magnitudes >= 32767 / 32768)
                log.debug(
                    "PCM levels peak=%.6f signal_rms=%.6f clipped=%d/%d",
                    peak,
                    signal_rms,
                    clipped,
                    len(original),
                )
            try:
                result = await service.transcribe(pcm16_to_float32(filtered_pcm))
            except asyncio.CancelledError:
                clip.error = "Transcription interrupted"
                raise
            except Exception:
                clip.error = "Inference failed"
                log.exception("Inference failed")
                await send_error(clip.error)
                continue
            intent_id = result.pop("intent_id")
            label = INTENT_LABELS[intent_id] if intent_id != NO_INTENT else None
            # The reminder dialogue goes first: it answers pending questions, finishes a
            # half-said reminder, and takes explicit reminder wording under any intent.
            reminder_text = None
            if result["text"]:
                reminder_text = await asyncio.to_thread(
                    respond,
                    store,
                    dialogue,
                    result["text"],
                    label,
                    result["intent"],
                    datetime.now(zone),
                )
            if reminder_text is not None:
                intent_id = INTENT_IDS[REMINDER_INTENT]
                label = REMINDER_INTENT
            focus_text, command = None, None
            if label in FOCUS_INTENTS and focus_capable:
                focus_text, command = focus_reply(
                    label, result["text"], focus_state, REPLIES[label]
                )
            clip.result = {
                "type": "transcription",
                "language": "vi",
                "duration": duration,
                **result,
                "reply": None,
                "focus": command.wire() if command else None,
            }
            if tts is None:
                audio = filtered_pcm
            else:
                audio = b""
                try:
                    if intent_id == INTENT_IDS["repeat_response"] and last_reply is not None:
                        text, audio = last_reply
                        tts_seconds = 0.0
                    else:
                        text = (
                            focus_text
                            or reminder_text
                            or await reply_text(intent_id, result["text"])
                        )
                        audio, tts_seconds = await tts.speak(text)
                        last_reply = text, audio
                    clip.result["reply"] = {
                        "text": text,
                        "seconds": len(audio) / (2 * RATE),
                        "tts_seconds": tts_seconds,
                    }
                    clip.reply_pcm = audio
                    log.info("Reply: %s", text)
                except Exception:
                    # The intent still reaches the device, just without speech.
                    log.exception("Text to speech failed")
            clip.result["reminder"] = reminder_text
            face = reply_face(label, reminder_text, command, focus_text)
            clip.result["face"] = face
            async with link.send_lock:
                if face_capable:
                    await ws.send_text(f"FACE {face}")
                if command:
                    # Before the audio: the device treats the first plain intent frame as the end.
                    await ws.send_text(command.wire())
                for start in range(0, len(audio), RETURN_CHUNK_BYTES):
                    await ws.send_bytes(audio[start : start + RETURN_CHUNK_BYTES])
                if diagnostics:
                    await ws.send_json(clip.result)
                else:
                    await ws.send_text(str(intent_id))
            link.busy = False
    except WebSocketDisconnect:
        pass
    finally:
        dispatcher.remove(link)
        log.info("Client disconnected")
