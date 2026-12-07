import logging
import math
import os
import re
from dataclasses import dataclass
from decimal import Decimal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from dotenv import load_dotenv

MODEL_ID = "duclvQ/qwen3-asr-1.7b-vimd-full"
INTENT_MODEL_DIR = "models/hf_intent_v4"
INTENT_TFIDF_DIR = "models/minimate_synthetic_v1"
INTENT_JOINT_DIR = "models/hf_joint_v3"
INTENT_MODELS = ("roberta_v4", "joint_v3", "tfidf_lr")
DB_PATH = "data/minimate.db"
TIMEZONE = "Asia/Ho_Chi_Minh"
RATE = 16000
TTS_VOICE = "vi_VN-vais1000-medium"
# Piper voice names: <lang>_<REGION>-<dataset>-<quality>, e.g. vi_VN-vais1000-medium.
VOICE_NAME = re.compile(
    r"(?P<lang>[a-z]{2,3})_(?P<region>[A-Z]{2})-(?P<dataset>\w+?)-(?P<quality>x_low|low|medium|high)"
)


@dataclass(frozen=True)
class Settings:
    model_id: str
    device: str
    dtype: str
    tokens: int
    min_samples: int
    max_samples: int
    host: str
    port: int
    log_level: str
    intent_enabled: bool
    intent_model_dir: str
    highpass_hz: int
    intent_default_model: str
    intent_tfidf_dir: str
    tts_enabled: bool = True
    tts_voice: str = TTS_VOICE
    db_path: str = DB_PATH
    intent_joint_dir: str = INTENT_JOINT_DIR
    timezone: str = TIMEZONE

    @classmethod
    def load(cls):
        load_dotenv(".env")
        env = os.environ.get
        if int(env("SAMPLE_RATE", "16000")) != RATE:
            raise ValueError("SAMPLE_RATE must be 16000")
        if env("ASR_LANGUAGE", "Vietnamese") != "Vietnamese":
            raise ValueError("ASR_LANGUAGE must be Vietnamese")
        if int(env("MAX_CONCURRENT_INFERENCES", "1")) != 1:
            raise ValueError("MAX_CONCURRENT_INFERENCES must be 1")
        low = Decimal(env("MIN_AUDIO_SECONDS", "0.4")) * RATE
        high = Decimal(env("MAX_AUDIO_SECONDS", "20")) * RATE
        if not low.is_finite() or not high.is_finite():
            raise ValueError("Audio durations must be finite")
        minimum, maximum = math.ceil(low), math.floor(high)
        if not 0 < minimum <= maximum:
            raise ValueError("Invalid audio duration limits")
        tokens = int(env("MAX_NEW_TOKENS", "256"))
        port = int(env("PORT", "8000"))
        level = env("LOG_LEVEL", "INFO").upper()
        if tokens < 1 or not 1 <= port <= 65535 or level not in logging.getLevelNamesMapping():
            raise ValueError("Invalid token limit, port, or log level")
        intent_enabled = env("INTENT_ENABLED", "true").strip().lower()
        if intent_enabled not in {"true", "false"}:
            raise ValueError("INTENT_ENABLED must be true or false")
        highpass_hz = int(env("HIGHPASS_HZ", "100"))
        if not 0 <= highpass_hz <= 300:
            raise ValueError("HIGHPASS_HZ must be between 0 and 300")
        intent_model_dir = os.path.expanduser(env("INTENT_MODEL_DIR", INTENT_MODEL_DIR).strip())
        if intent_enabled == "true" and not intent_model_dir:
            raise ValueError("INTENT_MODEL_DIR must be set when intent classification is enabled")
        intent_default_model = env("INTENT_DEFAULT_MODEL", "roberta_v4").strip()
        if intent_default_model not in INTENT_MODELS:
            raise ValueError(f"INTENT_DEFAULT_MODEL must be one of {', '.join(INTENT_MODELS)}")
        intent_tfidf_dir = os.path.expanduser(env("INTENT_TFIDF_DIR", INTENT_TFIDF_DIR).strip())
        tts_enabled = env("TTS_ENABLED", "true").strip().lower()
        if tts_enabled not in {"true", "false"}:
            raise ValueError("TTS_ENABLED must be true or false")
        tts_voice = env("TTS_VOICE", TTS_VOICE).strip()
        if not VOICE_NAME.fullmatch(tts_voice) and not tts_voice.endswith(".onnx"):
            raise ValueError("TTS_VOICE must be a Piper voice name or a local .onnx file")
        db_path = os.path.expanduser(env("DB_PATH", DB_PATH).strip())
        if not db_path:
            raise ValueError("DB_PATH must be set")
        intent_joint_dir = os.path.expanduser(env("INTENT_JOINT_DIR", INTENT_JOINT_DIR).strip())
        if intent_enabled == "true" and not intent_joint_dir:
            raise ValueError("INTENT_JOINT_DIR must be set when intent classification is enabled")
        timezone = env("TIMEZONE", TIMEZONE).strip()
        try:
            ZoneInfo(timezone)
        except (ValueError, ZoneInfoNotFoundError):
            raise ValueError(f"TIMEZONE is not a known time zone: {timezone}") from None
        return cls(
            env("MODEL_ID", MODEL_ID),
            env("MODEL_DEVICE", "auto"),
            env("MODEL_DTYPE", "auto"),
            tokens,
            minimum,
            maximum,
            env("HOST", "0.0.0.0"),
            port,
            level,
            intent_enabled == "true",
            intent_model_dir,
            highpass_hz,
            intent_default_model,
            intent_tfidf_dir,
            tts_enabled == "true",
            os.path.expanduser(tts_voice),
            db_path,
            intent_joint_dir,
            timezone,
        )
