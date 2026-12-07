import hashlib
import importlib
import io
import json
import logging
import math
import re
import unicodedata
import warnings
from pathlib import Path

log = logging.getLogger(__name__)


def no_progress(fraction: float, stage: str):
    pass


# The teammate's hf_intent_v4 export (RoBERTa, ONNX INT8) in Hiepnguyen17/TTNT_MINIMATE.
INTENT_V4_URL = (
    "https://raw.githubusercontent.com/Hiepnguyen17/TTNT_MINIMATE/"
    "68a89c79660032454fff27b9f9bb01cbddeaf444/minimate_intent_v4/models/hf_intent_v4/"
)
INTENT_V4_FILES = {
    "config.json": "e47ca6401aad8625466e1d837fc73c5b26d894b18f7728121467631cd493d659",
    "tokenizer.json": "c171aa7506ea2696f46489e6b44f08d180136aaa8ffbf0c1cc3cd5a97b61cd65",
    "model_int8.onnx": "150c7d95e39d0c400777cc3e488fa835ed557aec42eebec23ba41b282ee7a929",
}
# The model was trained and validated with 64-token inputs.
INTENT_MAX_TOKENS = 64


def fetch_files(directory: Path, url: str, files: dict[str, str], progress=no_progress):
    """Download the pinned files that are missing from directory, checking each SHA-256."""
    import urllib.request

    missing = [name for name in files if not (directory / name).is_file()]
    directory.mkdir(parents=True, exist_ok=True)
    for done, name in enumerate(missing):
        progress(0.6 * done / len(missing), f"Downloading {name}")
        log.info("Downloading %s%s", url, name)
        with urllib.request.urlopen(url + name, timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != files[name]:
            raise ValueError(f"Downloaded {name} does not match its pinned SHA-256")
        part = directory / f"{name}.part"
        part.write_bytes(data)
        part.replace(directory / name)


def fetch_intent_v4(directory: Path, progress=no_progress):
    fetch_files(directory, INTENT_V4_URL, INTENT_V4_FILES, progress)


def onnx_session(path: Path):
    import onnxruntime

    options = onnxruntime.SessionOptions()
    options.inter_op_num_threads = 1
    return onnxruntime.InferenceSession(
        str(path), sess_options=options, providers=["CPUExecutionProvider"]
    )


def softmax(logits):
    import numpy as np

    logits = np.asarray(logits, dtype=np.float64)
    probabilities = np.exp(logits - logits.max())
    return probabilities / probabilities.sum()


class IntentClassifier:
    """The team's RoBERTa intent model (hf_intent_v4), ONNX INT8 on CPU. No threshold."""

    threshold = None

    def __init__(self, session, tokenizer, labels: dict[int, str]):
        self.session = session
        self.tokenizer = tokenizer
        self.labels = labels

    @classmethod
    def load(cls, model_dir: str, progress=no_progress):
        from tokenizers import Tokenizer

        from .config import INTENT_MODEL_DIR

        directory = Path(model_dir).expanduser()
        if directory == Path(INTENT_MODEL_DIR):
            fetch_intent_v4(directory, progress)
        progress(0.6, "Reading config")
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        labels = {int(index): label for index, label in (config.get("id2label") or {}).items()}
        if len(labels) < 2 or set(labels) != set(range(len(labels))):
            raise ValueError("Intent model must provide an id2label entry for each class")
        if any(
            not isinstance(label, str) or not label.strip() or label == f"LABEL_{index}"
            for index, label in labels.items()
        ) or len(set(labels.values())) != len(labels):
            raise ValueError("Intent model must provide distinct intent names in id2label")
        progress(0.7, "Loading tokenizer")
        tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        tokenizer.enable_truncation(max_length=INTENT_MAX_TOKENS)
        progress(0.8, "Loading weights")
        session = onnx_session(directory / "model_int8.onnx")
        inputs = [item.name for item in session.get_inputs()]
        if inputs != ["input_ids", "attention_mask"] or session.get_outputs()[0].shape[-1] != len(
            labels
        ):
            raise ValueError("Intent ONNX model does not match its config")
        return cls(session, tokenizer, labels)

    def classify(self, text: str) -> dict[str, int | str | float]:
        import numpy as np

        encoding = self.tokenizer.encode(text)
        feeds = {
            "input_ids": np.asarray([encoding.ids], dtype=np.int64),
            "attention_mask": np.asarray([encoding.attention_mask], dtype=np.int64),
        }
        probabilities = softmax(self.session.run(None, feeds)[0][0])
        index = int(probabilities.argmax())
        confidence = float(probabilities[index])
        if not math.isfinite(confidence):
            raise ValueError("Intent classifier produced a non-finite score")
        return {"id": index, "label": self.labels[index], "score": confidence}


# The teammate's 3-head hf_joint_v3 export (intent, sub-action, slot BIO), ONNX INT8.
JOINT_V3_URL = (
    "https://raw.githubusercontent.com/Hiepnguyen17/TTNT_MINIMATE/"
    "68a89c79660032454fff27b9f9bb01cbddeaf444/minimate_joint_v3/models/hf_joint_v3/"
)
JOINT_V3_FILES = {
    "joint_config.json": "ff1232f4fca27a65dfa2771a0026380bf51435dfe5101fa4fb6a3856268b6059",
    "tokenizer.json": "c171aa7506ea2696f46489e6b44f08d180136aaa8ffbf0c1cc3cd5a97b61cd65",
    "joint_model_int8.onnx": "4e4abadb168b320f1dc20a101fe133f588112527286c66bc2598641e8352e3d6",
}
# The model sees words, not raw text: the same split as its training code (nlu_joint.py).
JOINT_WORDS = re.compile(r"\d{1,2}[:/hH]\d{1,2}(?:/\d{2,4})?|\d+[hHpP]\b|\w+|[^\w\s]")


def fetch_joint_v3(directory: Path, progress=no_progress):
    fetch_files(directory, JOINT_V3_URL, JOINT_V3_FILES, progress)


def bio_spans(words: list[str], tags: list[str]) -> list[list[str]]:
    """Joins B-/I- word tags into [entity, text] spans. A stray I- starts a new span."""
    spans, label, start = [], None, 0
    for i, tag in enumerate([*tags, "O"]):
        kind = tag[2:] if tag[:2] in ("B-", "I-") else None
        if label is not None and (kind != label or tag.startswith("B-")):
            spans.append([label, " ".join(words[start:i])])
            label = None
        if kind is not None and label is None:
            label, start = kind, i
    return spans


def distinct_names(names, what: str) -> list[str]:
    names = list(names or ())
    if not names or any(not isinstance(n, str) or not n.strip() for n in names):
        raise ValueError(f"Joint model config must name every {what}")
    if len(set(names)) != len(names):
        raise ValueError(f"Joint model config has duplicate {what} names")
    return names


class JointIntentClassifier:
    """The team's 3-head Joint v3 model: intent, sub-action and word-level slots. No threshold."""

    threshold = None

    def __init__(self, session, tokenizer, intents, sub_actions, slot_tags):
        self.session = session
        self.tokenizer = tokenizer
        self.intents = intents
        self.sub_actions = sub_actions
        self.slot_tags = slot_tags

    @classmethod
    def load(cls, model_dir: str, progress=no_progress):
        from tokenizers import Tokenizer

        from .config import INTENT_JOINT_DIR

        directory = Path(model_dir).expanduser()
        if directory == Path(INTENT_JOINT_DIR):
            fetch_joint_v3(directory, progress)
        progress(0.6, "Reading config")
        config = json.loads((directory / "joint_config.json").read_text(encoding="utf-8"))
        intents = distinct_names(config.get("intent_labels"), "intent")
        sub_actions = distinct_names(config.get("sub_action_labels"), "sub-action")
        slot_tags = distinct_names(config.get("slot_labels"), "slot tag")
        if "O" not in slot_tags or any(
            t != "O" and not t.startswith(("B-", "I-")) for t in slot_tags
        ):
            raise ValueError("Joint model slot tags must be O, B-* or I-*")
        progress(0.7, "Loading tokenizer")
        tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        tokenizer.enable_truncation(max_length=int(config.get("max_length", INTENT_MAX_TOKENS)))
        progress(0.8, "Loading weights")
        session = onnx_session(directory / "joint_model_int8.onnx")
        inputs = [item.name for item in session.get_inputs()]
        widths = [output.shape[-1] for output in session.get_outputs()]
        if inputs != ["input_ids", "attention_mask"] or widths != [
            len(intents),
            len(sub_actions),
            len(slot_tags),
        ]:
            raise ValueError("Joint ONNX model does not match its config")
        return cls(session, tokenizer, intents, sub_actions, slot_tags)

    def classify(self, text: str) -> dict:
        import numpy as np

        words = JOINT_WORDS.findall(unicodedata.normalize("NFC", text).strip())
        if not words:
            return {
                "label": "out_of_scope",
                "score": 0.0,
                "sub_action": None,
                "sub_score": 0.0,
                "slots": [],
            }
        encoding = self.tokenizer.encode(words, is_pretokenized=True)
        feeds = {
            "input_ids": np.asarray([encoding.ids], dtype=np.int64),
            "attention_mask": np.asarray([encoding.attention_mask], dtype=np.int64),
        }
        intent_logits, sub_logits, slot_logits = (out[0] for out in self.session.run(None, feeds))
        intent, sub = softmax(intent_logits), softmax(sub_logits)
        index, sub_index = int(intent.argmax()), int(sub.argmax())
        confidence = float(intent[index])
        if not math.isfinite(confidence):
            raise ValueError("Intent classifier produced a non-finite score")
        # Each word takes the tag of its first sub-word token.
        tags = ["O"] * len(words)
        seen = set()
        for position, word in enumerate(encoding.word_ids):
            if word is not None and word not in seen:
                seen.add(word)
                tags[word] = self.slot_tags[int(np.argmax(slot_logits[position]))]
        return {
            "id": index,
            "label": self.intents[index],
            "score": confidence,
            "sub_action": self.sub_actions[sub_index],
            "sub_score": float(sub[sub_index]),
            "slots": bio_spans(words, tags),
        }


def tfidf_normalize(text: str) -> str:
    """Same as normalize() in the TF-IDF training code: NFC, lowercase, punctuation to spaces."""
    t = unicodedata.normalize("NFC", str(text)).lower()
    t = re.sub(r"[^\w\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


# Everything the TF-IDF pipeline pickle may import. Unpickling runs code, so anything else is
# refused. The training code's common.normalize resolves to the copy above.
TFIDF_GLOBALS = {
    ("common", "normalize"): tfidf_normalize,
    # Pipelines retrained by scripts/train_tfidf.py reference this module's copy directly.
    ("app.intent", "tfidf_normalize"): tfidf_normalize,
    **{
        (module, name): None
        for module, name in (
            ("joblib.numpy_pickle", "NumpyArrayWrapper"),
            ("numpy", "dtype"),
            ("numpy", "float64"),
            ("numpy", "ndarray"),
            ("sklearn.feature_extraction.text", "TfidfTransformer"),
            ("sklearn.feature_extraction.text", "TfidfVectorizer"),
            ("sklearn.linear_model._logistic", "LogisticRegression"),
            ("sklearn.pipeline", "Pipeline"),
        )
    },
}


def load_tfidf_pipeline(data: bytes, filename: str):
    from joblib.numpy_pickle import NumpyUnpickler
    from joblib.numpy_pickle_utils import _validate_fileobject_and_memmap

    class AllowlistUnpickler(NumpyUnpickler):
        def find_class(self, module, name):
            if (module, name) not in TFIDF_GLOBALS:
                raise ValueError(f"Intent pipeline references disallowed {module}.{name}")
            return TFIDF_GLOBALS[module, name] or getattr(importlib.import_module(module), name)

    # Unpickle the exact bytes whose checksum was verified.
    with _validate_fileobject_and_memmap(io.BytesIO(data), filename, None) as (fobj, _):
        return AllowlistUnpickler(filename, fobj, True).load()


class TfidfIntentClassifier:
    """TF-IDF + logistic regression export with its validated confidence threshold."""

    def __init__(self, model, threshold: float):
        self.model = model
        self.threshold = threshold
        self.labels = [str(label) for label in model.classes_]

    @classmethod
    def load(cls, artifacts_dir: str, progress=no_progress):
        directory = Path(artifacts_dir).expanduser()
        progress(0.0, "Reading config")
        config = json.loads((directory / "inference_config.json").read_text(encoding="utf-8"))
        if not config.get("constraints_met"):
            raise ValueError("Intent pipeline threshold has not passed validation")
        progress(0.2, "Verifying checksum")
        path = directory / config["model_file"]
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != config["model_sha256"]:
            raise ValueError("Intent pipeline does not match the checksum in inference_config.json")
        progress(0.5, "Loading weights")
        from sklearn.exceptions import InconsistentVersionWarning

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = load_tfidf_pipeline(data, str(path))
        # sklearn warns once per estimator on a version mismatch. Log it once instead.
        saved = set()
        for warning in caught:
            if isinstance(warning.message, InconsistentVersionWarning):
                saved.add(warning.message.original_sklearn_version)
            else:
                warnings.warn_explicit(
                    warning.message, warning.category, warning.filename, warning.lineno
                )
        for version in saved:
            log.warning(
                "TF-IDF pipeline was saved with scikit-learn %s; this server runs a "
                "different version",
                version,
            )
        if {str(label) for label in model.classes_} != set(config["labels"]):
            raise ValueError("Intent pipeline labels do not match inference_config.json")
        threshold = float(config["threshold"])
        if not 0 <= threshold <= 1:
            raise ValueError("Intent pipeline threshold must be between 0 and 1")
        return cls(model, threshold)

    def classify(self, text: str) -> dict[str, str | float]:
        probabilities = self.model.predict_proba([text])[0]
        index = int(probabilities.argmax())
        confidence = float(probabilities[index])
        if not math.isfinite(confidence):
            raise ValueError("Intent classifier produced a non-finite score")
        return {"label": self.labels[index], "score": confidence}
