import hashlib
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from app import intent
from app.intent import INTENT_MAX_TOKENS, IntentClassifier, fetch_intent_v4


@pytest.fixture
def export(monkeypatch, tmp_path):
    config = {"id2label": {"0": "greeting", "1": "weather"}}
    (tmp_path / "config.json").write_text(json.dumps(config))
    session = Mock()
    session.get_inputs.return_value = [
        SimpleNamespace(name="input_ids"),
        SimpleNamespace(name="attention_mask"),
    ]
    session.get_outputs.return_value = [SimpleNamespace(shape=["batch", 2])]
    session.run.return_value = [np.array([[0.0, np.log(4.0)]], dtype=np.float32)]
    tokenizer = Mock()
    tokenizer.encode.return_value = SimpleNamespace(ids=[0, 7, 2], attention_mask=[1, 1, 1])
    ort = SimpleNamespace(SessionOptions=Mock(), InferenceSession=Mock(return_value=session))
    tokenizers = SimpleNamespace(Tokenizer=SimpleNamespace(from_file=Mock(return_value=tokenizer)))
    monkeypatch.setitem(sys.modules, "onnxruntime", ort)
    monkeypatch.setitem(sys.modules, "tokenizers", tokenizers)
    return SimpleNamespace(
        path=str(tmp_path), config=config, session=session, tokenizer=tokenizer, ort=ort
    )


def test_load_and_score(export):
    classifier = IntentClassifier.load(export.path)
    assert classifier.threshold is None
    export.tokenizer.enable_truncation.assert_called_once_with(max_length=INTENT_MAX_TOKENS)
    args = export.ort.InferenceSession.call_args
    assert args.args[0].endswith("model_int8.onnx")
    assert args.kwargs["providers"] == ["CPUExecutionProvider"]

    result = classifier.classify("Trời mưa không?")
    assert result["id"] == 1 and result["label"] == "weather"
    assert result["score"] == pytest.approx(0.8)
    export.tokenizer.encode.assert_called_once_with("Trời mưa không?")
    feeds = export.session.run.call_args.args[1]
    assert feeds["input_ids"].tolist() == [[0, 7, 2]] and feeds["input_ids"].dtype == np.int64
    assert feeds["attention_mask"].tolist() == [[1, 1, 1]]


@pytest.mark.parametrize(
    "labels", [{"0": "greeting"}, {"0": "LABEL_0", "1": "LABEL_1"}, {"0": "a", "1": "a"}]
)
def test_reject_invalid_labels(export, tmp_path, labels):
    (tmp_path / "config.json").write_text(json.dumps({"id2label": labels}))
    with pytest.raises(ValueError, match="id2label"):
        IntentClassifier.load(export.path)


def test_reject_mismatched_onnx(export):
    export.session.get_outputs.return_value = [SimpleNamespace(shape=["batch", 7])]
    with pytest.raises(ValueError, match="does not match"):
        IntentClassifier.load(export.path)


def test_non_finite_score(export):
    export.session.run.return_value = [np.array([[np.nan, 0.0]])]
    with pytest.raises(ValueError, match="non-finite"):
        IntentClassifier.load(export.path).classify("x")


def fake_files(monkeypatch, files):
    monkeypatch.setattr(
        intent,
        "INTENT_V4_FILES",
        {name: hashlib.sha256(data).hexdigest() for name, data in files.items()},
    )
    opened = []

    class Response:
        def __init__(self, url):
            self.data = files[url.rsplit("/", 1)[1]]

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return self.data

    def fake_urlopen(url, timeout):
        opened.append(url)
        return Response(url)

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    return opened


def test_fetch_downloads_only_missing_files(monkeypatch, tmp_path):
    files = {"config.json": b"{}", "model_int8.onnx": b"weights"}
    opened = fake_files(monkeypatch, files)
    directory = tmp_path / "v4"
    directory.mkdir()
    (directory / "config.json").write_bytes(b"{}")
    fetch_intent_v4(directory)
    assert opened == [intent.INTENT_V4_URL + "model_int8.onnx"]
    assert (directory / "model_int8.onnx").read_bytes() == b"weights"
    assert not list(directory.glob("*.part"))


def test_fetch_rejects_checksum_mismatch(monkeypatch, tmp_path):
    fake_files(monkeypatch, {"model_int8.onnx": b"weights"})
    monkeypatch.setitem(intent.INTENT_V4_FILES, "model_int8.onnx", "0" * 64)
    with pytest.raises(ValueError, match="SHA-256"):
        fetch_intent_v4(tmp_path)
    assert not (tmp_path / "model_int8.onnx").exists()


def test_only_default_dir_downloads(export, monkeypatch):
    fetch = Mock()
    monkeypatch.setattr(intent, "fetch_intent_v4", fetch)
    IntentClassifier.load(export.path)
    fetch.assert_not_called()
    monkeypatch.setattr("app.config.INTENT_MODEL_DIR", export.path)
    IntentClassifier.load(export.path)
    fetch.assert_called_once()


JOINT_CONFIG = {
    "intent_labels": ["greeting", "schedule_reminder"],
    "sub_action_labels": ["greeting_hello", "reminder_create"],
    "slot_labels": ["O", "B-TIME", "I-TIME", "B-TASK", "I-TASK"],
    "max_length": 64,
}


@pytest.fixture
def joint(monkeypatch, tmp_path):
    (tmp_path / "joint_config.json").write_text(json.dumps(JOINT_CONFIG))
    session = Mock()
    session.get_inputs.return_value = [
        SimpleNamespace(name="input_ids"),
        SimpleNamespace(name="attention_mask"),
    ]
    session.get_outputs.return_value = [SimpleNamespace(shape=["b", n]) for n in (2, 2, 5)]
    # "Nhắc mình 8 giờ học bài": <s>, one token per word except "học" split in two, </s>.
    tags = [0, 0, 0, 1, 2, 3, 4, 4, 0]
    slot_logits = np.eye(5)[tags] * 5
    session.run.return_value = [
        np.array([[0.0, np.log(9.0)]]),
        np.array([[0.0, np.log(3.0)]]),
        slot_logits[None],
    ]
    encoding = SimpleNamespace(
        ids=list(range(9)), attention_mask=[1] * 9, word_ids=[None, 0, 1, 2, 3, 4, 4, 5, None]
    )
    tokenizer = Mock()
    tokenizer.encode.return_value = encoding
    ort = SimpleNamespace(SessionOptions=Mock(), InferenceSession=Mock(return_value=session))
    tokenizers = SimpleNamespace(Tokenizer=SimpleNamespace(from_file=Mock(return_value=tokenizer)))
    monkeypatch.setitem(sys.modules, "onnxruntime", ort)
    monkeypatch.setitem(sys.modules, "tokenizers", tokenizers)
    return SimpleNamespace(path=str(tmp_path), session=session, tokenizer=tokenizer)


def test_joint_reads_intent_sub_action_and_slots(joint):
    result = intent.JointIntentClassifier.load(joint.path).classify("Nhắc mình 8 giờ học bài.")
    joint.tokenizer.encode.assert_called_once_with(
        ["Nhắc", "mình", "8", "giờ", "học", "bài", "."], is_pretokenized=True
    )
    assert (result["label"], result["sub_action"]) == ("schedule_reminder", "reminder_create")
    assert result["score"] == pytest.approx(0.9) and result["sub_score"] == pytest.approx(0.75)
    assert result["slots"] == [["TIME", "8 giờ"], ["TASK", "học bài"]]


def test_joint_empty_text_is_out_of_scope(joint):
    result = intent.JointIntentClassifier.load(joint.path).classify("  ")
    assert (result["label"], result["slots"]) == ("out_of_scope", [])
    joint.session.run.assert_not_called()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"slot_labels": ["B-TIME", "I-TIME"]}, "slot tags"),
        ({"sub_action_labels": []}, "sub-action"),
        ({"intent_labels": ["greeting", "greeting"]}, "duplicate"),
    ],
)
def test_joint_rejects_bad_config(joint, tmp_path, change, message):
    (tmp_path / "joint_config.json").write_text(json.dumps({**JOINT_CONFIG, **change}))
    with pytest.raises(ValueError, match=message):
        intent.JointIntentClassifier.load(joint.path)


def test_joint_rejects_mismatched_onnx(joint):
    joint.session.get_outputs.return_value = [SimpleNamespace(shape=["b", 2])] * 3
    with pytest.raises(ValueError, match="does not match"):
        intent.JointIntentClassifier.load(joint.path)


@pytest.mark.parametrize(
    ("tags", "spans"),
    [
        (["B-TIME", "I-TIME", "O", "B-TASK"], [["TIME", "a b"], ["TASK", "d"]]),
        (["I-TASK", "I-TASK", "B-TASK", "O"], [["TASK", "a b"], ["TASK", "c"]]),
        (["B-DATE", "I-TIME", "I-TIME", "O"], [["DATE", "a"], ["TIME", "b c"]]),
    ],
)
def test_bio_spans(tags, spans):
    assert intent.bio_spans(["a", "b", "c", "d"], tags) == spans


def test_only_default_joint_dir_downloads(joint, monkeypatch):
    fetch = Mock()
    monkeypatch.setattr(intent, "fetch_joint_v3", fetch)
    intent.JointIntentClassifier.load(joint.path)
    fetch.assert_not_called()
    monkeypatch.setattr("app.config.INTENT_JOINT_DIR", joint.path)
    intent.JointIntentClassifier.load(joint.path)
    fetch.assert_called_once()
