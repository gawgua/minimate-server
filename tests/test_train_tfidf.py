import csv
import json

from app.intent import TfidfIntentClassifier
from app.protocol import INTENT_LABELS
from scripts import train_tfidf

FILLER = ["nhé", "đi", "nha", "giúp mình", "với", "ạ", "nào"]


def write_dataset(path):
    rows = []
    for index, intent in enumerate(INTENT_LABELS):
        words = [f"từ{index}x{k}" for k in range(4)]
        for group in range(8):
            for sentence in range(3):
                text = f"{words[group % 4]} {words[(group + 1) % 4]} {FILLER[sentence]} {group}"
                rows.append(
                    [f"{intent}-{group}-{sentence}", text, intent, "main", f"g{index}-{group}"]
                )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "text", "intent", "sub_label", "paraphrase_group_id"])
        writer.writerows(rows)


def test_train_tfidf_round_trip(tmp_path):
    data, output = tmp_path / "data.csv", tmp_path / "out"
    write_dataset(data)
    args = ["--input", str(data), "--output", str(output), "--baseline", ""]
    assert train_tfidf.main([*args, "--baseline-revision", ""]) == 0
    config = json.loads((output / "inference_config.json").read_text())
    assert config["constraints_met"] and set(config["labels"]) == set(INTENT_LABELS)
    classifier = TfidfIntentClassifier.load(str(output))
    assert classifier.classify("từ2x0 từ2x1 nhé")["label"] == INTENT_LABELS[2]
    assert "all test" in json.loads((output / "comparison.json").read_text())
