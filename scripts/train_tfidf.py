import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.intent import TfidfIntentClassifier, tfidf_normalize

REPO = "nguen2929/minimate_intent"
FILE = "minimate_synthetic_dataset.csv"
# The 1796-row dataset the team's minimate_synthetic_v1 pipeline was trained on.
BASELINE_REVISION = "0d3046e67b9036a446b6c67e5055997013ed8f4a"
BASELINE_DIR = "models/minimate_synthetic_v1"
OOS = "out_of_scope"
GROUP = "paraphrase_group_id"
CONSTRAINTS = {"min_acc_accepted": 0.95, "max_false_accept_oos": 0.10, "max_false_reject": 0.15}
THRESHOLDS = np.round(np.arange(0.15, 0.951, 0.05), 2)
GRID = [(analyzer, c) for analyzer in ("word", "char_wb") for c in (0.5, 1, 2, 4)]


def fetch(revision: str) -> tuple[Path, str]:
    from huggingface_hub import HfApi, hf_hub_download

    commit = HfApi().dataset_info(REPO, revision=revision).sha
    path = hf_hub_download(REPO, FILE, repo_type="dataset", revision=commit)
    return Path(path), commit


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df[["id", "text", "intent", "sub_label", GROUP]].dropna(subset=["text", "intent", GROUP])
    df = df.assign(text=df["text"].str.strip(), intent=df["intent"].str.strip())
    df = df[(df["text"] != "") & (df["intent"] != "")]
    df = df.drop_duplicates(subset=["text", "intent"]).reset_index(drop=True)
    df["norm"] = df["text"].map(tfidf_normalize)
    if df.groupby("norm")["intent"].nunique().max() > 1:
        raise ValueError("A normalized text has more than one intent")
    if df.groupby(GROUP)["intent"].nunique().max() > 1:
        raise ValueError("A paraphrase group has more than one intent")
    return df


def split(df: pd.DataFrame, seed: int):
    """Same group split as bamibert-intents-finetune.ipynb, so the test groups match."""
    rng = np.random.default_rng(seed)
    core = df[GROUP].str.startswith("core_")
    train, val, test = set(df.loc[core, GROUP]), set(), set()
    for intent, part in df[~core].groupby("intent"):
        groups = sorted(part[GROUP].unique())
        n = max(1, round(len(groups) * 0.15))
        sub_labels = set(part["sub_label"].dropna())
        for _ in range(1000):
            shuffled = rng.permutation(groups)
            tr = set(shuffled[2 * n :])
            if sub_labels <= set(part.loc[part[GROUP].isin(tr), "sub_label"].dropna()):
                break
        else:
            raise ValueError(f"Cannot keep every sub-label of {intent} in train")
        train |= tr
        val |= set(shuffled[:n])
        test |= set(shuffled[n : 2 * n])
    train_df, val_df, test_df = (df[df[GROUP].isin(g)] for g in (train, val, test))
    # Normalization can make texts from different groups identical. Keep those in train only.
    val_df = val_df[~val_df["norm"].isin(train_df["norm"])]
    test_df = test_df[~test_df["norm"].isin(set(train_df["norm"]) | set(val_df["norm"]))]
    return train_df, val_df.drop_duplicates("norm"), test_df.drop_duplicates("norm")


def build(analyzer: str, c: float):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    ngrams = (1, 2) if analyzer == "word" else (3, 5)
    vectorizer = TfidfVectorizer(
        preprocessor=tfidf_normalize,
        lowercase=False,
        analyzer=analyzer,
        ngram_range=ngrams,
        sublinear_tf=True,
    )
    classifier = LogisticRegression(C=c, class_weight="balanced", max_iter=2000, random_state=42)
    return Pipeline([("tfidf", vectorizer), ("clf", classifier)])


def predict(classifier, texts) -> tuple[np.ndarray, np.ndarray]:
    probabilities = classifier.model.predict_proba(list(texts))
    return np.array(classifier.labels)[probabilities.argmax(1)], probabilities.max(1)


def policy(labels, predicted, confidence, threshold: float) -> dict[str, float]:
    accepted = (confidence >= threshold) & (predicted != OOS)
    oos = labels == OOS
    right = predicted[accepted] == labels[accepted]
    return {
        "threshold": float(threshold),
        "accepted_acc": float(right.mean()) if accepted.any() else float("nan"),
        "oos_false_accept": float(accepted[oos].mean()) if oos.any() else 0.0,
        "false_reject": float((~accepted[~oos]).mean()) if (~oos).any() else 0.0,
        "clarify_rate": float((confidence < threshold).mean()),
    }


def passes(row: dict) -> bool:
    return (
        row["accepted_acc"] >= CONSTRAINTS["min_acc_accepted"]
        and row["oos_false_accept"] <= CONSTRAINTS["max_false_accept_oos"]
        and row["false_reject"] <= CONSTRAINTS["max_false_reject"]
    )


def scores(classifier, part: pd.DataFrame) -> dict:
    from sklearn.metrics import accuracy_score, f1_score

    labels = part["intent"].to_numpy()
    predicted, confidence = predict(classifier, part["text"])
    return {
        "rows": len(part),
        "accuracy": float(accuracy_score(labels, predicted)),
        "f1_macro": float(f1_score(labels, predicted, average="macro", zero_division=0)),
        **policy(labels, predicted, confidence, classifier.threshold),
    }


def team_recipe(path: Path, holdout: set) -> TfidfIntentClassifier:
    """The team's deployed recipe (word 1-2, C=2, threshold 0.40) on the dataset they used, with
    pause/resume moved to out_of_scope as they did, minus every text in our validation or test."""
    old = clean(pd.read_csv(path, encoding="utf-8-sig"))
    moved = (old["intent"] == "focus_session_control") & old["sub_label"].isin(["pause", "resume"])
    old.loc[moved, "intent"] = OOS
    old = old[~old["norm"].isin(holdout)]
    print(f"Team recipe: {len(old)} rows of the baseline dataset, {int(moved.sum())} moved to OOS")
    return TfidfIntentClassifier(
        build("word", 2).fit(old["text"], old["intent"].to_numpy(str)), 0.4
    )


def compare(models: dict, test_df: pd.DataFrame) -> dict:
    from sklearn.metrics import f1_score

    pause_resume = test_df["sub_label"].isin(["pause", "resume"]) & (
        test_df["intent"] == "focus_session_control"
    )
    subsets = {"all test": test_df, "without pause/resume": test_df[~pause_resume]}
    report = {name: {} for name in subsets}
    for subset, part in subsets.items():
        print(f"\n{subset} ({len(part)} rows)")
        print(
            f"  {'model':12} {'acc':>6} {'f1':>6} {'thr':>5} {'acc_acc':>8} {'oos_fa':>7} "
            f"{'f_rej':>6} {'clarify':>8}"
        )
        for name, classifier in models.items():
            row = report[subset][name] = scores(classifier, part)
            print(
                f"  {name:12} {row['accuracy']:6.3f} {row['f1_macro']:6.3f} "
                f"{row['threshold']:5.2f} {row['accepted_acc']:8.3f} "
                f"{row['oos_false_accept']:7.3f} {row['false_reject']:6.3f} "
                f"{row['clarify_rate']:8.3f}"
            )
    labels = sorted(test_df["intent"].unique())
    print("\nper-class F1 on all test")
    print(f"  {'intent':24}" + "".join(f"{name:>13}" for name in models))
    per_class = {
        name: f1_score(
            test_df["intent"],
            predict(c, test_df["text"])[0],
            labels=labels,
            average=None,
            zero_division=0,
        )
        for name, c in models.items()
    }
    for index, label in enumerate(labels):
        print(f"  {label:24}" + "".join(f"{per_class[n][index]:13.3f}" for n in models))
    report["per_class_f1"] = {n: dict(zip(labels, map(float, v))) for n, v in per_class.items()}
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Retrain the TF-IDF + LR intent pipeline and compare it to the team's"
    )
    parser.add_argument("--input", type=Path, help=f"local CSV instead of {REPO} from the Hub")
    parser.add_argument("--revision", default="main", help="dataset branch or commit")
    parser.add_argument("--output", type=Path, help="default: models/minimate_tfidf_<commit>")
    parser.add_argument("--baseline", default=BASELINE_DIR, help="pipeline to compare; '' skips")
    parser.add_argument(
        "--baseline-revision",
        default=BASELINE_REVISION,
        help="dataset commit the baseline was trained on; '' skips the team-recipe model",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    import joblib
    import sklearn

    if args.input:
        path, commit = args.input, None
    else:
        path, commit = fetch(args.revision)
        print(f"Dataset {REPO}@{commit}")
    raw = path.read_bytes()
    df = clean(pd.read_csv(path, encoding="utf-8-sig"))
    train_df, val_df, test_df = split(df, args.seed)
    print(f"Rows {len(df)}: train {len(train_df)}, validation {len(val_df)}, test {len(test_df)}")

    val_labels = val_df["intent"].to_numpy()
    best = None
    for analyzer, c in GRID:
        model = build(analyzer, c).fit(train_df["text"], train_df["intent"].to_numpy(str))
        predicted, _ = predict(TfidfIntentClassifier(model, 0.0), val_df["text"])
        from sklearn.metrics import f1_score

        f1 = f1_score(val_labels, predicted, average="macro", zero_division=0)
        print(f"  {analyzer:8} C={c:<4g} val f1_macro {f1:.4f}")
        if best is None or f1 > best[0]:
            best = (f1, analyzer, c, model)
    f1, analyzer, c, model = best
    print(f"Chose {analyzer} C={c:g} (val f1_macro {f1:.4f})")

    predicted, confidence = predict(TfidfIntentClassifier(model, 0.0), val_df["text"])
    table = [policy(val_labels, predicted, confidence, t) for t in THRESHOLDS]
    feasible = [row for row in table if passes(row)]
    selected = (
        min(feasible, key=lambda r: (r["false_reject"], r["threshold"])) if feasible else None
    )
    if selected is None:
        selected = min(table, key=lambda r: r["false_reject"])
        print("No threshold meets the constraints; the server will refuse this pipeline")
    print("Validation at threshold:", {k: round(v, 4) for k, v in selected.items()})

    output = args.output or Path("models") / f"minimate_tfidf_{(commit or 'local')[:8]}"
    output.mkdir(parents=True, exist_ok=True)
    model_path = output / "intent_pipeline.joblib"
    joblib.dump(model, model_path)
    config = {
        "model_file": model_path.name,
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "labels": [str(label) for label in model.classes_],
        "fallback_intent": OOS,
        "threshold": selected["threshold"],
        "constraints_met": bool(feasible),
        "constraints": CONSTRAINTS,
        "selected_metrics": selected,
        "model_config": {
            "analyzer": analyzer,
            "ngram_range": list(build(analyzer, c).named_steps["tfidf"].ngram_range),
            "C": c,
            "val_f1_macro": f1,
        },
        "dataset": {
            "repo": REPO if commit else str(path),
            "revision": commit,
            "csv_sha256": hashlib.sha256(raw).hexdigest(),
        },
        "split": {
            "seed": args.seed,
            "train": len(train_df),
            "validation": len(val_df),
            "test": len(test_df),
        },
        "sklearn_version": sklearn.__version__,
    }
    (output / "inference_config.json").write_text(json.dumps(config, indent=2) + "\n")

    if config["constraints_met"]:
        models = {"retrained": TfidfIntentClassifier.load(str(output))}
    else:
        models = {"retrained": TfidfIntentClassifier(model, selected["threshold"])}
    if args.baseline and Path(args.baseline).is_dir():
        models["team"] = TfidfIntentClassifier.load(args.baseline)
    elif args.baseline:
        print(f"Baseline {args.baseline} not found; skipping the comparison")
    if args.baseline_revision:
        baseline_path, _ = fetch(args.baseline_revision)
        seen = set(clean(pd.read_csv(baseline_path, encoding="utf-8-sig"))["norm"])
        print(
            f"{test_df['norm'].isin(seen).mean():.0%} of test texts are in the baseline dataset,"
            " so the team pipeline may have trained on them"
        )
        models["team_recipe"] = team_recipe(
            baseline_path, set(val_df["norm"]) | set(test_df["norm"])
        )
    report = compare(models, test_df)
    (output / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    test_df.drop(columns="norm").to_csv(output / "test_split.csv", index=False)
    print(f"\nSaved {output}")
    return 0 if config["constraints_met"] else 1


if __name__ == "__main__":
    sys.exit(main())
