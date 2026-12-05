"""Computes every number in the bonus progress report's results table from the five CSVs.

Run:  python eval.py

Inputs (in this folder): ground_truth.csv, human_eval.csv, symbolic_eval.csv,
ml_eval.csv, llm_eval.csv
  - human evaluation subset: the clips in human_eval.csv
  - full test set: every clip in ground_truth.csv (the subset is part of it)
Primary metric: macro-F1 over anger, joy, neutral and sadness, with a 95% bootstrap
interval. Secondary, on the human subset: accuracy and F1 for each emotion.
An LLM answer written as INVALID counts as wrong; how many there are is printed.
Also prints the label mix of both sets, an "always neutral" reference, and per-emotion
F1 of every approach on the full test set.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

HERE = Path(__file__).resolve().parent
LABELS = ["anger", "joy", "neutral", "sadness"]
SEED, RESAMPLES = 211, 2000
APPROACHES = [  # (name, file, column) for each approach scored on the full test set
    ("Algorithmic approach (acoustic rules)", "symbolic_eval.csv", "Algorithmic Prediction"),
    ("ML approach (WavLM + Whisper, combined)", "ml_eval.csv", "ML Prediction"),
    ("LLM approach (Whisper words, Llama 3.1 8B)", "llm_eval.csv", "LLM Prediction"),
]


def macro_f1(truth, pred):
    # INVALID is not one of the labels, so it always counts as wrong
    return f1_score(truth, pred, labels=LABELS, average="macro", zero_division=0)


def bootstrap_interval(truth, pred):
    """95% interval for macro-F1 from random resamples (with repeats) of the clips."""
    rng = np.random.default_rng(SEED)
    truth, pred = np.asarray(truth), np.asarray(pred)
    scores = [
        macro_f1(truth[i], pred[i])
        for i in (rng.integers(0, len(truth), len(truth)) for _ in range(RESAMPLES))
    ]
    return np.percentile(scores, [2.5, 97.5])


def primary(truth, pred):
    lo, hi = bootstrap_interval(truth, pred)
    return f"{macro_f1(truth, pred):.3f} [{lo:.2f}, {hi:.2f}]"


def secondary(truth, pred):
    per_emotion = f1_score(truth, pred, labels=LABELS, average=None, zero_division=0)
    return (f"{accuracy_score(truth, pred):.3f}",
            " / ".join(f"{f:.2f}" for f in per_emotion))


def label_mix(labels):
    counts = labels.value_counts().reindex(LABELS, fill_value=0)
    return ", ".join(f"{lab} {n} ({100 * n / len(labels):.0f}%)"
                     for lab, n in counts.items())


def main():
    full = pd.read_csv(HERE / "ground_truth.csv")
    for _, file, column in APPROACHES:
        preds = pd.read_csv(HERE / file).fillna({column: "INVALID"})
        n = len(full)
        full = full.merge(preds[["Example ID", column]], on="Example ID", validate="one_to_one")
        assert len(full) == n, f"{file} must cover the full test set"
    human = pd.read_csv(HERE / "human_eval.csv")
    subset = full.merge(human[["Example ID", "Human Prediction"]], on="Example ID",
                        validate="one_to_one")
    assert len(subset) == len(human), "every human_eval.csv clip must be in ground_truth.csv"

    rows = [("Human baseline", subset["Human Prediction"], "n/a")]
    rows += [(name, subset[column], primary(full["Label"], full[column]))
             for name, _, column in APPROACHES]
    rows.append(('Reference: always "neutral"', ["neutral"] * len(subset),
                 primary(full["Label"], ["neutral"] * len(full))))
    print(f"| Approach | Macro-F1, human evaluation subset (n = {len(subset)}) "
          f"| Macro-F1, full test set (n = {len(full)}) | Accuracy, human subset "
          f"| F1 anger / joy / neutral / sadness, human subset |")
    print("|---|---|---|---|---|")
    for name, pred, full_score in rows:
        acc, per_emotion = secondary(subset["Label"], pred)
        print(f"| {name} | {primary(subset['Label'], pred)} | {full_score} "
              f"| {acc} | {per_emotion} |")

    print("\nMacro-F1 shown with a 95% bootstrap interval (2,000 resamples, seed 211).")
    print(f"Label mix, human evaluation subset: {label_mix(subset['Label'])}")
    print(f"Label mix, full test set:           {label_mix(full['Label'])}")
    print(f"INVALID LLM answers (counted as wrong): "
          f"{(full['LLM Prediction'] == 'INVALID').sum()} of {len(full)}")

    print("\nFull test set: accuracy, then F1 anger / joy / neutral / sadness")
    for name, _, column in APPROACHES:
        acc, per_emotion = secondary(full["Label"], full[column])
        print(f"  {name}: {acc}, {per_emotion}")


if __name__ == "__main__":
    main()
