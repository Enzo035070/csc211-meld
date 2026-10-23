"""Computes every number in the progress report's results table from the three CSVs.

Run:  python eval.py

Inputs (in this folder): ground_truth.csv, human_eval.csv, symbolic_eval.csv
  - human evaluation subset: the clips in human_eval.csv
  - full test set: every clip in ground_truth.csv (the subset is part of it)
Primary metric: macro-F1 over anger, joy, neutral and sadness, with a 95% bootstrap
interval. Secondary, on the human subset only: accuracy and F1 for each emotion.
Also prints the label mix of both sets, an "always neutral" reference, the human
confusion matrix on the subset, and the algorithm's confusion matrix and per-emotion
F1 on the full test set.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

HERE = Path(__file__).resolve().parent
LABELS = ["anger", "joy", "neutral", "sadness"]
SEED, RESAMPLES = 211, 2000


def macro_f1(truth, pred):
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
    truth = pd.read_csv(HERE / "ground_truth.csv")
    human = pd.read_csv(HERE / "human_eval.csv")
    algo = pd.read_csv(HERE / "symbolic_eval.csv")
    full = truth.merge(algo, on="Example ID", validate="one_to_one")
    assert len(full) == len(truth), "symbolic_eval.csv must cover the full test set"
    subset = full.merge(human[["Example ID", "Human Prediction"]], on="Example ID",
                        validate="one_to_one")
    assert len(subset) == len(human), \
        "every human_eval.csv clip must be in ground_truth.csv"
    rows = [
        ("Human baseline", subset["Human Prediction"], "n/a"),
        ("Algorithmic approach (acoustic rules)", subset["Algorithmic Prediction"],
         primary(full["Label"], full["Algorithmic Prediction"])),
        ('Reference: always "neutral"', ["neutral"] * len(subset),
         primary(full["Label"], ["neutral"] * len(full))),
    ]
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

    print("\nHuman baseline on the human evaluation subset "
          "(rows: true label, columns: prediction)")
    print(pd.crosstab(subset["Label"], subset["Human Prediction"]).reindex(
        index=LABELS, columns=LABELS, fill_value=0).to_string())

    print("\nAlgorithmic approach on the full test set "
          "(rows: true label, columns: prediction)")
    print(pd.crosstab(full["Label"], full["Algorithmic Prediction"]).reindex(
        index=LABELS, columns=LABELS, fill_value=0).to_string())
    per_emotion = f1_score(full["Label"], full["Algorithmic Prediction"], labels=LABELS,
                           average=None, zero_division=0)
    print("F1 anger / joy / neutral / sadness, full test set: " +
          " / ".join(f"{f:.2f}" for f in per_emotion))


if __name__ == "__main__":
    main()
