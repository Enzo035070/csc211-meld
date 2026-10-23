"""Writes ground_truth.csv and symbolic_eval.csv for the full test set. Run once.

Run:  python make_test_files.py

The full test set is every clip in MELD's test split whose emotion is anger, joy,
neutral or sadness and that is 1 to 10 s long: 1,983 clips. Example IDs are MELD's own
test IDs (e.g. dia45_utt6).
  ground_truth.csv    Example ID, Label
  symbolic_eval.csv   Example ID, Algorithmic Prediction (Lab 3 format; the rules run
                      once, unchanged)
"""
import time
from pathlib import Path

import pandas as pd

from symbolic import predict

HERE = Path(__file__).resolve().parent
MELD_DIR = HERE.parents[1] / "data"  # the downloaded MELD folder
LABELS = ["anger", "joy", "neutral", "sadness"]


def full_test_set():
    df = pd.read_csv(MELD_DIR / "manifest.csv")
    keep = ((df["split"] == "test") & df["emotion"].isin(LABELS)
            & df["duration_s"].between(1.0, 10.0))
    return df[keep].reset_index(drop=True)


def main():
    test = full_test_set()
    pd.DataFrame({"Example ID": test["clip_id"], "Label": test["emotion"]}).to_csv(
        HERE / "ground_truth.csv", index=False)

    start = time.perf_counter()
    preds = []
    for i, rel_path in enumerate(test["path"]):
        preds.append(predict(MELD_DIR / rel_path)[0])
        if (i + 1) % 500 == 0:
            print(f"  {i + 1} / {len(test)}")
    seconds = time.perf_counter() - start
    pd.DataFrame({"Example ID": test["clip_id"],
                  "Algorithmic Prediction": preds}).to_csv(HERE / "symbolic_eval.csv",
                                                           index=False)
    print(f"{len(test)} clips: ground_truth.csv and symbolic_eval.csv written "
          f"({seconds:.0f} s, {1000 * seconds / len(test):.0f} ms per clip)")


if __name__ == "__main__":
    main()
