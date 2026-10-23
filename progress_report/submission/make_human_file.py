"""Writes human_eval.csv (Lab 2 format) from annotator A's label sheet.

Run after labelling:  python make_human_file.py

The annotator heard anonymised files (clip_001.wav ...). This maps each one back to its
MELD test ID, so the Example IDs match ground_truth.csv and symbolic_eval.csv.
Unlabelled clips are left out.
  human_eval.csv   Example ID, Human Prediction, Notes
"""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
PIPELINE = HERE.parent  # the progress_report folder


def main():
    sheet = pd.read_csv(PIPELINE / "human_labelling" / "labels_annotator_A.csv",
                        dtype=str).fillna("")
    eval_set = pd.read_csv(PIPELINE / "outputs" / "eval_set.csv")
    sheet = sheet[sheet["label"].str.strip() != ""].merge(
        eval_set[["item", "clip_id"]], on="item")
    notes = ("heard as " + sheet["item"] + ", confidence "
             + sheet["confidence_1to3"].str.strip())
    notes = notes.where(sheet["notes"].str.strip() == "",
                        notes + "; " + sheet["notes"].str.strip())
    out = pd.DataFrame({
        "Example ID": sheet["clip_id"],
        "Human Prediction": sheet["label"].str.strip().str.lower(),
        "Notes": notes
    })
    out.to_csv(HERE / "human_eval.csv", index=False)
    print(f"human_eval.csv: {len(out)} labelled clips")


if __name__ == "__main__":
    main()
