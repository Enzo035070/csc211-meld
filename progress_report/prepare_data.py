"""Step 1: download MELD audio, build the fixed evaluation set and the human labelling pack.

Run once:  python prepare_data.py

Downloads only the dev and test splits (about 0.4 GB), not train:
  - test  -> the 200-clip evaluation set (same clips for every approach, now and later)
  - dev   -> used to tune the symbolic rules, so the test clips stay unseen
"""
import shutil
import tarfile

import numpy as np
import pandas as pd
import soundfile as sf
from huggingface_hub import hf_hub_download

import config as C

MIN_SEC, MAX_SEC = 1.0, 10.0   # skip clips too short to judge or too long to label quickly


def download_split(split):
    csv_path = hf_hub_download(C.HF_REPO, f"{split}.csv", repo_type="dataset", local_dir=C.DATA_DIR)
    audio_root = C.DATA_DIR / split
    if not audio_root.exists():
        tar_path = hf_hub_download(C.HF_REPO, f"archive/{split}.tar.gz", repo_type="dataset",
                                   local_dir=C.DATA_DIR)
        print(f"Extracting {split} audio ...")
        with tarfile.open(tar_path) as tar:
            tar.extractall(C.DATA_DIR, filter="data")
    return csv_path


def load_split(split):
    df = pd.read_csv(download_split(split), index_col=0)
    df["clip_id"] = "dia" + df["Dialogue_ID"].astype(str) + "_utt" + df["Utterance_ID"].astype(str)
    df["path"] = [str(C.DATA_DIR / split / f"{c}.flac") for c in df["clip_id"]]
    df["label"] = df.apply(C.map_label, axis=1)
    df = df[df["label"].notna()].copy()

    durations = []
    for p in df["path"]:
        try:
            durations.append(sf.info(p).duration)
        except Exception:          # missing or corrupt file
            durations.append(np.nan)
    df["duration"] = durations
    df = df[df["duration"].between(MIN_SEC, MAX_SEC)]
    df["split"] = split
    keep = ["clip_id", "split", "path", "label", "Emotion", "Sentiment", "Speaker", "Utterance", "duration"]
    return df[keep].reset_index(drop=True)


def main():
    C.OUT_DIR.mkdir(exist_ok=True)
    dev, test = load_split("dev"), load_split("test")

    # Tuning set for the symbolic rules: all usable dev clips
    dev.to_csv(C.OUT_DIR / "tuning_set.csv", index=False)

    # Fixed, class-balanced evaluation set from test
    eval_set = pd.concat([
        test[test["label"] == lab].sample(n=min(C.CLIPS_PER_CLASS, (test["label"] == lab).sum()),
                                          random_state=C.SEED)
        for lab in C.LABELS
    ])
    eval_set = eval_set.sample(frac=1, random_state=C.SEED).reset_index(drop=True)  # shuffle
    eval_set.insert(0, "item", [f"clip_{i+1:03d}" for i in range(len(eval_set))])
    eval_set.to_csv(C.OUT_DIR / "eval_set.csv", index=False)

    # Human labelling pack: anonymised WAVs + blank sheets (no transcript, no answer)
    if C.HUMAN_DIR.exists():
        shutil.rmtree(C.HUMAN_DIR)
    clips_dir = C.HUMAN_DIR / "clips"
    clips_dir.mkdir(parents=True)
    for item, path in zip(eval_set["item"], eval_set["path"]):
        audio, sr = sf.read(path)
        sf.write(clips_dir / f"{item}.wav", audio, sr)

    sheet = pd.DataFrame({"item": eval_set["item"], "label": "", "confidence_1to3": "", "notes": ""})
    for who in ("A", "B"):
        sheet.to_csv(C.HUMAN_DIR / f"labels_annotator_{who}.csv", index=False)

    (C.HUMAN_DIR / "INSTRUCTIONS.txt").write_text(
        f"Listen to each clip in clips/ in order and fill in your own labels CSV.\n"
        f"Allowed labels (type exactly): {', '.join(C.LABELS)}\n"
        f"Judge from what you hear, as a listener would. Do not look at eval_set.csv.\n"
        f"Do not discuss clips with your partner until both of you are finished.\n"
        f"confidence_1to3: 1 = guessing, 3 = sure.\n"
        f"Write your start and end time at the top of notes for the first and last clip "
        f"(needed for the cost comparison).\n"
    )

    print(f"Label set: {C.LABEL_SET} -> {C.LABELS}")
    print(f"Tuning clips (dev): {len(dev)}")
    print(f"Eval clips (test):  {len(eval_set)}")
    print(eval_set["label"].value_counts().to_string())
    print(f"Human labelling pack written to {C.HUMAN_DIR}")


if __name__ == "__main__":
    main()
