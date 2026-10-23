"""Shared settings for the MELD speech emotion project.

Change LABEL_SET once, then re-run the pipeline. Everything else reads from here.
"""
from pathlib import Path

# "sentiment" -> positive / negative / neutral  (easier, higher human agreement)
# "emotion4"  -> anger / joy / sadness / neutral (more interesting)
LABEL_SET = "emotion4"

CLIPS_PER_CLASS = 50   # eval set size = CLIPS_PER_CLASS x number of classes
SEED = 211             # fixed so the eval set never changes

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"          # downloaded MELD files
OUT_DIR = ROOT / "outputs"        # eval set, predictions, results
HUMAN_DIR = ROOT / "human_labelling"

HF_REPO = "ajyy/MELD_audio"

LABELS = {
    "sentiment": ["negative", "neutral", "positive"],
    "emotion4": ["anger", "joy", "neutral", "sadness"],
}[LABEL_SET]


def map_label(row):
    """Return this project's label for a MELD row, or None to drop the clip."""
    if LABEL_SET == "sentiment":
        return row["Sentiment"]
    emo = row["Emotion"]
    return emo if emo in LABELS else None   # drops fear, disgust, surprise
