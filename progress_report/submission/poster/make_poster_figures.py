"""The charts on the poster, drawn at the size they are printed so the text stays 24 pt or more.

Usage:  python make_poster_figures.py        (about 1 minute, no GPU)

Reads the five prediction files in ../bonus/, MELD's manifest and ../bonus/sample.flac.
Scores and intervals use the same functions as ../bonus/eval.py, so they match the results table.
Colours are the colour-blind safe Okabe-Ito set, and markers or hatching repeat what colour says.
Writes figures/*.png.
"""
import importlib.util
from pathlib import Path

import librosa
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

HERE = Path(__file__).resolve().parent
FILES = HERE.parent / "bonus"
FIG = HERE / "figures"
MANIFEST = HERE.parents[2] / "data" / "manifest.csv"
LABELS = ["anger", "joy", "neutral", "sadness"]
DPI = 150

spec = importlib.util.spec_from_file_location("report_eval", FILES / "eval.py")
report = importlib.util.module_from_spec(spec)  # the report's own macro-F1 and interval
spec.loader.exec_module(report)

COLOUR = {"Human": "#000000", "Algorithm": "#E69F00", "ML": "#0072B2", "LLM": "#CC79A7"}
NAME = {"Human": "Human", "Algorithm": "Rules", "ML": "ML", "LLM": "LLM"}
HATCH = {"Algorithm": "//", "ML": "", "LLM": "xx"}
EMOTION_COLOUR = {"anger": "#D55E00", "joy": "#F0E442", "neutral": "#BBBBBB", "sadness": "#56B4E9"}
EMOTION_HATCH = {"anger": "//", "joy": "..", "neutral": "", "sadness": "\\\\"}

plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 24,
                     "axes.labelsize": 25, "xtick.labelsize": 24, "ytick.labelsize": 24,
                     "legend.fontsize": 24, "axes.spines.top": False, "axes.spines.right": False,
                     "hatch.linewidth": 1.6})


def save(fig, name):
    fig.savefig(FIG / name, dpi=DPI)
    plt.close(fig)
    print("wrote figures/" + name)


def load():
    df = pd.read_csv(FILES / "ground_truth.csv")
    for name, file, column in [("Algorithm", "symbolic_eval.csv", "Algorithmic Prediction"),
                               ("ML", "ml_eval.csv", "ML Prediction"),
                               ("LLM", "llm_eval.csv", "LLM Prediction"),
                               ("Human", "human_eval.csv", "Human Prediction")]:
        preds = pd.read_csv(FILES / file)[["Example ID", column]].rename(columns={column: name})
        df = df.merge(preds, on="Example ID", how="left", validate="one_to_one")
    return df


def sample_figure():
    """The example input: waveform and log-mel spectrogram of sample.flac."""
    y, sr = librosa.load(FILES / "sample.flac", sr=16000, mono=True)
    mel = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=sr, n_fft=400, hop_length=160,
                                                             n_mels=64), ref=1.0)
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10.6, 5.2), sharex=True,
                                      gridspec_kw={"height_ratios": [1, 1.5]})
    top.plot(np.arange(len(y)) / sr, y, lw=0.6, color="#0072B2")
    top.set_yticks([])
    top.set_ylabel("sound")
    bottom.imshow(mel, aspect="auto", origin="lower", cmap="magma",
                  extent=[0, len(y) / sr, 0, 64])
    bottom.set_yticks([])
    bottom.set_ylabel("pitch →")
    bottom.set_xlabel("seconds")
    fig.subplots_adjust(left=0.07, right=0.99, top=0.99, bottom=0.2, hspace=0.06)
    save(fig, "sample.png")


def label_figure(df):
    meld = pd.read_csv(MANIFEST)
    meld = meld[meld["emotion"].isin(LABELS) & meld["duration_s"].between(1.0, 10.0)]
    rows = [(f"Train {sum(meld['split'] == 'train'):,}", meld[meld["split"] == "train"]["emotion"]),
            (f"Dev {sum(meld['split'] == 'dev'):,}", meld[meld["split"] == "dev"]["emotion"]),
            (f"Test {len(df):,}", df["Label"]),
            (f"Human {df['Human'].notna().sum()}", df[df["Human"].notna()]["Label"])]
    fig, ax = plt.subplots(figsize=(10.6, 4.3))
    for i, (name, labels) in enumerate(rows[::-1]):
        left = 0
        for emotion in LABELS:
            share = (labels == emotion).mean()
            ax.barh(i, share, left=left, height=0.72, color=EMOTION_COLOUR[emotion],
                    hatch=EMOTION_HATCH[emotion], edgecolor="white",
                    label=emotion if i == 0 else None)
            if share >= 0.085:
                ax.text(left + share / 2, i, f"{share:.0%}", ha="center", va="center", fontsize=24,
                        bbox=dict(facecolor="white", edgecolor="none", pad=1.2))
            left += share
    ax.set_yticks(range(4), [r[0] for r in rows[::-1]])
    ax.set_xlim(0, 1)
    ax.set_xticks([])
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.4, 0.04), frameon=False,
              handlelength=1.3, columnspacing=0.9, handletextpad=0.4)
    fig.subplots_adjust(left=0.2, right=0.995, top=0.99, bottom=0.16)
    save(fig, "labels.png")


def score_figure(df):
    """Macro-F1 with 95% intervals, on the human subset and on the full test set."""
    human = df[df["Human"].notna()]
    rows = ["Human", "Algorithm", "ML", "LLM", "Neutral"]
    fig, ax = plt.subplots(figsize=(13.6, 7.2))
    for i, who in enumerate(rows):
        y0 = len(rows) - 1 - i
        for part, offset, marker, filled in [(human, 0.18, "o", False), (df, -0.18, "s", True)]:
            if who == "Human" and part is df:
                ax.text(0.575, y0 - 0.2, "not labelled", va="center", color="#555555", fontsize=24,
                        style="italic")
                continue
            pred = part[who] if who != "Neutral" else pd.Series(["neutral"] * len(part))
            score = report.macro_f1(part["Label"], pred)
            lo, hi = report.bootstrap_interval(part["Label"], pred)
            colour = COLOUR.get(who, "#777777")
            ax.plot([lo, hi], [y0 + offset] * 2, color=colour, lw=5, solid_capstyle="butt")
            ax.plot(score, y0 + offset, marker, ms=17, mew=3.5, color=colour,
                    mfc=colour if filled else "white")
            ax.text(hi + 0.008, y0 + offset, f"{score:.2f}", va="center", fontsize=25,
                    fontweight="bold" if filled else "normal")
    ax.set_yticks(range(len(rows)), ["Always\nneutral", "LLM", "ML", "Rules", "Human"])
    ax.set_xlim(0, 0.72)
    ax.set_xlabel("macro-F1 (higher is better), bar = 95% interval")
    ax.grid(axis="x", color="#dddddd")
    ax.set_axisbelow(True)
    ax.plot([], [], "o", ms=17, mew=3.5, color="#333333", mfc="white", ls="none",
            label="100 human-labelled clips")
    ax.plot([], [], "s", ms=17, color="#333333", ls="none", label="all 1,983 test clips")
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2, frameon=False,
              handletextpad=0.3)
    fig.subplots_adjust(left=0.115, right=0.985, top=0.9, bottom=0.135)
    save(fig, "scores.png")


def emotion_figure(df):
    fig, ax = plt.subplots(figsize=(13.6, 6.0))
    x = np.arange(4)
    for i, who in enumerate(["Algorithm", "ML", "LLM"]):
        values = f1_score(df["Label"], df[who], labels=LABELS, average=None, zero_division=0)
        bars = ax.bar(x + (i - 1) * 0.27, values, 0.25, color=COLOUR[who], hatch=HATCH[who],
                      edgecolor="white", label=NAME[who])
        ax.bar_label(bars, labels=[f"{v:.2f}" for v in values], padding=3, fontsize=24)
    ax.set_xticks(x, LABELS)
    ax.set_ylim(0, 0.84)
    ax.set_yticks([0, 0.2, 0.4, 0.6])
    ax.set_ylabel("F1, all test clips")
    ax.legend(ncol=3, loc="upper left", frameon=False)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.98, bottom=0.1)
    save(fig, "per_emotion.png")


def confusion_figure(df):
    short = ["ang", "joy", "neu", "sad"]
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 5.4))
    for ax, who in zip(axes, ["Algorithm", "ML", "LLM"]):
        cm = confusion_matrix(df["Label"], df[who], labels=LABELS)
        share = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(share, cmap="Blues", vmin=0, vmax=0.8)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{share[i, j]:.0%}", ha="center", va="center", fontsize=25,
                        color="white" if share[i, j] > 0.45 else "black",
                        fontweight="bold" if i == j else "normal")
        ax.set_title(NAME[who], fontsize=28, fontweight="bold")
        ax.set_xticks(range(4), short)
        ax.set_yticks(range(4), LABELS if ax is axes[0] else [""] * 4)
        ax.tick_params(length=0)
        ax.set_xlabel("answered")
    axes[0].set_ylabel("true emotion")
    fig.subplots_adjust(left=0.12, right=0.995, top=0.91, bottom=0.17, wspace=0.08)
    save(fig, "confusions.png")


def overlap_figure(df):
    """On how many test clips are ML and the LLM right, together or alone?"""
    ml, llm = df["ML"] == df["Label"], df["LLM"] == df["Label"]
    parts = [("both right", ml & llm, "#BBBBBB", ""), ("only ML", ml & ~llm, COLOUR["ML"], ""),
             ("only LLM", ~ml & llm, COLOUR["LLM"], "xx"), ("neither", ~ml & ~llm, "#FFFFFF", "//")]
    fig, ax = plt.subplots(figsize=(10.45, 2.5))
    left = 0
    for name, mask, colour, hatch in parts:
        n = int(mask.sum())
        ax.barh(0, n, left=left, height=0.8, color=colour, hatch=hatch,
                edgecolor="#555555" if colour == "#FFFFFF" else "white")
        ax.text(left + n / 2, 0, f"{n}", ha="center", va="center", fontsize=28, fontweight="bold",
                bbox=dict(facecolor="white", edgecolor="none", pad=2))
        ax.text(left + n / 2, -0.62, name, ha="center", va="top", fontsize=24)
        left += n
    ax.set_xlim(0, left)
    ax.set_ylim(-1.35, 0.45)
    ax.axis("off")
    fig.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.01)
    save(fig, "overlap.png")


def main():
    FIG.mkdir(exist_ok=True)
    df = load()
    sample_figure()
    label_figure(df)
    score_figure(df)
    emotion_figure(df)
    confusion_figure(df)
    overlap_figure(df)


if __name__ == "__main__":
    main()
