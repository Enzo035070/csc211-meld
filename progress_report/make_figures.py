"""Step 12: every figure, drawn from files the other steps wrote (no audio, no GPU).

Run last (any time, and again after new runs):  python make_figures.py
Writes PNGs into figures/:
  training_curves/<run>.png       loss and dev macro-F1 per epoch, one per run
  finetuning_attempts.png         dev macro-F1 per epoch for every fine-tuning attempt
  cnn_tuning.png                  the CNN width chosen on dev
  frozen_tuning.png               the logistic-regression C chosen on dev
  results_full_test.png           macro-F1 of every approach on all 1,983 test clips
  results_eval_set.png            macro-F1 with 95% intervals on the 200 eval clips
  per_class_f1_full_test.png      F1 for each emotion and approach on all test clips
  confusion_matrices/<name>.png   one confusion matrix per approach
  size_vs_score.png               model size against test macro-F1
  training_time.png               training time of each kept run
  label_distribution.png          the mix of emotions in each split
Numbers come from outputs/*.json, outputs/*_predictions.csv, outputs/results_table.md
(run evaluate.py first), dl_runs/*/history.csv and the submission CSV files.
"""
import json
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from sklearn.metrics import confusion_matrix, f1_score

import config as C

FIG_DIR = C.ROOT / "figures"
RUNS = C.ROOT / "dl_runs"
SUB = C.ROOT / "submission"

# one fixed series order and a single hue blue ramp for magnitudes and grey chrome
SURFACE, INK, INK2, MUTED, GRID, AXIS = ("#fcfcfb", "#0b0b0b", "#52514e", "#898781",
                                         "#e1e0d9", "#c3c2b7")
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6",
          "#e34948"]
BLUES = LinearSegmentedColormap.from_list("blues", [
    "#f4f8fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95",
    "#0d366b"
])
plt.rcParams.update({
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "font.family": ["Segoe UI", "DejaVu Sans"],
    "font.size": 10,
    "text.color": INK,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.8,
    "axes.labelcolor": INK2,
    "axes.titlecolor": INK,
    "axes.titlesize": 11,
    "axes.titleweight": "semibold",
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": AXIS,
    "ytick.color": AXIS,
    "xtick.labelcolor": INK2,
    "ytick.labelcolor": INK2,
    "lines.linewidth": 2,
    "lines.solid_capstyle": "round",
    "lines.solid_joinstyle": "round",
    "legend.frameon": False,
})

# kept models as name and test json and eval predictions and column and size and kind
DL = [
    ("CNN (from scratch)", "dl_full_test.json", "dl_predictions.csv", "dl_pred", 27_940,
     "from scratch"),
    ("wav2vec2-base frozen", "pretrained_full_test.json", "pretrained_predictions.csv",
     "pretrained_pred", 94_569_604, "frozen"),
    ("WavLM-large frozen", "pretrained_wavlm-large_full_test.json",
     "pretrained_wavlm-large_predictions.csv", "pretrained_wavlm-large_pred",
     315_716_548, "frozen"),
    ("Whisper large-v3 frozen", "pretrained_whisper-large-v3_full_test.json",
     "pretrained_whisper-large-v3_predictions.csv", "pretrained_whisper-large-v3_pred",
     636_017_924, "frozen"),
    ("wav2vec2-base fine-tuned", "finetuned_full_test.json",
     "finetuned_predictions.csv", "finetuned_pred", 94_569_604, "fine-tuned"),
    ("WavLM-large fine-tuned", "finetuned_wavlm-large_full_test.json",
     "finetuned_wavlm-large_predictions.csv", "finetuned_wavlm-large_pred", 315_716_548,
     "fine-tuned"),
    ("Whisper large-v3 fine-tuned", "finetuned_whisper-large-v3_full_test.json",
     "finetuned_whisper-large-v3_predictions.csv", "finetuned_whisper-large-v3_pred",
     636_017_924, "fine-tuned"),
    ("WavLM + Whisper combined", "ensemble_full_test.json", "ensemble_predictions.csv",
     "ensemble_pred", 315_716_548 + 636_017_924, "combined"),
    # size counts the whole pipeline: Llama 3.1 8B (8.03 B) plus Whisper large-v3 (1.55 B)
    # that writes its input text
    ("Llama 3.1 8B on Whisper text", "llm_full_test.json", "llm_predictions.csv",
     "llm_pred", 8_030_000_000 + 1_550_000_000, "LLM")
]
DL = [m for m in DL if (C.OUT_DIR / m[1]).exists()]
MODEL_RUNS = {
    "finetune": "wav2vec2-base",
    "finetune_wavlm-large": "WavLM-large",
    "finetune_whisper-large-v3": "Whisper large-v3"
}


def save(fig, name):
    path = FIG_DIR / name
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path.relative_to(C.ROOT))


def macro_f1(y, p):
    return f1_score(y, p, labels=C.LABELS, average="macro", zero_division=0)


def ink_on(fill):
    """White text on dark fills, ink on light ones."""
    r, g, b = to_rgb(fill)
    return "white" if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.45 else INK


# training runs
def run_info(name):
    """(model, attempt number or None, title) for a dl_runs folder."""
    if re.fullmatch(r"w\d+_s\d+", name):
        w, s = name[1:].split("_s")
        return "CNN", None, f"CNN, width {w}, seed {s}"
    seed = re.search(r"_seed(\d+)$", name)
    if seed:  # an extra run of a kept recipe and not a new attempt
        model = MODEL_RUNS[name[:seed.start()]]
        return model, None, f"{model} fine-tuning, kept recipe, seed {seed.group(1)}"
    base = re.sub(r"_attempt\d+$", "", name)
    m = re.search(r"_attempt(\d+)$", name)
    if m:
        n = int(m.group(1))
    else:  # the unsuffixed folder is the kept attempt so take the missing number
        others = {int(re.search(r"(\d+)$", p.name).group(1))
                  for p in RUNS.glob(f"{base}_attempt*")}
        n = min(set(range(1, len(others) + 2)) - others)
    return MODEL_RUNS[base], n, f"{MODEL_RUNS[base]} fine-tuning, attempt {n}"


def new_layers_first(name, model, attempt):
    """Runs whose epoch 1 trained only the new layers (not wav2vec2 attempts 1-2)."""
    return model != "CNN" and not (model == "wav2vec2-base" and attempt in (1, 2))


def training_curves():
    choice = json.loads((C.OUT_DIR / "dl_choice.json").read_text())
    runs = {}
    for path in sorted(RUNS.glob("*/history.csv")):
        name = path.parent.name
        h = pd.read_csv(path)
        model, attempt, title = run_info(name)
        runs[name] = (model, attempt, h)
        if model == "CNN" and name == f"w{choice['width']}_s{choice['seed']}":
            title += " (chosen)"
        fig, (ax_l, ax_f) = plt.subplots(1, 2, figsize=(10, 3.4))
        ax_l.plot(h["epoch"], h["train_loss"], color=SERIES[0], label="train")
        if "val_loss" in h:
            ax_l.plot(h["epoch"], h["val_loss"], color=SERIES[1], label="dev")
            ax_l.legend(loc="upper right")
        ax_l.set(title="Loss (class-weighted cross-entropy)", xlabel="epoch")
        ax_f.plot(h["epoch"], h["val_macro_f1"], color=SERIES[0], marker="o",
                  markersize=4)
        b = h["val_macro_f1"].idxmax()
        ax_f.plot(h["epoch"][b], h["val_macro_f1"][b], "o", color=SERIES[0],
                  markersize=9, markeredgecolor=SURFACE, markeredgewidth=2)
        ax_f.annotate(f"best {h['val_macro_f1'][b]:.3f} (epoch {h['epoch'][b]})",
                      (h["epoch"][b], h["val_macro_f1"][b]), textcoords="offset points",
                      xytext=(0, 9), ha="center", color=INK2, fontsize=9)
        ax_f.set(title="Dev macro-F1", xlabel="epoch")
        ax_f.margins(y=0.2)
        for ax in (ax_l, ax_f):
            if new_layers_first(name, model, attempt):
                ax.axvspan(0.5, 1.5, color=GRID, alpha=0.5, lw=0)
                ax.text(1, 0.03, "new layers\nonly", transform=ax.get_xaxis_transform(),
                        ha="center", va="bottom", color=MUTED, fontsize=8)
            ax.set_xticks(h["epoch"] if len(h) <= 16 else h["epoch"][::5])
        fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="semibold")
        fig.tight_layout()
        save(fig, f"training_curves/{name}.png")
    return runs


def finetuning_attempts(runs):
    models = [m for m in MODEL_RUNS.values() if any(r[0] == m for r in runs.values())]
    fig, axes = plt.subplots(1, len(models), figsize=(4.2 * len(models), 3.6),
                             sharey=True, squeeze=False)
    for ax, model in zip(axes[0], models):
        attempts = sorted(
            ((r[1], r[2]) for r in runs.values() if r[0] == model and r[1] is not None),
            key=lambda a: a[0])
        for i, (n, h) in enumerate(attempts):
            ax.plot(h["epoch"], h["val_macro_f1"], color=SERIES[i], marker="o",
                    markersize=4, label=f"attempt {n}")
            b = h["val_macro_f1"].idxmax()
            ax.plot(h["epoch"][b], h["val_macro_f1"][b], "o", color=SERIES[i],
                    markersize=9, markeredgecolor=SURFACE, markeredgewidth=2)
        ax.set(title=model, xlabel="epoch")
        ax.legend(loc="best", fontsize=8.5)
    axes[0][0].set_ylabel("dev macro-F1")
    fig.suptitle("Fine-tuning attempts (large dot = best epoch, the one kept)", x=0.01,
                 ha="left", fontsize=12, fontweight="semibold")
    fig.tight_layout()
    save(fig, "finetuning_attempts.png")


def cnn_tuning():
    t = pd.read_csv(C.OUT_DIR / "dl_tuning.csv")
    g = t.groupby("width")["best_val_macro_f1"].agg(["mean", "std"])
    fig, ax = plt.subplots(figsize=(5, 3.4))
    x = np.arange(len(g))
    ax.errorbar(x, g["mean"], yerr=g["std"], fmt="o", color=SERIES[0], markersize=8,
                capsize=4, lw=2)
    for i, w in enumerate(g.index):
        ax.scatter(
            np.full(3, i) + np.array([-0.12, 0, 0.12]),
            t[t["width"] == w]["best_val_macro_f1"], color=MUTED, s=14, zorder=3)
    ax.set_xticks(x, [
        f"width {w}\n({int(t[t['width'] == w]['params'].iloc[0]):,} params)"
        for w in g.index
    ])
    ax.set(title="CNN width chosen on dev (mean Â± sd of 3 seeds; grey = each seed)",
           ylabel="best dev macro-F1")
    ax.margins(x=0.25)
    save(fig, "cnn_tuning.png")


def frozen_tuning():
    files = [("wav2vec2-base", "pretrained_tuning.csv"),
             ("WavLM-large", "pretrained_wavlm-large_tuning.csv"),
             ("Whisper large-v3", "pretrained_whisper-large-v3_tuning.csv")]
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    for i, (name, f) in enumerate(f for f in files if (C.OUT_DIR / f[1]).exists()):
        t = pd.read_csv(C.OUT_DIR / f)
        ax.plot(t["C"], t["dev_macro_f1"], color=SERIES[i], marker="o", markersize=5,
                label=name)
    ax.set_xscale("log")
    ax.set(title="Frozen models: logistic-regression C chosen on dev",
           xlabel="C (smaller = stronger regularisation)", ylabel="dev macro-F1")
    ax.legend(loc="best", fontsize=8.5)
    save(fig, "frozen_tuning.png")


# test results
def full_test_scores():
    """{approach: (macro-F1, per-class F1 dict)} on all 1,983 test clips."""
    truth = pd.read_csv(SUB / "ground_truth.csv").set_index("Example ID")["Label"]
    algo = pd.read_csv(SUB / "symbolic_eval.csv").set_index(
        "Example ID")["Algorithmic Prediction"].loc[truth.index]
    per_class = lambda p: dict(
        zip(C.LABELS, f1_score(truth, p, labels=C.LABELS, average=None, zero_division=0)
            ))
    out = {
        "Always neutral (reference)": (macro_f1(truth, ["neutral"] * len(truth)),
                                       per_class(["neutral"] * len(truth))),
        "Algorithmic (acoustic rules)": (macro_f1(truth, algo), per_class(algo))
    }
    for name, js, *_ in DL:
        j = json.loads((C.OUT_DIR / js).read_text())
        out[name] = (j["macro_f1"], j["per_class_f1"])
    return out


def results_full_test(scores):
    names = list(scores)[::-1]
    vals = [scores[n][0] for n in names]
    fig, ax = plt.subplots(figsize=(7, 0.42 * len(names) + 1))
    colors = [MUTED if n.startswith("Always") else SERIES[0] for n in names]
    ax.barh(names, vals, height=0.55, color=colors)
    for i, v in enumerate(vals):
        ax.text(v + 0.006, i, f"{v:.3f}", va="center", color=INK2, fontsize=9)
    ax.set(
        title=
        f"Macro-F1 on all {len(pd.read_csv(SUB / 'ground_truth.csv')):,} test clips",
        xlabel="macro-F1", xlim=(0, max(vals) * 1.15))
    ax.grid(axis="y", visible=False)
    save(fig, "results_full_test.png")


def results_eval_set():
    rows = []
    for line in (C.OUT_DIR / "results_table.md").read_text().splitlines()[2:]:
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) == 5 and "lexicon" not in cells[0]:
            lo, hi = map(float, re.findall(r"[\d.]+", cells[3]))
            rows.append((cells[0].replace("Deep learning: ",
                                          "").replace("Symbolic: ", "Algorithmic: "),
                         int(cells[1]), float(cells[2]), lo, hi))
    rows = rows[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(rows) + 1))
    for i, (name, n, f1, lo, hi) in enumerate(rows):
        color = MUTED if name.startswith("Majority") else SERIES[1] if name.startswith(
            "Human") else SERIES[0]
        ax.plot([lo, hi], [i, i], color=color, lw=2)
        ax.plot(f1, i, "o", color=color, markersize=8, markeredgecolor=SURFACE,
                markeredgewidth=2)
        ax.text(hi + 0.01, i, f"{f1:.3f}" + (f"  (n = {n})" if n != 200 else ""),
                va="center", color=INK2, fontsize=9)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set(
        title="Macro-F1 on the 200 balanced eval clips, with 95% bootstrap intervals",
        xlabel="macro-F1", xlim=(0, max(r[4] for r in rows) + 0.15))
    ax.grid(axis="y", visible=False)
    save(fig, "results_eval_set.png")


def per_class_heatmap(scores):
    names = [n for n in scores if not n.startswith("Always")]
    m = np.array([[scores[n][1][lab] for lab in C.LABELS] for n in names])
    fig, ax = plt.subplots(figsize=(6.5, 0.45 * len(names) + 1.2))
    im = ax.imshow(m, cmap=BLUES, vmin=0, vmax=0.8, aspect="auto")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", fontsize=9,
                    color=ink_on(BLUES(m[i, j] / 0.8)))
    ax.set_xticks(range(4), C.LABELS)
    ax.set_yticks(range(len(names)), names)
    ax.grid(False)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("F1 for each emotion, all test clips")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02).outline.set_visible(False)
    save(fig, "per_class_f1_full_test.png")


def plot_confusion(y, p, title, name):
    cm = confusion_matrix(y, p, labels=C.LABELS)
    share = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(4.3, 3.9))
    ax.imshow(share, cmap=BLUES, vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{cm[i, j]}\n{share[i, j]:.0%}", ha="center", va="center",
                    fontsize=8.5, color=ink_on(BLUES(share[i, j])))
    ax.set_xticks(range(4), C.LABELS)
    ax.set_yticks(range(4), C.LABELS)
    ax.set(xlabel="predicted", ylabel="true")
    ax.grid(False)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(f"{title}\nmacro-F1 {macro_f1(y, p):.3f}, n = {len(y):,} (row %)",
                 fontsize=10)
    save(fig, f"confusion_matrices/{name}.png")


def confusion_matrices():
    evals = pd.read_csv(C.OUT_DIR / "eval_set.csv")[["item", "label"]]
    human = pd.read_csv(C.HUMAN_DIR / "labels_annotator_A.csv").dropna(
        subset=["label"])[["item", "label"]]
    h = evals.merge(human, on="item", suffixes=("", "_human"))
    plot_confusion(h["label"], h["label_human"],
                   "Human baseline (eval clips I labelled)", "human_eval_subset")
    truth = pd.read_csv(SUB / "ground_truth.csv").set_index("Example ID")["Label"]
    algo = pd.read_csv(SUB / "symbolic_eval.csv").set_index(
        "Example ID")["Algorithmic Prediction"].loc[truth.index]
    plot_confusion(truth, algo, "Algorithmic (acoustic rules), all test clips",
                   "algorithmic_full_test")
    sym = evals.merge(
        pd.read_csv(C.OUT_DIR / "symbolic_predictions.csv")[["item", "acoustic_pred"]],
        on="item")
    plot_confusion(sym["label"], sym["acoustic_pred"],
                   "Algorithmic (acoustic rules), 200 eval clips",
                   "algorithmic_eval_set")
    for name, _, csv, col, *_ in DL:
        d = evals.merge(pd.read_csv(C.OUT_DIR / csv)[["item", col]], on="item")
        slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
        plot_confusion(d["label"], d[col], f"{name}, 200 eval clips",
                       f"{slug}_eval_set")


def size_vs_score(scores):
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, kind in enumerate(["from scratch", "frozen", "fine-tuned", "combined", "LLM"]):
        pts = [(m[4], scores[m[0]][0], m[0]) for m in DL if m[5] == kind]
        if not pts:
            continue
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "o", color=SERIES[i],
                markersize=9, markeredgecolor=SURFACE, markeredgewidth=2, label=kind)
        for x, y, name in pts:
            ax.annotate(
                name.replace(" frozen", "").replace(" fine-tuned",
                                                    "").replace(" combined",
                                                                ""), (x, y),
                textcoords="offset points", xytext=(8, -3), fontsize=8.5, color=INK2)
    ax.set_xscale("log")
    ax.set(title="Model size against macro-F1 on all test clips",
           xlabel="parameters (log scale)", ylabel="test macro-F1", xlim=(1e4, 3e10))
    ax.legend(loc="upper left")
    save(fig, "size_vs_score.png")


def training_time():
    rows = []
    t = pd.read_csv(C.OUT_DIR / "dl_tuning.csv")
    choice = json.loads((C.OUT_DIR / "dl_choice.json").read_text())
    rows.append(("CNN (chosen run)",
                 t[(t["width"] == choice["width"])
                   & (t["seed"] == choice["seed"])]["train_seconds"].iloc[0]))
    for name, js, *_ in DL:
        j = json.loads((C.OUT_DIR / js).read_text())
        if "train_seconds" in j:
            rows.append((name, j["train_seconds"]))
    rows = rows[::-1]
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(rows) + 1))
    mins = [r[1] / 60 for r in rows]
    ax.barh([r[0] for r in rows], mins, height=0.55, color=SERIES[0])
    for i, v in enumerate(mins):
        ax.text(v + max(mins) * 0.01, i, f"{v:.1f} min", va="center", color=INK2,
                fontsize=9)
    ax.set(title="Training time of the kept run (RTX 5070 Ti)", xlabel="minutes",
           xlim=(0, max(mins) * 1.18))
    ax.grid(axis="y", visible=False)
    save(fig, "training_time.png")


def label_distribution():
    counts = {
        "Train": [988, 1521, 4162, 630],
        "Dev": [141, 151, 407, 95],
        "Test": [312, 352, 1125, 194],
        "Eval set (balanced)": [50, 50, 50, 50]
    }
    names = list(counts)[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 2.8))
    for row, name in enumerate(names):
        c = np.array(counts[name])
        left = 0
        for j, lab in enumerate(C.LABELS):
            share = c[j] / c.sum()
            ax.barh(row, share - 0.004, left=left, height=0.55, color=SERIES[j],
                    label=lab if row == 0 else None)
            if share > 0.08:
                ax.text(left + share / 2, row, f"{share:.0%}", ha="center", va="center",
                        fontsize=8.5, color=ink_on(SERIES[j]))
            left += share
        ax.text(1.01, row, f"{c.sum():,} clips", va="center", color=INK2, fontsize=9)
    ax.set_yticks(range(len(names)), names)
    ax.set(title="Emotions in each split (1-10 s clips)", xlim=(0, 1))
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.grid(False)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=9)
    save(fig, "label_distribution.png")


def main():
    runs = training_curves()
    finetuning_attempts(runs)
    cnn_tuning()
    frozen_tuning()
    scores = full_test_scores()
    results_full_test(scores)
    results_eval_set()
    per_class_heatmap(scores)
    confusion_matrices()
    size_vs_score(scores)
    training_time()
    label_distribution()


if __name__ == "__main__":
    main()
