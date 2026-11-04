"""Step 3: score every approach on the same eval clips and write the progress-report table.

Run after symbolic.py and after the human label sheets are filled in:  python evaluate.py
Human sheets that are still empty are skipped, so you can run this at any time.

Outputs (in outputs/):
  results_table.md         the preliminary results table, ready to paste
  per_class_f1.csv         F1 for each class and approach
  confusion_matrices.png   one confusion matrix per approach
  examples.csv             clips where approaches agree or disagree, for the failure analysis
  fairness_by_gender.csv   macro-F1 by speaker gender (main six characters), for later
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, cohen_kappa_score,
                             confusion_matrix, f1_score)

import config as C

GENDER = {"Rachel": "F", "Monica": "F", "Phoebe": "F", "Ross": "M", "Chandler": "M", "Joey": "M"}
rng = np.random.default_rng(C.SEED)


def macro_f1(y, p):
    return f1_score(y, p, labels=C.LABELS, average="macro", zero_division=0)


def bootstrap_ci(y, p, n=2000):
    y, p = np.asarray(y), np.asarray(p)
    scores = [macro_f1(y[i], p[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(n))]
    return np.percentile(scores, [2.5, 97.5])


def load_human(who):
    path = C.HUMAN_DIR / f"labels_annotator_{who}.csv"
    if not path.exists():
        return None
    sheet = pd.read_csv(path, dtype=str).fillna("")
    sheet["label"] = sheet["label"].str.strip().str.lower()
    if (sheet["label"] == "").all():
        return None
    bad = sheet[(sheet["label"] != "") & ~sheet["label"].isin(C.LABELS)]
    if len(bad):
        raise SystemExit(f"Annotator {who}: unknown labels {sorted(bad['label'].unique())} "
                         f"(allowed: {C.LABELS})")
    missing = (sheet["label"] == "").sum()
    if missing:
        print(f"Warning: annotator {who} has {missing} unlabelled clips; those are skipped.")
    return sheet.set_index("item")["label"].replace("", np.nan)


def main():
    df = pd.read_csv(C.OUT_DIR / "symbolic_predictions.csv")
    approaches = {}

    majority = "neutral"   # most common class in MELD overall (about half of all utterances)
    df["majority_pred"] = majority
    approaches[f"Majority class (always '{majority}')"] = "majority_pred"

    for who in ("A", "B"):
        h = load_human(who)
        if h is not None:
            df[f"human_{who}_pred"] = df["item"].map(h)
            approaches[f"Human annotator {who}"] = f"human_{who}_pred"

    approaches["Symbolic: acoustic rules"] = "acoustic_pred"
    approaches["Symbolic: lexicon rules"] = "lexicon_pred"

    for name, file, col in [("Deep learning: audio CNN", "dl_predictions.csv", "dl_pred"),
                            ("Deep learning: wav2vec2 frozen", "pretrained_predictions.csv", "pretrained_pred"),
                            ("Deep learning: wav2vec2 fine-tuned", "finetuned_predictions.csv", "finetuned_pred"),
                            ("Deep learning: WavLM-large frozen", "pretrained_wavlm-large_predictions.csv",
                             "pretrained_wavlm-large_pred"),
                            ("Deep learning: WavLM-large fine-tuned", "finetuned_wavlm-large_predictions.csv",
                             "finetuned_wavlm-large_pred"),
                            ("Deep learning: Whisper-large-v3 frozen", "pretrained_whisper-large-v3_predictions.csv",
                             "pretrained_whisper-large-v3_pred"),
                            ("Deep learning: Whisper-large-v3 fine-tuned", "finetuned_whisper-large-v3_predictions.csv",
                             "finetuned_whisper-large-v3_pred"),
                            ("Deep learning: WavLM + Whisper combined", "ensemble_predictions.csv", "ensemble_pred"),
                            ("LLM: Llama 3.1 8B on Whisper transcripts", "llm_predictions.csv", "llm_pred")]:
        if (C.OUT_DIR / file).exists():
            df = df.merge(pd.read_csv(C.OUT_DIR / file)[["item", col]], on="item", how="left")
            approaches[name] = col

    rows, per_class = [], {}
    for name, col in approaches.items():
        sub = df[df[col].notna()]
        y, p = sub["label"], sub[col]
        lo, hi = bootstrap_ci(y, p)
        rows.append({"Approach": name, "N": len(sub), "Macro-F1": macro_f1(y, p),
                     "95% CI": f"[{lo:.2f}, {hi:.2f}]", "Accuracy": accuracy_score(y, p)})
        per_class[name] = f1_score(y, p, labels=C.LABELS, average=None, zero_division=0)

    table = pd.DataFrame(rows)
    pd.DataFrame(per_class, index=C.LABELS).T.round(3).to_csv(C.OUT_DIR / "per_class_f1.csv")

    notes = [f"Label set: {C.LABEL_SET} ({', '.join(C.LABELS)}). "
             f"Eval set: {len(df)} MELD test clips, class-balanced, identical for every approach.",
             "CI = 95% bootstrap interval for macro-F1 (2,000 resamples)."]
    if "human_A_pred" in df and "human_B_pred" in df:
        both = df[["human_A_pred", "human_B_pred"]].dropna()
        k = cohen_kappa_score(both["human_A_pred"], both["human_B_pred"])
        agree = (both["human_A_pred"] == both["human_B_pred"]).mean()
        notes.append(f"Inter-annotator agreement: Cohen's kappa = {k:.2f}, raw agreement = {agree:.0%} "
                     f"(N = {len(both)}).")

    md = table.to_markdown(index=False, floatfmt=".3f") + "\n\n" + "\n".join(f"- {n}" for n in notes)
    (C.OUT_DIR / "results_table.md").write_text(md + "\n")
    print(md)

    # Confusion matrices (skip the trivial baseline)
    shown = {k: v for k, v in approaches.items() if v != "majority_pred"}
    fig, axes = plt.subplots(1, len(shown), figsize=(4.2 * len(shown), 4))
    for ax, (name, col) in zip(np.atleast_1d(axes), shown.items()):
        sub = df[df[col].notna()]
        cm = confusion_matrix(sub["label"], sub[col], labels=C.LABELS)
        ConfusionMatrixDisplay(cm, display_labels=C.LABELS).plot(ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(f"{name}\nmacro-F1 {macro_f1(sub['label'], sub[col]):.2f}", fontsize=10)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True (MELD label)")
    fig.tight_layout()
    fig.savefig(C.OUT_DIR / "confusion_matrices.png", dpi=200)

    # Examples for the failure analysis
    pred_cols = [c for c in shown.values()]
    df["n_correct"] = sum((df[c] == df["label"]).astype(int) for c in pred_cols)
    cols = ["item", "label", "Speaker", "Utterance"] + pred_cols + ["acoustic_why", "lexicon_why", "n_correct"]
    df.sort_values("n_correct")[cols].to_csv(C.OUT_DIR / "examples.csv", index=False)

    # Fairness preview: macro-F1 by speaker gender (main six characters only)
    df["gender"] = df["Speaker"].map(GENDER)
    fair = []
    for name, col in shown.items():
        for g, sub in df[df["gender"].notna() & df[col].notna()].groupby("gender"):
            fair.append({"Approach": name, "Gender": g, "N": len(sub),
                         "Macro-F1": round(macro_f1(sub["label"], sub[col]), 3)})
    pd.DataFrame(fair).to_csv(C.OUT_DIR / "fairness_by_gender.csv", index=False)
    print(f"\nAll outputs written to {C.OUT_DIR}")


if __name__ == "__main__":
    main()
