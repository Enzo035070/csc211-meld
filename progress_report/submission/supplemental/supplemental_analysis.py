"""Evidence for the supplemental report's limitations and responsible-use sections.

Usage:  python supplemental_analysis.py        (about 2 minutes, no GPU)

The results table itself comes from eval.py. This script reads the same five prediction files
(in ../bonus/), plus MELD's manifest (speaker, clip length), Whisper's test transcripts and the
saved run files. It only analyses finished results: nothing is trained, tuned or chosen here.

Prints:
  1. differences between approaches, with a paired 95% bootstrap interval
  2. macro-F1 by speaker group and by clip length
  3. what each approach confuses, and where the ML and LLM approaches disagree
  4. clips that share the same words but have different labels (a limit for a words-only method),
     and clips whose audio seems to hold more speech than the labelled line
  5. error analysis of the LLM prompts on the training subset
  6. cost: training time and time per prediction
Writes confusion_full_test.png next to this file.
"""
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

HERE = Path(__file__).resolve().parent
FILES = HERE.parent / "bonus"           # the five CSV files that are submitted
PROJECT = HERE.parents[1]               # progress_report/
OUT = PROJECT / "outputs"
MANIFEST = PROJECT.parent / "data" / "manifest.csv"
LABELS = ["anger", "joy", "neutral", "sadness"]
SEED, RESAMPLES = 211, 2000
WOMEN, MEN = ["Rachel", "Monica", "Phoebe"], ["Ross", "Chandler", "Joey"]
APPROACHES = ["Algorithm", "ML", "LLM"]


def macro_f1(truth, pred):
    return f1_score(truth, pred, labels=LABELS, average="macro", zero_division=0)


def load():
    """One row per test clip: truth, every prediction, speaker, length and both transcripts."""
    df = pd.read_csv(FILES / "ground_truth.csv")
    for name, file, column in [("Algorithm", "symbolic_eval.csv", "Algorithmic Prediction"),
                               ("ML", "ml_eval.csv", "ML Prediction"),
                               ("LLM", "llm_eval.csv", "LLM Prediction"),
                               ("Human", "human_eval.csv", "Human Prediction")]:
        preds = pd.read_csv(FILES / file)[["Example ID", column]].rename(columns={column: name})
        df = df.merge(preds, on="Example ID", how="left", validate="one_to_one")
    meld = pd.read_csv(MANIFEST)
    meld = meld[meld["split"] == "test"][["clip_id", "speaker", "duration_s", "text"]]
    heard = pd.read_csv(OUT / "transcripts_test.csv").rename(columns={"text": "heard"})
    df = df.merge(meld, left_on="Example ID", right_on="clip_id", validate="one_to_one")
    return df.merge(heard, on="clip_id", validate="one_to_one")


def paired_difference(truth, first, second):
    """Macro-F1 of first minus second on the same clips, resampling the clips."""
    rng = np.random.default_rng(SEED)
    truth, first, second = (np.asarray(x) for x in (truth, first, second))
    diffs = []
    for _ in range(RESAMPLES):
        i = rng.integers(0, len(truth), len(truth))
        diffs.append(macro_f1(truth[i], first[i]) - macro_f1(truth[i], second[i]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return f"{macro_f1(truth, first) - macro_f1(truth, second):+.3f} [{lo:+.3f}, {hi:+.3f}]"


def group_difference(a, b, column):
    """Macro-F1 of group a minus group b (different clips, so each is resampled on its own)."""
    rng = np.random.default_rng(SEED)
    diffs = []
    for _ in range(RESAMPLES):
        i, j = rng.integers(0, len(a), len(a)), rng.integers(0, len(b), len(b))
        diffs.append(macro_f1(a["Label"].to_numpy()[i], a[column].to_numpy()[i])
                     - macro_f1(b["Label"].to_numpy()[j], b[column].to_numpy()[j]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    point = macro_f1(a["Label"], a[column]) - macro_f1(b["Label"], b[column])
    return f"{point:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def differences(df, human):
    print("\n1. DIFFERENCES (first minus second, paired 95% interval)")
    print(f"full test set (n = {len(df)})")
    for a, b in [("ML", "LLM"), ("ML", "Algorithm"), ("LLM", "Algorithm")]:
        print(f"  {a} - {b}: {paired_difference(df['Label'], df[a], df[b])}")
    print(f"human subset (n = {len(human)})")
    for a, b in [("Human", "ML"), ("Human", "LLM"), ("Human", "Algorithm"), ("ML", "LLM")]:
        print(f"  {a} - {b}: {paired_difference(human['Label'], human[a], human[b])}")


def groups(df, human):
    print("\n2. SPEAKER GROUPS AND CLIP LENGTH (macro-F1)")
    parts = {"women (main six)": df[df["speaker"].isin(WOMEN)],
             "men (main six)": df[df["speaker"].isin(MEN)],
             "other speakers": df[~df["speaker"].isin(WOMEN + MEN)]}
    for name, part in parts.items():
        mix = ", ".join(f"{lab} {100 * (part['Label'] == lab).mean():.0f}%" for lab in LABELS)
        scores = ", ".join(f"{a} {macro_f1(part['Label'], part[a]):.3f}" for a in APPROACHES)
        print(f"  {name} (n = {len(part)}): {scores}   [labels: {mix}]")
    for a in APPROACHES:
        print(f"  {a}: women - men {group_difference(parts['women (main six)'], parts['men (main six)'], a)}")
    main = df[df["speaker"].isin(WOMEN + MEN)]
    for a in APPROACHES:
        print(f"  {a}: main six - others {group_difference(main, parts['other speakers'], a)}")
    meld = pd.read_csv(MANIFEST)
    unseen = df[~df["speaker"].isin(set(meld[meld["split"] == "train"]["speaker"]))]
    scores = ", ".join(f"{a} {macro_f1(unseen['Label'], unseen[a]):.3f}" for a in APPROACHES)
    print(f"  speakers with no train clips (n = {len(unseen)} clips, {unseen['speaker'].nunique()} speakers): {scores}")
    for name, who in [("women", WOMEN), ("men", MEN)]:
        part = human[human["speaker"].isin(who)]
        print(f"  human subset, {name} (n = {len(part)}): Human {macro_f1(part['Label'], part['Human']):.3f}")
    for name, part in [("up to 2 s", df[df["duration_s"] <= 2]),
                       ("2 to 4 s", df[(df["duration_s"] > 2) & (df["duration_s"] <= 4)]),
                       ("over 4 s", df[df["duration_s"] > 4])]:
        scores = ", ".join(f"{a} {macro_f1(part['Label'], part[a]):.3f}" for a in APPROACHES)
        print(f"  clips {name} (n = {len(part)}): {scores}")


def confusions(df, human):
    print("\n3. CONFUSIONS AND DISAGREEMENTS")
    fig, axes = plt.subplots(1, 3, figsize=(8.4, 3.0))
    for ax, a in zip(axes, APPROACHES):
        cm = confusion_matrix(df["Label"], df[a], labels=LABELS)
        share = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{cm[i, j]}\n{share[i, j]:.0%}", ha="center", va="center",
                        fontsize=8, color="white" if share[i, j] > 0.55 else "black")
        ax.set_xticks(range(4), LABELS, fontsize=8)
        ax.set_yticks(range(4), LABELS, fontsize=8)
        ax.set_title({"Algorithm": "Algorithm (rules)", "ML": "ML (WavLM + Whisper)",
                      "LLM": "LLM (Llama 3.1)"}[a], fontsize=10)
        ax.set_xlabel("predicted", fontsize=9)
        print(f"  {a} rows true, columns predicted {LABELS}: {cm.tolist()}")
    axes[0].set_ylabel("true (MELD label)", fontsize=9)
    fig.tight_layout()
    fig.savefig(HERE / "confusion_full_test.png", dpi=200)

    for name, part, who in [("full test", df, APPROACHES), ("human subset", human, ["Human"] + APPROACHES)]:
        angry = part["Label"] == "anger"
        for a in who:
            said = part[a] == "anger"
            hit = int((said & angry).sum())
            print(f"  anger, {name}, {a}: found {hit} of {int(angry.sum())} ({hit / angry.sum():.0%}); "
                  f"right in {hit} of {int(said.sum())} times it said anger ({hit / said.sum():.0%})")

    ml, llm = df["ML"] == df["Label"], df["LLM"] == df["Label"]
    print(f"  both right {int((ml & llm).sum())}, only ML right {int((ml & ~llm).sum())}, "
          f"only LLM right {int((~ml & llm).sum())}, both wrong {int((~ml & ~llm).sum())}")
    for lab in LABELS:
        t = df["Label"] == lab
        print(f"    true {lab}: only ML right {int((t & ml & ~llm).sum())}, only LLM right {int((t & ~ml & llm).sum())}")
    wrong = (human[["Human"] + APPROACHES].ne(human["Label"], axis=0)).all(axis=1)
    print(f"  human subset clips that all four approaches get wrong: {int(wrong.sum())} of {len(human)}")

    cols = ["Example ID", "speaker", "duration_s", "Label", "Algorithm", "ML", "LLM", "Human", "heard", "text"]
    short = df["heard"].str.split().str.len() <= 4
    print("\n  sample clip:", df[df["Example ID"] == "dia55_utt2"][cols].to_dict("records"))
    print("\n  short lines: ML right, LLM wrong (human subset first)")
    print(df[ml & ~llm & short].sort_values("Human", na_position="last")[cols].head(14).to_string(index=False))
    print("\n  longer lines: LLM right, ML wrong (human subset first)")
    print(df[~ml & llm & ~short].sort_values("Human", na_position="last")[cols].head(8).to_string(index=False))
    print("\n  human subset: all four wrong")
    print(human[wrong][cols].head(12).to_string(index=False))


def same_words(df):
    print("\n4. SAME WORDS, DIFFERENT LABELS (Whisper's text, test set)")
    key = df["heard"].str.lower().map(lambda s: re.sub(r"[^a-z0-9 ]", "", s).strip())
    grouped = df.groupby(key)
    mixed = grouped.filter(lambda g: len(g) > 1 and g["Label"].nunique() > 1)
    mixed_key = key.loc[mixed.index]
    best_right = mixed.groupby(mixed_key)["Label"].agg(lambda s: s.value_counts().iloc[0]).sum()
    print(f"  {len(mixed)} clips in {mixed_key.nunique()} groups share their words but not their label; "
          f"a words-only method can get at most {best_right} of them right")
    print(f"  LLM right on those clips: {int((mixed['LLM'] == mixed['Label']).sum())}, "
          f"ML right: {int((mixed['ML'] == mixed['Label']).sum())}")
    top = mixed_key.value_counts().head(6)
    for words, n in top.items():
        part = mixed[mixed_key == words]
        print(f"    '{words}' x{n}: true {part['Label'].value_counts().to_dict()}, "
              f"LLM said {part['LLM'].value_counts().to_dict()}, ML said {part['ML'].value_counts().to_dict()}")


def extra_words(df):
    """Clips whose audio seems to hold more speech than the labelled line."""
    count = lambda text: len(re.sub(r"[^a-z0-9 ]", "", str(text).lower()).split())
    extra = df["heard"].map(count) - df["text"].map(count) >= 5
    part, rest = df[extra], df[~extra]
    print(f"  Whisper wrote 5 or more words beyond MELD's line in {len(part)} of {len(df)} clips "
          f"({len(part) / len(df):.1%}); median length {part['duration_s'].median():.1f} s, "
          f"MELD line {part['text'].map(count).median():.0f} words")
    for a in APPROACHES:
        print(f"    {a}: macro-F1 {macro_f1(part['Label'], part[a]):.3f} on those, "
              f"{macro_f1(rest['Label'], rest[a]):.3f} on the rest, difference {group_difference(part, rest, a)}")


def prompt_errors():
    print("\n5. LLM PROMPTS ON THE 200-CLIP TRAINING SUBSET")
    meld = pd.read_csv(MANIFEST)
    truth = meld[meld["split"] == "train"].set_index("clip_id")["emotion"]
    for version in ["v0", "v1", "v2", "v3", "v4", "v5"]:
        lines = (OUT / "llm_runs" / f"{version}_train.jsonl").read_text(encoding="utf-8").splitlines()[1:]
        rows = [json.loads(line) for line in lines]
        pred = pd.Series({r["clip_id"]: r["prediction"] or "INVALID" for r in rows})
        t = truth.loc[pred.index]
        print(f"  {version}: macro-F1 {macro_f1(t, pred):.3f}, joy called neutral "
              f"{int(((t == 'joy') & (pred == 'neutral')).sum())} of {int((t == 'joy').sum())}, neutral called anger "
              f"{int(((t == 'neutral') & (pred == 'anger')).sum())} of {int((t == 'neutral').sum())}, "
              f"predicted neutral {int((pred == 'neutral').sum())}")


def cost():
    print("\n6. COST (RTX 5070 Ti)")
    kept = ["finetuned_wavlm-large", "finetuned_wavlm-large_seed212", "finetuned_whisper-large-v3",
            "finetuned_whisper-large-v3_seed212", "finetuned_whisper-large-v3_seed213"]
    runs = [json.loads((OUT / f"{k}_full_test.json").read_text()) for k in kept]
    train = sum(r["train_seconds"] for r in runs)
    infer = sum(r["timing_seconds_on_eval"]["loading_and_model"] for r in runs)
    print(f"  ML, training the five kept runs: {train:.0f} s ({train / 3600:.1f} h)")
    every = sum(pd.read_csv(p)["seconds"].sum() for p in (PROJECT / "dl_runs").glob("*/history.csv"))
    print(f"  ML, all training runs including earlier attempts and the CNN: {every / 3600:.1f} h")
    print(f"  ML, prediction with all five runs, one after another: {1000 * infer / 200:.0f} ms per clip "
          f"(audio loading and model, models already in memory)")
    llm = json.loads((OUT / "llm_full_test.json").read_text())["timing_seconds_on_test"]
    print(f"  LLM: transcribing {llm['transcribing'] / llm['n_clips']:.2f} s + answering "
          f"{llm['llm'] / llm['n_clips']:.2f} s per clip; no training")
    log = pd.read_csv(OUT / "llm_prompt_log.csv")
    print(f"  LLM, all logged prompt runs on train and dev: {(log['n_clips'] * log['seconds_per_clip']).sum() / 60:.0f} min")
    rules = json.loads((OUT / "symbolic_params.json").read_text())["timing_seconds_on_eval"]
    print(f"  Algorithm: {1000 * rules['acoustic'] / rules['n_clips']:.0f} ms per clip on a CPU")


def main():
    df = load()
    human = df[df["Human"].notna()]
    differences(df, human)
    groups(df, human)
    confusions(df, human)
    same_words(df)
    extra_words(df)
    prompt_errors()
    cost()


if __name__ == "__main__":
    main()
