"""Step 2: the symbolic / algorithmic approach.

Two hand-written rule systems, both tuned on the dev split only and then run once on the eval set:

  acoustic_rules : how it sounds   (loudness, pitch movement, speaking rate, brightness)
  lexicon_rules  : what is said    (VADER word-sentiment lexicon on the transcript)

Each prediction comes with the rule that fired, which is useful for the explainability
discussion later. Run:  python symbolic.py
"""
import itertools
import json
import re
import time

import librosa
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

import config as C

SR = 16000

# What each rule outcome means for each label set
LEAF = {
    "emotion4":  {"high_harsh": "anger", "high_bright": "joy", "low": "sadness", "mid": "neutral"},
    "sentiment": {"high_harsh": "negative", "high_bright": "positive", "low": "negative", "mid": "neutral"},
}[C.LABEL_SET]

ANGER_WORDS = {"hate", "shut", "stupid", "damn", "hell", "idiot", "angry", "mad", "stop",
               "dare", "ridiculous", "unbelievable", "kill", "jerk", "sick"}


# ---------------------------------------------------------------- features
def acoustic_features(path):
    y, _ = librosa.load(path, sr=SR, mono=True)
    duration = len(y) / SR
    rms = librosa.feature.rms(y=y)[0]
    voiced = rms > np.percentile(rms, 40)            # ignore near-silent frames

    f0 = librosa.yin(y, fmin=65, fmax=450, sr=SR)
    f0 = f0[: len(voiced)][voiced[: len(f0)]]
    semitones = 12 * np.log2(f0 / 100.0) if len(f0) else np.array([0.0])

    onsets = librosa.onset.onset_detect(y=y, sr=SR, units="time")
    centroid = librosa.feature.spectral_centroid(y=y, sr=SR)[0]

    return {
        "energy_db": float(20 * np.log10(np.mean(rms[voiced]) + 1e-8)),
        "pitch_var_st": float(np.std(semitones)),     # semitone spread: comparable across voices
        "rate": float(len(onsets) / max(duration, 0.1)),
        "brightness": float(np.mean(centroid[voiced[: len(centroid)]])),
    }


def add_features(df):
    feats = [acoustic_features(p) for p in df["path"]]
    return pd.concat([df.reset_index(drop=True), pd.DataFrame(feats)], axis=1)


# ---------------------------------------------------------------- acoustic rules
def zscore(df, stats):
    return {k: (df[k] - stats[k]["mean"]) / stats[k]["std"] for k in stats}


def acoustic_rules(df, stats, hi, lo, bright):
    z = zscore(df, stats)
    arousal = (z["energy_db"] + z["pitch_var_st"] + z["rate"]) / 3
    preds, why = [], []
    for a, b in zip(arousal, z["brightness"]):
        if a > hi:
            leaf = "high_bright" if b < bright else "high_harsh"
            reason = f"arousal {a:+.2f} > {hi}; brightness z {b:+.2f} {'<' if b < bright else '>='} {bright}"
        elif a < lo:
            leaf, reason = "low", f"arousal {a:+.2f} < {lo}"
        else:
            leaf, reason = "mid", f"arousal {a:+.2f} in [{lo}, {hi}]"
        preds.append(LEAF[leaf])
        why.append(reason)
    return preds, why


def tune_acoustic(tune):
    stats = {k: {"mean": float(tune[k].mean()), "std": float(tune[k].std() + 1e-8)}
             for k in ["energy_db", "pitch_var_st", "rate", "brightness"]}
    grid = itertools.product(np.arange(0.0, 1.6, 0.1), np.arange(-1.5, 0.05, 0.1), np.arange(-1.0, 1.05, 0.25))
    best = None
    for hi, lo, bright in grid:
        p, _ = acoustic_rules(tune, stats, round(hi, 2), round(lo, 2), round(bright, 2))
        score = f1_score(tune["label"], p, labels=C.LABELS, average="macro", zero_division=0)
        if best is None or score > best[0]:
            best = (score, round(hi, 2), round(lo, 2), round(bright, 2))
    return stats, best


# ---------------------------------------------------------------- lexicon rules
_vader = SentimentIntensityAnalyzer()


def lexicon_rules(df, t):
    preds, why = [], []
    for text in df["Utterance"].astype(str):
        text = text.replace("\x92", "'")
        c = _vader.polarity_scores(text)["compound"]
        words = set(re.findall(r"[a-z']+", text.lower()))
        if c >= t:
            sent, reason = "positive", f"compound {c:+.2f} >= {t}"
        elif c <= -t:
            sent, reason = "negative", f"compound {c:+.2f} <= -{t}"
        else:
            sent, reason = "neutral", f"|compound| {abs(c):.2f} < {t}"
        if C.LABEL_SET == "sentiment":
            label = sent
        else:
            angry = bool(words & ANGER_WORDS) or "!" in text
            label = {"positive": "joy", "neutral": "neutral",
                     "negative": "anger" if angry else "sadness"}[sent]
            if sent == "negative":
                reason += "; anger cue" if angry else "; no anger cue"
        preds.append(label)
        why.append(reason)
    return preds, why


def tune_lexicon(tune):
    best = None
    for t in np.arange(0.05, 0.8, 0.05):
        p, _ = lexicon_rules(tune, round(t, 2))
        score = f1_score(tune["label"], p, labels=C.LABELS, average="macro", zero_division=0)
        if best is None or score > best[0]:
            best = (score, round(t, 2))
    return best


# ---------------------------------------------------------------- main
def main():
    tune = pd.read_csv(C.OUT_DIR / "tuning_set.csv")
    evals = pd.read_csv(C.OUT_DIR / "eval_set.csv")

    print(f"Extracting features for {len(tune)} tuning clips ...")
    tune = add_features(tune)
    stats, (dev_f1, hi, lo, bright) = tune_acoustic(tune)
    lex_dev_f1, t = tune_lexicon(tune)
    print(f"Acoustic rules tuned on dev: hi={hi} lo={lo} bright={bright} (dev macro-F1 {dev_f1:.3f})")
    print(f"Lexicon rules tuned on dev:  t={t} (dev macro-F1 {lex_dev_f1:.3f})")

    start = time.perf_counter()
    evals = add_features(evals)
    evals["acoustic_pred"], evals["acoustic_why"] = acoustic_rules(evals, stats, hi, lo, bright)
    acoustic_secs = time.perf_counter() - start

    start = time.perf_counter()
    evals["lexicon_pred"], evals["lexicon_why"] = lexicon_rules(evals, t)
    lexicon_secs = time.perf_counter() - start

    cols = ["item", "clip_id", "label", "Speaker", "Utterance",
            "energy_db", "pitch_var_st", "rate", "brightness",
            "acoustic_pred", "acoustic_why", "lexicon_pred", "lexicon_why"]
    evals[cols].to_csv(C.OUT_DIR / "symbolic_predictions.csv", index=False)

    params = {"label_set": C.LABEL_SET, "acoustic": {"hi": hi, "lo": lo, "bright": bright,
              "feature_stats": stats, "dev_macro_f1": dev_f1},
              "lexicon": {"threshold": t, "dev_macro_f1": lex_dev_f1},
              "timing_seconds_on_eval": {"acoustic": acoustic_secs, "lexicon": lexicon_secs,
                                         "n_clips": len(evals)}}
    (C.OUT_DIR / "symbolic_params.json").write_text(json.dumps(params, indent=2))
    print(f"Predictions written to {C.OUT_DIR / 'symbolic_predictions.csv'}")


if __name__ == "__main__":
    main()
