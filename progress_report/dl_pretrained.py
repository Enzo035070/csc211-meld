"""Step 8: a pretrained speech model, used as-is (frozen), plus a simple classifier.

Run after dl_features.py:  python dl_pretrained.py

  1. wav2vec2-base (pretrained by Facebook AI on 960 hours of unlabelled English speech, never trained
     on emotions) turns each clip's first 8 s into one 768-number summary: the average of its last layer.
  2. A logistic regression learns emotions from those summaries on train. Its strength C is chosen on dev.
  3. Only then are the test clips read, once: the 200 eval clips -> outputs/pretrained_predictions.csv,
     and all filtered test clips -> outputs/pretrained_full_test.json.
"""
import json
import time

import numpy as np
import pandas as pd
import librosa
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model

import config as C
from dl_features import CLIP_SAMPLES, FEATURE_DIR, SR, load_split

MODEL_NAME = "facebook/wav2vec2-base"
C_VALUES = [0.01, 0.1, 1.0]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_wave(path):
    """First 8 s of a clip at 16 kHz. Not padded: wav2vec2 accepts any length."""
    y, _ = librosa.load(path, sr=SR, mono=True)
    return y[:CLIP_SAMPLES]


def embed(paths, extractor, model):
    """One 768-number vector per clip: the last layer of wav2vec2, averaged over time."""
    out = np.empty((len(paths), model.config.hidden_size), dtype=np.float32)
    with torch.no_grad():
        for i, path in enumerate(paths):
            inputs = extractor(load_wave(path), sampling_rate=SR, return_tensors="pt")
            hidden = model(inputs.input_values.to(DEVICE)).last_hidden_state    # (1, frames, 768)
            out[i] = hidden.mean(dim=1)[0].cpu().numpy()
            if (i + 1) % 1000 == 0:
                print(f"  {i + 1} / {len(paths)}")
    return out


def main():
    extractor = Wav2Vec2FeatureExtractor.from_pretrained(MODEL_NAME)
    model = Wav2Vec2Model.from_pretrained(MODEL_NAME).to(DEVICE).eval()
    train, dev = load_split("train"), load_split("dev")

    print(f"Embedding {len(train)} train and {len(dev)} dev clips with {MODEL_NAME} ...")
    E_train, E_dev = embed(train["path"], extractor, model), embed(dev["path"], extractor, model)
    np.save(FEATURE_DIR / "w2v_train.npy", E_train)
    np.save(FEATURE_DIR / "w2v_dev.npy", E_dev)

    scaler = StandardScaler().fit(E_train)    # train statistics only
    tuning = []
    for c in C_VALUES:
        clf = LogisticRegression(C=c, class_weight="balanced", max_iter=3000)
        clf.fit(scaler.transform(E_train), train["y"])
        p = clf.predict(scaler.transform(E_dev))
        tuning.append({"C": c, "dev_macro_f1": f1_score(dev["y"], p, labels=[0, 1, 2, 3], average="macro"),
                       "dev_accuracy": accuracy_score(dev["y"], p)})
        print(f"  C={c}: dev macro-F1 {tuning[-1]['dev_macro_f1']:.3f}")
    best_c = max(tuning, key=lambda r: r["dev_macro_f1"])["C"]
    clf = LogisticRegression(C=best_c, class_weight="balanced", max_iter=3000)
    clf.fit(scaler.transform(E_train), train["y"])
    pd.DataFrame(tuning).to_csv(C.OUT_DIR / "pretrained_tuning.csv", index=False)

    # Test audio is read from here on, once.
    evals, test = pd.read_csv(C.OUT_DIR / "eval_set.csv"), load_split("test")
    start = time.perf_counter()
    probs = clf.predict_proba(scaler.transform(embed(evals["path"], extractor, model)))
    eval_secs = time.perf_counter() - start
    out = pd.DataFrame({"item": evals["item"], "clip_id": evals["clip_id"],
                        "pretrained_pred": [C.LABELS[i] for i in probs.argmax(1)]})
    for j, lab in enumerate(C.LABELS):
        out[f"prob_{lab}"] = probs[:, j].round(4)
    out.to_csv(C.OUT_DIR / "pretrained_predictions.csv", index=False)

    print(f"Scoring all {len(test)} filtered test clips ...")
    pred = clf.predict(scaler.transform(embed(test["path"], extractor, model)))
    truth = test["y"].to_numpy()
    per_class = f1_score(truth, pred, labels=[0, 1, 2, 3], average=None, zero_division=0)
    full = {"n_clips": len(test), "chosen_C": best_c,
            "macro_f1": round(f1_score(truth, pred, labels=[0, 1, 2, 3], average="macro", zero_division=0), 4),
            "accuracy": round(accuracy_score(truth, pred), 4),
            "per_class_f1": {lab: round(float(f), 4) for lab, f in zip(C.LABELS, per_class)},
            "timing_seconds_on_eval": {"embedding_and_classifier": round(eval_secs, 3), "n_clips": len(evals)}}
    (C.OUT_DIR / "pretrained_full_test.json").write_text(json.dumps(full, indent=2))
    print(json.dumps(full, indent=2))


if __name__ == "__main__":
    main()
