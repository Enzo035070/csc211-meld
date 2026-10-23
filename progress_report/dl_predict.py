"""Step 7: score the chosen CNN on test audio, once.

Run after dl_train.py:  python dl_predict.py

This is the only deep learning step that reads test audio.
  - the 200 clips of outputs/eval_set.csv -> outputs/dl_predictions.csv (read by
    evaluate.py)
  - all filtered 4-class test clips -> outputs/dl_full_test.json (a tighter estimate
    than 200 clips)
It also times the 200 eval clips (feature extraction and model separately), for the
cost comparison.
"""
import json
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score

import config as C
from dl_features import FEATURE_DIR, load_split, log_mel
from dl_train import DEVICE, AudioCNN


def features(paths, stats):
    X = np.stack([log_mel(p) for p in paths])[:, None]
    return torch.from_numpy(((X - stats["mean"]) / stats["std"]).astype(np.float32))


def predict(model, X):
    """Class probabilities, one row per clip."""
    with torch.no_grad():
        return torch.cat([
            torch.softmax(model(X[i:i + 64].to(DEVICE)), dim=1).cpu()
            for i in range(0, len(X), 64)
        ]).numpy()


def main():
    choice = json.loads((C.OUT_DIR / "dl_choice.json").read_text())
    model = AudioCNN(choice["width"]).to(DEVICE)
    model.load_state_dict(torch.load(choice["checkpoint"], map_location=DEVICE))
    model.eval()
    stats = np.load(FEATURE_DIR / "norm_stats.npz")
    evals = pd.read_csv(C.OUT_DIR / "eval_set.csv")
    test = load_split("test")
    assert set(evals["clip_id"]) <= set(
        test["clip_id"]), "eval clips should all be in the test split"

    # warm up so GPU start up is not counted in the timing
    predict(model, torch.zeros(1, 1, 64, 801))
    start = time.perf_counter()
    X = features(evals["path"], stats)
    feature_secs = time.perf_counter() - start
    start = time.perf_counter()
    probs = predict(model, X)
    model_secs = time.perf_counter() - start

    out = pd.DataFrame({
        "item": evals["item"],
        "clip_id": evals["clip_id"],
        "dl_pred": [C.LABELS[i] for i in probs.argmax(1)]
    })
    for j, lab in enumerate(C.LABELS):
        out[f"prob_{lab}"] = probs[:, j].round(4)
    out.to_csv(C.OUT_DIR / "dl_predictions.csv", index=False)

    print(f"Scoring all {len(test)} filtered test clips ...")
    pred = predict(model, features(test["path"], stats)).argmax(1)
    truth = test["y"].to_numpy()
    per_class = f1_score(truth, pred, labels=[0, 1, 2, 3], average=None,
                         zero_division=0)
    full = {
        "n_clips": len(test),
        "macro_f1": round(
            f1_score(truth, pred, labels=[0, 1, 2, 3], average="macro",
                     zero_division=0), 4),
        "accuracy": round(accuracy_score(truth, pred), 4),
        "per_class_f1": {
            lab: round(float(f), 4)
            for lab, f in zip(C.LABELS, per_class)
        },
        "timing_seconds_on_eval": {
            "features": round(feature_secs, 3),
            "model": round(model_secs, 3),
            "n_clips": len(evals)
        },
        "model": {
            "width": choice["width"],
            "seed": choice["seed"],
            "checkpoint": choice["checkpoint"]
        }
    }
    (C.OUT_DIR / "dl_full_test.json").write_text(json.dumps(full, indent=2))
    print(json.dumps(full, indent=2))
    print("Predictions for the 200 eval clips written to "
          f"{C.OUT_DIR / 'dl_predictions.csv'}")


if __name__ == "__main__":
    main()
