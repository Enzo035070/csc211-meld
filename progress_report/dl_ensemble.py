"""Step 11: combine the two best fine-tuned models, WavLM-large and Whisper large-v3.

Run after dl_finetune.py wavlm-large and dl_whisper.py finetune:
    python dl_ensemble.py single    attempt 1: one run of each model
    python dl_ensemble.py           attempt 2: every run of each model (extra seeds)

The two were pretrained in very different ways (WavLM: predicting hidden parts of
unlabelled speech; Whisper: transcribing labelled speech), so they may make different
mistakes. Each clip gets a weighted average of the two models' probabilities,
w x WavLM + (1 - w) x Whisper, and the emotion with the highest average wins. w is
chosen on dev (0, 0.1, ..., 1; w = 0 or 1 means one model alone), then test is read
once. Uses the kept attempt of each model (the run folders without _attempt).
Attempt 2 first averages each model over its runs with different seeds
(dl_runs/..._seedN, made with dl_finetune.py wavlm-large N and dl_whisper.py finetune
N), because one run's score depends on its random seed (the CNN's dev macro-F1 varied
by up to 0.03 between seeds) and averaging runs evens that out.
Probabilities come from dev_probs.npy and test_probs.npy in each run folder, or are
recomputed from best.pt if a run did not save them.
Outputs: outputs/ensemble_predictions.csv, ensemble_full_test.json and
ensemble_tuning.csv (attempt 1 adds _attempt1 to the names).
"""
import json
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

import config as C
from dl_features import load_split
from dl_pretrained import DEVICE, load_wave

MODELS = {
    "wavlm-large": C.ROOT / "dl_runs" / "finetune_wavlm-large",
    "whisper-large-v3": C.ROOT / "dl_runs" / "finetune_whisper-large-v3"
}
WEIGHTS = np.round(np.arange(0, 1.01, 0.1), 1)
SINGLE = len(sys.argv) > 1 and sys.argv[1] == "single"
OUT = "ensemble_attempt1" if SINGLE else "ensemble"


def run_dirs(key):
    """The kept run of a model, plus its extra-seed runs unless SINGLE."""
    base = MODELS[key]
    return [base] + ([] if SINGLE else sorted(base.parent.glob(f"{base.name}_seed*")))


def recompute(key, run_dir, split):
    """Probabilities for a split from a run's best checkpoint."""
    waves = [load_wave(p) for p in load_split(split)["path"]]
    if key == "wavlm-large":
        from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
        import dl_finetune
        name = "microsoft/wavlm-large"
        model = AutoModelForAudioClassification.from_pretrained(
            name, num_labels=len(C.LABELS), apply_spec_augment=False).to(DEVICE)
        model.load_state_dict(torch.load(run_dir / "best.pt", map_location=DEVICE))
        return dl_finetune.predict(model, waves,
                                   AutoFeatureExtractor.from_pretrained(name))
    from transformers import WhisperFeatureExtractor
    import dl_whisper
    model = dl_whisper.WhisperEmotion(dl_whisper.load_encoder()).to(DEVICE)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=DEVICE))
    extractor = WhisperFeatureExtractor.from_pretrained(
        dl_whisper.MODEL_NAME, chunk_length=dl_whisper.WINDOW_S)
    return dl_whisper.predict(model, waves, extractor)


def probs(key, split):
    """A model's probabilities for a split, averaged over its runs."""
    out = []
    for run_dir in run_dirs(key):
        path = run_dir / f"{split}_probs.npy"
        if not path.exists():
            print(f"{run_dir.name}: no {path.name}, recomputing from best.pt ...")
            np.save(path, recompute(key, run_dir, split))
            torch.cuda.empty_cache()
        out.append(np.load(path))
    return np.mean(out, axis=0)


def macro_f1(y, p):
    return f1_score(y, p, labels=[0, 1, 2, 3], average="macro", zero_division=0)


def main():
    dev = load_split("dev")
    p_wavlm, p_whisper = probs("wavlm-large", "dev"), probs("whisper-large-v3", "dev")
    y_dev = dev["y"].to_numpy()
    agree = (p_wavlm.argmax(1) == p_whisper.argmax(1)).mean()
    print(f"dev: the two models give the same emotion on {agree:.0%} of clips")
    tuning = [{
        "w_wavlm": w,
        "dev_macro_f1": macro_f1(y_dev, (w * p_wavlm + (1 - w) * p_whisper).argmax(1))
    } for w in WEIGHTS]
    for row in tuning:
        print(f"  w = {row['w_wavlm']:.1f}: dev macro-F1 {row['dev_macro_f1']:.3f}")
    best = max(tuning, key=lambda r: r["dev_macro_f1"])
    w = best["w_wavlm"]
    pd.DataFrame(tuning).to_csv(C.OUT_DIR / f"{OUT}_tuning.csv", index=False)

    # test is read from here on and only once
    test = load_split("test")
    p_test = w * probs("wavlm-large", "test") + (1 - w) * probs(
        "whisper-large-v3", "test")
    pred = p_test.argmax(1)
    truth = test["y"].to_numpy()
    per_class = f1_score(truth, pred, labels=[0, 1, 2, 3], average=None,
                         zero_division=0)
    full = {
        "model": (f"{w} x WavLM-large fine-tuned + "
                  f"{round(1 - w, 1)} x Whisper large-v3 fine-tuned"),
        "n_clips": len(test),
        "macro_f1": round(macro_f1(truth, pred), 4),
        "accuracy": round(float((pred == truth).mean()), 4),
        "per_class_f1": {
            lab: round(float(f), 4)
            for lab, f in zip(C.LABELS, per_class)
        },
        "dev": {
            "w_wavlm": w,
            "best_val_macro_f1": round(best["dev_macro_f1"], 4),
            "dev_agreement_between_models": round(float(agree), 4)
        },
        "runs": {
            key: [d.name for d in run_dirs(key)]
            for key in MODELS
        }
    }
    (C.OUT_DIR / f"{OUT}_full_test.json").write_text(json.dumps(full, indent=2))
    print(json.dumps(full, indent=2))

    # the 200 eval clips are test clips so pick their rows by clip id
    evals = pd.read_csv(C.OUT_DIR / "eval_set.csv")
    row = {c: i for i, c in enumerate(test["clip_id"])}
    p_eval = p_test[[row[c] for c in evals["clip_id"]]]
    out = pd.DataFrame({
        "item": evals["item"],
        "clip_id": evals["clip_id"],
        "ensemble_pred": [C.LABELS[i] for i in p_eval.argmax(1)]
    })
    for j, lab in enumerate(C.LABELS):
        out[f"prob_{lab}"] = p_eval[:, j].round(4)
    out.to_csv(C.OUT_DIR / f"{OUT}_predictions.csv", index=False)


if __name__ == "__main__":
    main()
