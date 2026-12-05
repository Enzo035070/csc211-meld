"""Deep learning approach, inference: the combined model (WavLM-large + Whisper large-v3).

Usage:  python ml_inference.py          predicts the submitted test sample (sample.flac)
        python ml_inference.py CLIP     predicts any speech clip
        python ml_inference.py csv      writes ml_eval.csv (see below)

Loads the pretrained models from Hugging Face (transformers), then the fine-tuned weights
from the WEIGHTS folder: 2 WavLM-large runs and 3 Whisper large-v3 runs (seeds), written by
ml_train.py. Each model's probabilities are averaged over its runs, and the prediction is
the emotion with the highest 0.6 x WavLM + 0.4 x Whisper (w from combine.json, chosen on dev).
"csv" writes ml_eval.csv (Lab 3 format) for the full test set from the test probabilities
each run saved when the test set was read, once, at the end of its training (test_probs.npy).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoFeatureExtractor, WhisperFeatureExtractor

from ml_train import (DEVICE, LABELS, SEEDS, WAVLM, WEIGHTS, WHISPER, WhisperEmotion,
                      load_split, load_wave, wavlm_model, wavlm_predict, whisper_encoder,
                      whisper_predict)


def run_probs(kind, waves):
    """One model's probabilities, averaged over its seed runs (loaded one at a time)."""
    if kind == "wavlm":
        extractor = AutoFeatureExtractor.from_pretrained(WAVLM["name"])
        model = wavlm_model()
    else:
        extractor = WhisperFeatureExtractor.from_pretrained(
            WHISPER["name"], chunk_length=WHISPER["window_s"])
        model = WhisperEmotion(whisper_encoder()).to(DEVICE)
    probs = []
    for seed in SEEDS[kind]:
        state = torch.load(WEIGHTS / f"{kind}_seed{seed}" / "best.pt", map_location=DEVICE)
        model.load_state_dict(state)
        predict = wavlm_predict if kind == "wavlm" else whisper_predict
        probs.append(predict(model, waves, extractor))
    del model
    torch.cuda.empty_cache()
    return np.mean(probs, axis=0)


def combined(p_wavlm, p_whisper):
    w = json.loads((WEIGHTS / "combine.json").read_text())["w_wavlm"]
    return w * p_wavlm + (1 - w) * p_whisper


def write_eval_csv():
    """ml_eval.csv for the full test set, from the saved test probabilities."""
    test = load_split("test")
    p = {kind: np.mean([np.load(WEIGHTS / f"{kind}_seed{s}" / "test_probs.npy") for s in seeds],
                       axis=0) for kind, seeds in SEEDS.items()}
    pred = combined(p["wavlm"], p["whisper"]).argmax(1)
    out = Path(__file__).with_name("ml_eval.csv")
    pd.DataFrame({"Example ID": test["clip_id"],
                  "ML Prediction": [LABELS[i] for i in pred]}).to_csv(out, index=False)
    print(f"{out.name}: {len(test)} test clips")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "csv":
        write_eval_csv()
    else:
        clip = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("sample.flac")
        wave = [load_wave(clip)]
        probs = combined(run_probs("wavlm", wave), run_probs("whisper", wave))[0]
        print(f"Clip: {clip.name}")
        print("Probabilities: " + ", ".join(f"{lab} {p:.2f}" for lab, p in zip(LABELS, probs)))
        print(f"Prediction: {LABELS[int(probs.argmax())]}")
