"""Algorithmic (symbolic) approach: predict a speaker's emotion from a short audio clip with hand-written rules.

Usage:  python symbolic.py           predicts the submitted test sample (sample.flac, next to this file)
        python symbolic.py CLIP      predicts any speech clip

Input: one audio clip. Output: anger, joy, neutral or sadness, plus the rule that fired.
The four measurements and the rule are written by hand. Only the three cut-offs (HI, LO, BRIGHT) and the
average and spread of each measurement were set, on MELD's dev split; nothing was fitted on the test set.
"""
import sys
from pathlib import Path

import librosa
import numpy as np

SR = 16000

# Average and spread of each measurement over the 794 MELD dev clips, used to put all four on one scale.
DEV_STATS = {
    "energy_db": (-28.919726431820195, 4.317095495718748),
    "pitch_var_st": (6.083576479469751, 2.285513161385165),
    "rate": (7.621089390102587, 1.6949209948808515),
    "brightness": (1820.2086563401595, 336.89179970620376),
}
# Cut-offs chosen by trying 2,304 combinations on dev and keeping the best dev macro-F1.
HI, LO, BRIGHT = 0.1, -0.5, -0.25


def acoustic_features(path):
    """Four measurements of one clip: loudness, pitch movement, onset rate and brightness."""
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


def predict(path):
    """Returns (emotion, the rule that fired, the four measurements)."""
    features = acoustic_features(path)
    z = {name: (features[name] - mean) / std for name, (mean, std) in DEV_STATS.items()}
    arousal = (z["energy_db"] + z["pitch_var_st"] + z["rate"]) / 3
    b = z["brightness"]
    if arousal > HI:
        emotion = "joy" if b < BRIGHT else "anger"
        reason = f"arousal {arousal:+.2f} > {HI}; brightness z {b:+.2f} {'<' if b < BRIGHT else '>='} {BRIGHT}"
    elif arousal < LO:
        emotion, reason = "sadness", f"arousal {arousal:+.2f} < {LO}"
    else:
        emotion, reason = "neutral", f"arousal {arousal:+.2f} in [{LO}, {HI}]"
    return emotion, reason, features


if __name__ == "__main__":
    clip = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("sample.flac")
    emotion, reason, features = predict(clip)
    print(f"Clip: {clip.name}")
    print("Measurements: " + ", ".join(f"{name} {value:.2f}" for name, value in features.items()))
    print(f"Rule: {reason}")
    print(f"Prediction: {emotion}")
