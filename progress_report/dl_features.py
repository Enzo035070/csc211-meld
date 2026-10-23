"""Step 5: turn MELD audio into log-mel spectrograms for the deep learning approach.

Run once:  python dl_features.py

Builds the train and dev caches only. Test audio is not read here; dl_predict.py reads it once,
at the very end.
  - every clip: first 8 s (zero-padded if shorter) -> 64-band log-mel spectrogram, shape (1, 64, 801)
  - normalization: mean and std of each mel band, computed on train only, applied to train and dev
Writes data/features/{train,dev}.npy (float16), data/features/{train,dev}.csv and norm_stats.npz.
"""
import numpy as np
import pandas as pd
import librosa

import config as C

SR = 16000
CLIP_SAMPLES = 8 * SR                 # 8 s
N_FFT, HOP, N_MELS = 400, 160, 64     # 25 ms window, 10 ms hop
N_FRAMES = 1 + CLIP_SAMPLES // HOP    # 801
MIN_SEC, MAX_SEC = 1.0, 10.0          # same filter as prepare_data.py
MELD_DIR = C.ROOT.parent / "data"     # the full download: manifest.csv and audio/{train,dev,test}
FEATURE_DIR = C.DATA_DIR / "features"


def load_split(split):
    """Manifest rows for one split: this project's 4 labels, clips 1 to 10 s long."""
    df = pd.read_csv(MELD_DIR / "manifest.csv")
    keep = (df["split"] == split) & df["emotion"].isin(C.LABELS) & df["duration_s"].between(MIN_SEC, MAX_SEC)
    df = df[keep].copy()
    df["y"] = df["emotion"].map(C.LABELS.index)    # anger=0, joy=1, neutral=2, sadness=3
    df["path"] = [str(MELD_DIR / p) for p in df["path"]]
    return df.reset_index(drop=True)


def log_mel(path):
    """One clip -> log-mel spectrogram in dB, shape (64, 801)."""
    y, _ = librosa.load(path, sr=SR, mono=True)
    y = np.pad(y[:CLIP_SAMPLES], (0, max(0, CLIP_SAMPLES - len(y))))
    S = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS)
    return librosa.power_to_db(S, ref=1.0)    # fixed reference, so loud and quiet clips stay different


def build(df):
    X = np.empty((len(df), 1, N_MELS, N_FRAMES), dtype=np.float32)
    for i, path in enumerate(df["path"]):
        X[i, 0] = log_mel(path)
        if (i + 1) % 1000 == 0:
            print(f"  {i + 1} / {len(df)}")
    return X


def main():
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    train, dev = load_split("train"), load_split("dev")

    # MELD restarts dialogue numbers in every split (dia0_utt0 exists in train, dev and test),
    # so the leakage check compares full audio paths, which include the split folder.
    test_paths = set(load_split("test")["path"])
    assert not test_paths & set(train["path"]) and not test_paths & set(dev["path"]), "test clip in train/dev"
    tuning = pd.read_csv(C.OUT_DIR / "tuning_set.csv")
    assert sorted(dev["clip_id"]) == sorted(tuning["clip_id"]), "dev rows differ from tuning_set.csv"

    print(f"Train clips: {len(train)}  Dev clips: {len(dev)}")
    X_train = build(train)
    X_dev = build(dev)

    mean = X_train.mean(axis=(0, 1, 3), keepdims=True)      # one value per mel band, train only
    std = X_train.std(axis=(0, 1, 3), keepdims=True) + 1e-6
    np.savez(FEATURE_DIR / "norm_stats.npz", mean=mean, std=std)

    for name, X, df in [("train", X_train, train), ("dev", X_dev, dev)]:
        X -= mean
        X /= std
        X16 = X.astype(np.float16)
        assert X16.shape[1:] == (1, N_MELS, N_FRAMES) and np.isfinite(X16).all()
        np.save(FEATURE_DIR / f"{name}.npy", X16)
        df[["clip_id", "emotion", "y", "speaker", "duration_s", "path"]].to_csv(FEATURE_DIR / f"{name}.csv", index=False)
        print(f"{name}: {X16.shape}, mean {X16.astype(np.float32).mean():+.3f}, std {X16.astype(np.float32).std():.3f}")
    print(f"Features written to {FEATURE_DIR}")


if __name__ == "__main__":
    main()
