"""Deep learning approach, training: the combined model (WavLM-large + Whisper large-v3).

Usage (each takes 20-40 minutes on an RTX 5070 Ti, 16 GB):
    python ml_train.py wavlm 211       fine-tune WavLM-large with seed 211 (and again with 212)
    python ml_train.py whisper 211     fine-tune Whisper large-v3's encoder (also 212 and 213)
    python ml_train.py combine         choose the weight w on dev, from the runs above
    python ml_train.py curves          draw the training curves of every run

Architecture: two pretrained speech models, each with the same two new layers on top
(a 256-unit linear layer, an average over time, then 4 outputs: anger, joy, neutral,
sadness). The final prediction is 0.6 x WavLM + 0.4 x Whisper, averaging each model's
probabilities over its seed runs (w = 0.6 was chosen on dev).
Which weights are trained:
  - WavLM-large (Microsoft, 317M weights): its convolutional feature encoder stays frozen;
    its transformer is fine-tuned (from epoch 2) and the two new layers are trained.
  - Whisper large-v3 encoder (OpenAI, 635M weights): its convolution layers and lower 24 of
    32 transformer layers stay frozen; the top 8 layers are fine-tuned (from epoch 2) and
    the two new layers are trained.
  - The two new layers of each model start from random numbers (trained from scratch).
The pretrained weights come from Hugging Face (transformers). Training uses MELD train
(7,301 clips: anger, joy, neutral, sadness, 1 to 10 s long); every choice (epochs, w) is
made on MELD dev (794 clips). Test audio is never read here; see ml_inference.py.
Writes into WEIGHTS: <run>/best.pt (best dev epoch), <run>/history.csv (one row per epoch),
<run>/dev_probs.npy, and combine.json.
"""
import json
import random
import sys
import time
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from transformers import (AutoFeatureExtractor, AutoModelForAudioClassification,
                          WhisperFeatureExtractor, WhisperModel)

MELD_DIR = Path(r"D:\csc211-meld\data")  # manifest.csv and audio/{train,dev,test}
WEIGHTS = Path(__file__).resolve().parent / "weights"
LABELS = ["anger", "joy", "neutral", "sadness"]
SR = 16000
CLIP_SAMPLES = 8 * SR  # every model reads the first 8 s of a clip
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEEDS = {"wavlm": [211, 212], "whisper": [211, 212, 213]}

# hyperparameters (each one's reason is in the report and README)
LR, HEAD_LR, FROZEN_EPOCHS = 1e-5, 1e-3, 1  # pretrained layers, new layers
WAVLM = {"name": "microsoft/wavlm-large", "batch": 8, "max_epochs": 15, "patience": 3}
WHISPER = {"name": "openai/whisper-large-v3", "batch": 16, "max_epochs": 10, "patience": 3,
           "trained_layers": 8, "window_s": 10}
FRAMES_PER_S, SAMPLES_PER_FRAME = 50, 320  # Whisper encoder frames
W_GRID = np.round(np.arange(0, 1.01, 0.1), 1)  # weight of WavLM when combining


# ---------------------------------------------------------------- data

def load_split(split):
    """Manifest rows for one split: the 4 emotions, clips 1 to 10 s long."""
    df = pd.read_csv(MELD_DIR / "manifest.csv")
    keep = ((df["split"] == split) & df["emotion"].isin(LABELS)
            & df["duration_s"].between(1.0, 10.0))
    df = df[keep].copy()
    df["y"] = df["emotion"].map(LABELS.index)
    df["path"] = [str(MELD_DIR / p) for p in df["path"]]
    return df.reset_index(drop=True)


def load_wave(path):
    y, _ = librosa.load(path, sr=SR, mono=True)
    return y[:CLIP_SAMPLES]


def class_weights(y):
    """N / (4 x count of each emotion): mistakes on rare emotions cost more."""
    counts = torch.bincount(y, minlength=len(LABELS)).float()
    return len(y) / (len(LABELS) * counts)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def macro_f1(truth, pred):
    return f1_score(truth, pred, labels=[0, 1, 2, 3], average="macro", zero_division=0)


# ---------------------------------------------------------------- WavLM-large

def length_groups(waves, size, rng=None):
    """Groups of clips with similar lengths, so a group needs almost no padding.
    (Random groups padded a 2-3 s clip to 64-80% silence and training did not learn.)"""
    order = np.argsort([len(w) for w in waves], kind="stable")
    groups = [order[i:i + size] for i in range(0, len(order), size)]
    if rng is not None:
        rng.shuffle(groups)  # shuffle the group order every epoch
    return groups


def wavlm_batches(waves, groups, extractor):
    for idx in groups:
        inputs = extractor([waves[j] for j in idx], sampling_rate=SR, padding=True,
                           return_attention_mask=True, return_tensors="pt")
        yield (torch.as_tensor(idx, device=DEVICE), inputs.input_values.to(DEVICE),
               inputs.attention_mask.to(DEVICE))


def wavlm_model():
    """WavLM-large with the two new layers (projector 1024 -> 256, classifier 256 -> 4)."""
    model = AutoModelForAudioClassification.from_pretrained(
        WAVLM["name"], num_labels=len(LABELS), apply_spec_augment=False).to(DEVICE)
    model.freeze_feature_encoder()  # the convolutional part reading the waveform
    return model


def wavlm_predict(model, waves, extractor):
    model.eval()
    probs = np.zeros((len(waves), len(LABELS)), dtype=np.float32)
    with torch.no_grad():
        for idx, x, mask in wavlm_batches(waves, length_groups(waves, WAVLM["batch"]),
                                          extractor):
            probs[idx.cpu().numpy()] = torch.softmax(
                model(x, attention_mask=mask).logits, dim=1).cpu().numpy()
    return probs


# ---------------------------------------------------------------- Whisper large-v3

def whisper_encoder():
    """Whisper large-v3's encoder, cut from a 30 s to a 10 s window (first 500 positions)."""
    # training in 16 bit gave a NaN loss so the encoder is converted to 32 bit
    # loading 16 bit first gives the same values with half the peak memory
    model = WhisperModel.from_pretrained(WHISPER["name"], dtype=torch.float16)
    encoder = model.get_encoder()
    del model  # frees the decoder
    encoder = encoder.float()
    n = WHISPER["window_s"] * FRAMES_PER_S
    positions = nn.Embedding(n, encoder.config.d_model)
    positions.weight.data.copy_(encoder.embed_positions.weight.data[:n])
    positions.requires_grad_(False)
    encoder.embed_positions = positions
    encoder.config.max_source_positions = n
    return encoder.to(DEVICE)


def masked_mean(hidden, n_frames):
    """Average over each clip's real frames only, ignoring the silence after it."""
    keep = (torch.arange(hidden.shape[1], device=hidden.device)[None]
            < n_frames[:, None]).unsqueeze(-1)
    return (hidden * keep).sum(dim=1) / keep.sum(dim=1)


class WhisperEmotion(nn.Module):
    """Whisper encoder, then the same two new layers as WavLM."""

    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.projector = nn.Linear(encoder.config.d_model, 256)
        self.classifier = nn.Linear(256, len(LABELS))

    def forward(self, features, n_frames):
        hidden = self.projector(self.encoder(features).last_hidden_state)
        return self.classifier(masked_mean(hidden, n_frames))


def whisper_batches(waves, order, extractor, size):
    """Clips as 10 s log-mel spectrograms (Whisper's input), plus each clip's real frames."""
    max_frames = WHISPER["window_s"] * FRAMES_PER_S
    for i in range(0, len(order), size):
        idx = order[i:i + size]
        feats = extractor([waves[j] for j in idx], sampling_rate=SR,
                          return_tensors="pt").input_features
        n = torch.tensor([min(max_frames, -(-len(waves[j]) // SAMPLES_PER_FRAME)) for j in idx],
                         device=DEVICE)
        yield torch.as_tensor(idx, device=DEVICE), feats.to(DEVICE), n


def whisper_predict(model, waves, extractor):
    model.eval()
    probs = np.zeros((len(waves), len(LABELS)), dtype=np.float32)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for idx, x, n in whisper_batches(waves, np.arange(len(waves)), extractor, 16):
            probs[idx.cpu().numpy()] = torch.softmax(model(x, n).float(), dim=1).cpu().numpy()
    return probs


# ---------------------------------------------------------------- training

def train(kind, seed):
    """Fine-tune one model with one seed. Epoch 1 trains only the new layers; then the
    unfrozen pretrained layers learn too. Keeps the epoch with the best dev macro-F1."""
    set_seed(seed)
    cfg = WAVLM if kind == "wavlm" else WHISPER
    run_dir = WEIGHTS / f"{kind}_seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    train_df, dev_df = load_split("train"), load_split("dev")
    train_waves = [load_wave(p) for p in train_df["path"]]
    dev_waves = [load_wave(p) for p in dev_df["path"]]

    if kind == "wavlm":
        extractor = AutoFeatureExtractor.from_pretrained(cfg["name"])
        model = wavlm_model()
        model.gradient_checkpointing_enable()  # recompute in-between values: fits 16 GB
        pretrained = [p for p in model.base_model.parameters() if p.requires_grad]
    else:
        extractor = WhisperFeatureExtractor.from_pretrained(cfg["name"],
                                                            chunk_length=cfg["window_s"])
        encoder = whisper_encoder()
        encoder.gradient_checkpointing_enable()
        model = WhisperEmotion(encoder).to(DEVICE)
        frozen = (encoder.conv1, encoder.conv2, *encoder.layers[:-cfg["trained_layers"]])
        for part in frozen:
            part.requires_grad_(False)
        pretrained = [p for p in encoder.parameters() if p.requires_grad]
    new_layers = list(model.projector.parameters()) + list(model.classifier.parameters())

    y_train = torch.tensor(train_df["y"].to_numpy(), device=DEVICE)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights(y_train))
    opt = torch.optim.Adam([{"params": pretrained, "lr": LR},
                            {"params": new_layers, "lr": HEAD_LR}])
    rng = np.random.default_rng(seed)
    history, best, since_best = [], None, 0
    for epoch in range(1, cfg["max_epochs"] + 1):
        start = time.perf_counter()
        for p in pretrained:
            p.requires_grad = epoch > FROZEN_EPOCHS  # Adam skips weights with no gradient
        model.train()
        losses = []
        if kind == "wavlm":
            for idx, x, mask in wavlm_batches(
                    train_waves, length_groups(train_waves, cfg["batch"], rng), extractor):
                loss = loss_fn(model(x, attention_mask=mask).logits, y_train[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
                losses.append(loss.item())
            dev_probs = wavlm_predict(model, dev_waves, extractor)
        else:
            order = rng.permutation(len(train_waves))
            for idx, x, n in whisper_batches(train_waves, order, extractor, cfg["batch"]):
                with torch.autocast("cuda", dtype=torch.bfloat16):  # 16-bit maths: fits 16 GB
                    logits = model(x, n)
                loss = loss_fn(logits.float(), y_train[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
                losses.append(loss.item())
            dev_probs = whisper_predict(model, dev_waves, extractor)
        dev_pred = dev_probs.argmax(1)
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)),
                        "val_macro_f1": macro_f1(dev_df["y"], dev_pred),
                        "val_accuracy": accuracy_score(dev_df["y"], dev_pred),
                        "seconds": time.perf_counter() - start})
        print(f"{kind} seed {seed} epoch {epoch}: train loss {history[-1]['train_loss']:.3f}, "
              f"dev macro-F1 {history[-1]['val_macro_f1']:.3f}", flush=True)
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
        if best is None or history[-1]["val_macro_f1"] > best:
            best = history[-1]["val_macro_f1"]
            torch.save(model.state_dict(), run_dir / "best.pt")  # the weight checkpoint
            np.save(run_dir / "dev_probs.npy", dev_probs)
            since_best = 0
        else:
            since_best += 1
            if since_best >= cfg["patience"]:
                break  # early stopping on dev macro-F1


def combine():
    """Average each model over its seed runs, then try w x WavLM + (1 - w) x Whisper on dev."""
    y_dev = load_split("dev")["y"].to_numpy()
    p = {kind: np.mean([np.load(WEIGHTS / f"{kind}_seed{s}" / "dev_probs.npy")
                        for s in seeds], axis=0) for kind, seeds in SEEDS.items()}
    tuning = {float(w): macro_f1(y_dev, (w * p["wavlm"] + (1 - w) * p["whisper"]).argmax(1))
              for w in W_GRID}
    for w, f in tuning.items():
        print(f"w = {w:.1f}: dev macro-F1 {f:.3f}")
    w = max(tuning, key=tuning.get)
    (WEIGHTS / "combine.json").write_text(json.dumps(
        {"w_wavlm": w, "dev_macro_f1": tuning[w], "seeds": SEEDS}, indent=2))
    print(f"chosen: w = {w} (dev macro-F1 {tuning[w]:.3f})")


def curves():
    """Training loss and dev macro-F1 per epoch for every run (training_curves.png)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
    for kind, seeds in SEEDS.items():
        for s in seeds:
            h = pd.read_csv(WEIGHTS / f"{kind}_seed{s}" / "history.csv")
            style = "-" if kind == "wavlm" else "--"
            left.plot(h["epoch"], h["train_loss"], style, marker="o", label=f"{kind} seed {s}")
            right.plot(h["epoch"], h["val_macro_f1"], style, marker="o", label=f"{kind} seed {s}")
    left.set(xlabel="Epoch", ylabel="Training loss (class-weighted cross-entropy)")
    right.set(xlabel="Epoch", ylabel="Dev macro-F1")
    for ax in (left, right):
        ax.axvline(FROZEN_EPOCHS + 0.5, color="grey", linestyle=":")  # pretrained layers unfreeze
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(WEIGHTS / "training_curves.png", dpi=200)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode in ("wavlm", "whisper") and len(sys.argv) == 3:
        train(mode, int(sys.argv[2]))
    elif mode == "combine":
        combine()
    elif mode == "curves":
        curves()
    else:
        sys.exit(__doc__)
