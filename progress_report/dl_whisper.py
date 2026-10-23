"""Step 10: the largest model, the encoder of Whisper large-v3 (635M parameters), frozen and fine-tuned.

Run after dl_features.py:  python dl_whisper.py frozen     (encoder as-is + logistic regression)
                           python dl_whisper.py finetune   (fine-tuned, up to 10 epochs; an hour or more)

Whisper (OpenAI) was trained to transcribe speech from millions of hours of web audio, never on emotions.
Only its encoder is used, with two changes for short clips:
  - Whisper reads 30 s windows; here the window is 10 s (every clip is at most 10 s long). That only
    needs the first 500 of its 1,500 position entries, so the rest are dropped.
  - Clips are padded with silence to 10 s, and the summary averages only the frames of real audio
    (50 per second). Averaging over padding is what broke fine-tuning attempts 1-3 in dl_finetune.py.
Fine-tuning follows dl_finetune.py: epoch 1 trains only the two new layers (learning rate 0.001), then the
encoder is unfrozen at 0.00001 (its first two convolution layers stay frozen); class-weighted loss; early
stopping on dev macro-F1. To fit the 16 GB GPU the maths runs in bfloat16 (16-bit numbers) and in-between
values are recomputed instead of stored (gradient checkpointing).
Test audio is read once, at the end: outputs/pretrained_whisper-large-v3_* (frozen) or
outputs/finetuned_whisper-large-v3_* (fine-tuned), plus dl_runs/finetune_whisper-large-v3/history.csv.
"""
import json
import math
import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from torch import nn
from transformers import WhisperFeatureExtractor, WhisperModel

import config as C
from dl_features import FEATURE_DIR, SR, load_split
from dl_pretrained import C_VALUES, DEVICE, load_wave
from dl_train import class_weights, set_seed

MODEL_NAME = "openai/whisper-large-v3"
TAG = "_whisper-large-v3"
WINDOW_S, FRAMES_PER_S, SAMPLES_PER_FRAME = 10, 50, 320
MAX_EPOCHS, PATIENCE = 10, 3
BATCH = 16    # fastest per clip that fits: about 12.4 GB of the 16 GB GPU (24 overflowed into system memory)
LR, HEAD_LR, FROZEN_EPOCHS = 1e-5, 1e-3, 1


def load_encoder():
    """Whisper large-v3's encoder, cut down to a 10 s window."""
    # The checkpoint is stored in 16-bit; training needs 32-bit weights (16-bit weights gave a NaN loss).
    encoder = WhisperModel.from_pretrained(MODEL_NAME, dtype=torch.float32).get_encoder()
    n = WINDOW_S * FRAMES_PER_S                                   # 500 positions instead of 1500
    positions = nn.Embedding(n, encoder.config.d_model)
    positions.weight.data.copy_(encoder.embed_positions.weight.data[:n])
    positions.requires_grad_(False)
    encoder.embed_positions = positions
    encoder.config.max_source_positions = n
    return encoder.to(DEVICE)


def real_frames(wave):
    return min(WINDOW_S * FRAMES_PER_S, math.ceil(len(wave) / SAMPLES_PER_FRAME))


def masked_mean(hidden, n_frames):
    """Average over each clip's real audio frames only, ignoring the silence after it."""
    keep = (torch.arange(hidden.shape[1], device=hidden.device)[None] < n_frames[:, None]).unsqueeze(-1)
    return (hidden * keep).sum(dim=1) / keep.sum(dim=1)


class WhisperEmotion(nn.Module):
    """Whisper encoder, then the same two new layers as the other fine-tuned models."""
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.projector = nn.Linear(encoder.config.d_model, 256)
        self.classifier = nn.Linear(256, len(C.LABELS))

    def forward(self, features, n_frames):
        hidden = self.projector(self.encoder(features).last_hidden_state)
        return self.classifier(masked_mean(hidden, n_frames))


def batches(waves, order, extractor, size=BATCH):
    """Groups of clips as 10 s log-mel features, plus each clip's number of real frames."""
    for i in range(0, len(order), size):
        idx = order[i:i + size]
        feats = extractor([waves[j] for j in idx], sampling_rate=SR, return_tensors="pt").input_features
        n = torch.tensor([real_frames(waves[j]) for j in idx], device=DEVICE)
        yield torch.as_tensor(idx, device=DEVICE), feats.to(DEVICE), n


def embed(waves, extractor, encoder):
    """Frozen mode: one 1,280-number summary per clip."""
    out = np.empty((len(waves), encoder.config.d_model), dtype=np.float32)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for idx, x, n in batches(waves, np.arange(len(waves)), extractor, size=16):
            out[idx.cpu().numpy()] = masked_mean(encoder(x).last_hidden_state, n).float().cpu().numpy()
    return out


def predict(model, waves, extractor):
    model.eval()
    probs = np.zeros((len(waves), len(C.LABELS)), dtype=np.float32)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for idx, x, n in batches(waves, np.arange(len(waves)), extractor, size=16):
            probs[idx.cpu().numpy()] = torch.softmax(model(x, n).float(), dim=1).cpu().numpy()
    return probs


def scores(truth, pred):
    return (f1_score(truth, pred, labels=[0, 1, 2, 3], average="macro", zero_division=0),
            accuracy_score(truth, pred))


def write_outputs(prefix, probs_eval, pred_test, evals, test, extra):
    out = pd.DataFrame({"item": evals["item"], "clip_id": evals["clip_id"],
                        f"{prefix}{TAG}_pred": [C.LABELS[i] for i in probs_eval.argmax(1)]})
    for j, lab in enumerate(C.LABELS):
        out[f"prob_{lab}"] = probs_eval[:, j].round(4)
    out.to_csv(C.OUT_DIR / f"{prefix}{TAG}_predictions.csv", index=False)
    truth = test["y"].to_numpy()
    macro, acc = scores(truth, pred_test)
    per_class = f1_score(truth, pred_test, labels=[0, 1, 2, 3], average=None, zero_division=0)
    full = {"model": MODEL_NAME, "n_clips": len(test), "macro_f1": round(macro, 4), "accuracy": round(acc, 4),
            "per_class_f1": {lab: round(float(f), 4) for lab, f in zip(C.LABELS, per_class)}, **extra}
    (C.OUT_DIR / f"{prefix}{TAG}_full_test.json").write_text(json.dumps(full, indent=2))
    print(json.dumps(full, indent=2))


def run_frozen(extractor, train, dev, train_waves, dev_waves):
    encoder = load_encoder().eval()
    print("Embedding train and dev clips ...")
    E_train, E_dev = embed(train_waves, extractor, encoder), embed(dev_waves, extractor, encoder)
    np.save(FEATURE_DIR / "whisper-large-v3_train.npy", E_train)
    np.save(FEATURE_DIR / "whisper-large-v3_dev.npy", E_dev)
    scaler = StandardScaler().fit(E_train)    # train statistics only
    tuning = []
    for c in C_VALUES:
        clf = LogisticRegression(C=c, class_weight="balanced", max_iter=3000).fit(scaler.transform(E_train), train["y"])
        f1, acc = scores(dev["y"], clf.predict(scaler.transform(E_dev)))
        tuning.append({"C": c, "dev_macro_f1": f1, "dev_accuracy": acc})
        print(f"  C={c}: dev macro-F1 {f1:.3f}")
    best_c = max(tuning, key=lambda r: r["dev_macro_f1"])["C"]
    clf = LogisticRegression(C=best_c, class_weight="balanced", max_iter=3000).fit(scaler.transform(E_train), train["y"])
    pd.DataFrame(tuning).to_csv(C.OUT_DIR / f"pretrained{TAG}_tuning.csv", index=False)

    # Test audio is read from here on, once.
    evals, test = pd.read_csv(C.OUT_DIR / "eval_set.csv"), load_split("test")
    start = time.perf_counter()
    probs = clf.predict_proba(scaler.transform(embed([load_wave(p) for p in evals["path"]], extractor, encoder)))
    eval_secs = time.perf_counter() - start
    pred_test = clf.predict(scaler.transform(embed([load_wave(p) for p in test["path"]], extractor, encoder)))
    write_outputs("pretrained", probs, pred_test, evals, test,
                  {"chosen_C": best_c, "timing_seconds_on_eval": {"embedding_and_classifier": round(eval_secs, 3),
                                                                   "n_clips": len(evals)}})


def run_finetune(extractor, train, dev, train_waves, dev_waves):
    set_seed(C.SEED)
    encoder = load_encoder()
    encoder.gradient_checkpointing_enable()
    model = WhisperEmotion(encoder).to(DEVICE)
    for conv in (encoder.conv1, encoder.conv2):     # the part reading the raw spectrogram stays frozen
        conv.requires_grad_(False)
    pretrained = [p for p in encoder.parameters() if p.requires_grad]
    new_layers = list(model.projector.parameters()) + list(model.classifier.parameters())
    print(f"{MODEL_NAME} encoder: {sum(p.numel() for p in model.parameters()):,} parameters, "
          f"{sum(p.numel() for p in pretrained + new_layers):,} trainable")
    y_train = torch.tensor(train["y"].to_numpy(), device=DEVICE)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights(y_train))
    opt = torch.optim.Adam([{"params": pretrained, "lr": LR}, {"params": new_layers, "lr": HEAD_LR}])
    rng = np.random.default_rng(C.SEED)

    run_dir = C.ROOT / "dl_runs" / f"finetune{TAG}"
    run_dir.mkdir(parents=True, exist_ok=True)
    history, best, since_best = [], None, 0
    run_start = time.perf_counter()
    for epoch in range(1, MAX_EPOCHS + 1):
        start = time.perf_counter()
        for p in pretrained:
            p.requires_grad = epoch > FROZEN_EPOCHS    # Adam skips weights that get no gradient
        model.train()
        torch.cuda.reset_peak_memory_stats()
        losses = []
        for idx, x, n in batches(train_waves, rng.permutation(len(train_waves)), extractor):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x, n)
            loss = loss_fn(logits.float(), y_train[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        val_f1, val_acc = scores(dev["y"], predict(model, dev_waves, extractor).argmax(1))
        history.append({"epoch": epoch, "train_loss": np.mean(losses), "val_macro_f1": val_f1, "val_accuracy": val_acc,
                        "seconds": time.perf_counter() - start,
                        "peak_gpu_gb": torch.cuda.max_memory_allocated() / 2**30})
        print(f"  epoch {epoch}: train loss {np.mean(losses):.3f}, dev macro-F1 {val_f1:.3f}, dev accuracy {val_acc:.3f} "
              f"({history[-1]['seconds']:.0f} s, peak GPU {history[-1]['peak_gpu_gb']:.1f} GB)")
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
        if best is None or val_f1 > best["best_val_macro_f1"]:
            best = {"best_epoch": epoch, "best_val_macro_f1": round(val_f1, 4), "val_accuracy_at_best": round(val_acc, 4)}
            torch.save(model.state_dict(), run_dir / "best.pt")
            since_best = 0
        else:
            since_best += 1
            if since_best >= PATIENCE:
                break
    train_secs = time.perf_counter() - run_start
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=DEVICE))

    # Test audio is read from here on, once.
    evals, test = pd.read_csv(C.OUT_DIR / "eval_set.csv"), load_split("test")
    start = time.perf_counter()
    probs = predict(model, [load_wave(p) for p in evals["path"]], extractor)
    eval_secs = time.perf_counter() - start
    pred_test = predict(model, [load_wave(p) for p in test["path"]], extractor).argmax(1)
    write_outputs("finetuned", probs, pred_test, evals, test,
                  {"dev": best, "epochs_run": len(history), "train_seconds": round(train_secs, 1),
                   "learning_rates": {"pretrained_layers": LR, "new_layers": HEAD_LR}, "frozen_epochs": FROZEN_EPOCHS,
                   "batch": BATCH, "timing_seconds_on_eval": {"loading_and_model": round(eval_secs, 3),
                                                              "n_clips": len(evals)}})


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode not in ("frozen", "finetune"):
        raise SystemExit("Usage: python dl_whisper.py frozen   or   python dl_whisper.py finetune")
    extractor = WhisperFeatureExtractor.from_pretrained(MODEL_NAME, chunk_length=WINDOW_S)
    train, dev = load_split("train"), load_split("dev")
    print(f"Loading {len(train)} train and {len(dev)} dev clips ...")
    train_waves, dev_waves = [load_wave(p) for p in train["path"]], [load_wave(p) for p in dev["path"]]
    (run_frozen if mode == "frozen" else run_finetune)(extractor, train, dev, train_waves, dev_waves)


if __name__ == "__main__":
    main()
