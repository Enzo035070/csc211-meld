"""Step 6: train the audio CNN from scratch and choose its width on dev.

Run after dl_features.py:  python dl_train.py

  1. Sanity check: the network must be able to memorise 64 training clips (500
     steps). If it can't, there is a bug.
  2. Tuning grid: base width w in {16, 32, 64}, 3 seeds each (9 runs). Each run trains
     on train, early-stops on dev macro-F1 and keeps its best checkpoint in
     dl_runs/w{w}_s{seed}/.
  3. Choice: the width with the best mean dev macro-F1 (within 0.005 counts as a tie,
     and ties go to the smaller width), then that width's best seed.
Writes outputs/dl_tuning.csv, dl_tuning.png, dl_choice.json and training_curve.png.
Test audio is never read here.
"""
import json
import random
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn

import config as C
from dl_features import FEATURE_DIR

WIDTHS = [16, 32, 64]
SEEDS = [211, 212, 213]
MAX_EPOCHS, PATIENCE, BATCH = 40, 8, 32
OVERFIT_STEPS = 500  # with dropout on it takes 300 to 500 steps to memorise 64 clips
RUNS_DIR = C.ROOT / "dl_runs"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class AudioCNN(nn.Module):

    def __init__(self, w):
        super().__init__()
        layers = []
        for c_in, c_out in [(1, w), (w, 2 * w), (2 * w, 4 * w)]:
            layers += [nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out),
                       nn.ReLU(), nn.MaxPool2d(2)]
        self.conv = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3),
            nn.Linear(4 * w, 64), nn.ReLU(), nn.Dropout(0.3),
            # raw scores since the loss applies softmax itself
            nn.Linear(64, len(C.LABELS)),
        )

    def forward(self, x):
        return self.head(self.conv(x))


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_cache(name):
    """Cached features (kept as float16 on the GPU) and labels for one split."""
    X = torch.from_numpy(np.load(FEATURE_DIR / f"{name}.npy")).to(DEVICE)
    y = torch.tensor(
        pd.read_csv(FEATURE_DIR / f"{name}.csv")["y"].to_numpy()).to(DEVICE)
    return X, y


def class_weights(y):
    counts = torch.bincount(y, minlength=len(C.LABELS)).float()
    return len(y) / (len(C.LABELS) * counts)  # rarer emotions count more


def evaluate(model, X, y, weights):
    """Weighted loss, macro-F1 and accuracy on a whole split."""
    loss_sum = nn.CrossEntropyLoss(weight=weights, reduction="sum")
    model.eval()
    total, preds = 0.0, []
    with torch.no_grad():
        for i in range(0, len(X), 256):
            logits = model(X[i:i + 256].float())
            total += loss_sum(logits, y[i:i + 256]).item()
            preds.append(logits.argmax(1))
    p, t = torch.cat(preds).cpu().numpy(), y.cpu().numpy()
    # the same weighted average the training loss uses
    loss = total / weights[y].sum().item()
    return loss, f1_score(t, p, labels=[0, 1, 2, 3], average="macro",
                          zero_division=0), accuracy_score(t, p)


def overfit_check(train, weights):
    set_seed(C.SEED)
    X, y = train[0][:64], train[1][:64]
    model = AudioCNN(32).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    for _ in range(OVERFIT_STEPS):
        model.train()
        loss = loss_fn(model(X.float()), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    _, _, acc = evaluate(model, X, y, weights)
    print(f"Overfit check: accuracy on the 64 memorised clips = {acc:.3f} "
          f"after {OVERFIT_STEPS} steps")
    if acc < 0.95:
        raise SystemExit(
            "The network could not memorise 64 clips, so something is wrong. Stopping.")
    return acc


def train_run(w, seed, train, dev, weights):
    set_seed(seed)
    out = RUNS_DIR / f"w{w}_s{seed}"
    out.mkdir(parents=True, exist_ok=True)
    model = AudioCNN(w).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    X, y = train
    history, best, since_best = [], None, 0
    run_start = time.perf_counter()
    for epoch in range(1, MAX_EPOCHS + 1):
        start = time.perf_counter()
        model.train()
        order = torch.randperm(len(X), device=DEVICE)
        batch_losses = []
        for i in range(0, len(X), BATCH):
            idx = order[i:i + BATCH]
            loss = loss_fn(model(X[idx].float()), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            batch_losses.append(loss.item())
        val_loss, val_f1, val_acc = evaluate(model, *dev, weights)
        history.append({
            "epoch": epoch,
            "train_loss": np.mean(batch_losses),
            "val_loss": val_loss,
            "val_macro_f1": val_f1,
            "val_accuracy": val_acc,
            "seconds": time.perf_counter() - start
        })
        if best is None or val_f1 > best["best_val_macro_f1"]:
            best = {"best_epoch": epoch, "best_val_macro_f1": val_f1,
                    "val_accuracy_at_best": val_acc}
            torch.save(model.state_dict(), out / "best.pt")
            since_best = 0
        else:
            since_best += 1
            if since_best >= PATIENCE:
                break
    pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    result = {"width": w, "seed": seed, "params": count_params(model), **best,
              "train_seconds": round(time.perf_counter() - run_start, 1)}
    print(f"  w={w} seed={seed}: best dev macro-F1 {best['best_val_macro_f1']:.3f} "
          f"at epoch {best['best_epoch']} ({len(history)} epochs, "
          f"{result['train_seconds']:.0f} s)")
    return result


def choose(tuning):
    by_width = tuning.groupby("width")["best_val_macro_f1"].agg(["mean", "std"])
    top = by_width["mean"].max()
    width = int(min(w for w in by_width.index
                    if by_width.loc[w, "mean"] >= top - 0.005))
    run = tuning[tuning["width"] == width].sort_values("best_val_macro_f1",
                                                       ascending=False).iloc[0]
    return {
        "width": width,
        "seed": int(run["seed"]),
        "run_dir": str(RUNS_DIR / f"w{width}_s{int(run['seed'])}"),
        "checkpoint": str(RUNS_DIR / f"w{width}_s{int(run['seed'])}" / "best.pt"),
        "best_val_macro_f1": float(run["best_val_macro_f1"]),
        "best_epoch": int(run["best_epoch"]),
        "width_mean_val_macro_f1": {int(w): round(float(r["mean"]), 4)
                                    for w, r in by_width.iterrows()},
        "width_sd_val_macro_f1": {int(w): round(float(r["std"]), 4)
                                  for w, r in by_width.iterrows()}
    }


def plot_tuning(tuning):
    by_width = tuning.groupby("width")["best_val_macro_f1"].agg(["mean", "std"])
    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    ax.errorbar(by_width.index, by_width["mean"], yerr=by_width["std"], marker="o",
                capsize=4)
    ax.set_xscale("log", base=2)
    ax.set_xticks(WIDTHS, [str(w) for w in WIDTHS])
    ax.set_xlabel("Base width w (conv filters)")
    ax.set_ylabel("Dev macro-F1 (mean ± sd, 3 seeds)")
    ax.set_title("CNN capacity tuning")
    fig.tight_layout()
    fig.savefig(C.OUT_DIR / "dl_tuning.png", dpi=200)


def plot_curve(choice):
    h = pd.read_csv(f"{choice['run_dir']}/history.csv")
    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.5))
    left.plot(h["epoch"], h["train_loss"], label="train loss")
    left.plot(h["epoch"], h["val_loss"], label="dev loss")
    left.set_ylabel("Weighted cross-entropy")
    left.legend()
    right.plot(h["epoch"], h["val_macro_f1"], color="tab:green")
    right.set_ylabel("Dev macro-F1")
    for ax in (left, right):
        ax.axvline(choice["best_epoch"], color="grey", linestyle="--")
        ax.set_xlabel("Epoch")
    fig.suptitle(f"Chosen CNN: w={choice['width']}, seed {choice['seed']} "
                 f"(dashed line = best epoch)")
    fig.tight_layout()
    fig.savefig(C.OUT_DIR / "training_curve.png", dpi=200)


def main():
    print("Device: "
          f"{torch.cuda.get_device_name(0) if DEVICE.type == 'cuda' else 'CPU'}")
    train, dev = load_cache("train"), load_cache("dev")
    weights = class_weights(train[1])
    print("Class weights:",
          {lab: round(float(wt), 2) for lab, wt in zip(C.LABELS, weights)})
    for w in WIDTHS:
        print(f"Width {w}: {count_params(AudioCNN(w)):,} parameters")
    overfit_check(train, weights)

    results = [train_run(w, seed, train, dev, weights)
               for w in WIDTHS for seed in SEEDS]
    tuning = pd.DataFrame(results)[[
        "width", "seed", "params", "best_epoch", "best_val_macro_f1",
        "val_accuracy_at_best", "train_seconds"
    ]]
    tuning.to_csv(C.OUT_DIR / "dl_tuning.csv", index=False)
    choice = choose(tuning)
    (C.OUT_DIR / "dl_choice.json").write_text(json.dumps(choice, indent=2))
    plot_tuning(tuning)
    plot_curve(choice)
    print(tuning.to_string(index=False))
    print(f"Chosen: width {choice['width']}, seed {choice['seed']} "
          f"(dev macro-F1 {choice['best_val_macro_f1']:.3f})")


if __name__ == "__main__":
    main()
