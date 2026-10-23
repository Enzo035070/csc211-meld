"""Step 9: fine-tune the same pretrained model on MELD.

Run after dl_features.py:  python dl_finetune.py               (wav2vec2-base)
                           python dl_finetune.py wavlm-large   (the larger model, same settings)

A small classification layer is put on top of the pretrained model (described here for wav2vec2-base). Unlike step 8, training now changes
wav2vec2's own weights as well as the new layer. Its first block, which reads the raw waveform,
stays frozen (the usual practice; it also saves memory). No augmentation, as in the CNN.

Attempt 4 (this version): each group of 8 clips is made of clips with similar lengths.
A group must be one length, so shorter clips are padded with silence. In random groups a typical
2-3 s clip sat next to an 8 s clip and became 64-80% silence, which changed what wav2vec2 made of it
(similarity to the same clip on its own fell to 0.30-0.87). Grouping by length removes most padding.
Kept from attempt 3: freeze first, then fine-tune.
  - epoch 1: all of wav2vec2 is frozen and only the two new layers learn (learning rate 0.001)
  - from epoch 2: wav2vec2's layers are unfrozen with a small learning rate (0.00001)
Attempts 1-3 used random groups and never learned: training loss stayed at the level of guessing.
Attempts 1 and 2 only changed learning rates; attempt 3's frozen first epoch still did worse than the
frozen model of step 8, which pointed to the padding. Files: dl_runs/finetune_attempt{1,2,3}/ and
outputs/finetuned_attempt{1,2,3}_*.
  - trains on train with class-weighted cross-entropy, early-stops on dev macro-F1, keeps the best epoch
  - then reads test audio once: the 200 eval clips -> outputs/finetuned_predictions.csv,
    all filtered test clips -> outputs/finetuned_full_test.json
Other models add their name to these files and to the run folder, e.g. finetuned_wavlm-large_*.
"""
import json
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

import config as C
from dl_features import SR, load_split
from dl_pretrained import DEVICE, MODELS, chosen_model, load_wave
from dl_train import class_weights, set_seed

MAX_EPOCHS, PATIENCE, BATCH = 6, 2, 8
LR, HEAD_LR = 1e-5, 1e-3    # pretrained layers, new layers
FROZEN_EPOCHS = 1           # epochs that train only the new layers


def length_groups(waves, rng=None):
    """Clip indices in groups of 8 with similar lengths, so a group needs almost no padding.
    With rng, the order of the groups is shuffled (the clips inside a group stay together)."""
    order = np.argsort([len(w) for w in waves], kind="stable")
    groups = [order[i:i + BATCH] for i in range(0, len(order), BATCH)]
    if rng is not None:
        rng.shuffle(groups)
    return groups


def batches(waves, groups, extractor):
    """One group at a time, zero-padded to the longest clip in the group, plus the padding mask
    for models built to use one (WavLM-large); wav2vec2-base is meant to get plain padded audio."""
    for idx in groups:
        # The mask is always requested so each clip is normalized over its real length.
        inputs = extractor([waves[j] for j in idx], sampling_rate=SR, padding=True,
                           return_attention_mask=True, return_tensors="pt")
        mask = inputs.attention_mask.to(DEVICE) if extractor.return_attention_mask else None
        yield torch.as_tensor(idx, device=DEVICE), inputs.input_values.to(DEVICE), mask


def predict(model, waves, extractor):
    """Class probabilities in the original clip order."""
    model.eval()
    probs = np.zeros((len(waves), len(C.LABELS)), dtype=np.float32)
    with torch.no_grad():
        for idx, x, mask in batches(waves, length_groups(waves), extractor):
            probs[idx.cpu().numpy()] = torch.softmax(model(x, attention_mask=mask).logits, dim=1).cpu().numpy()
    return probs


def scores(truth, pred):
    return (f1_score(truth, pred, labels=[0, 1, 2, 3], average="macro", zero_division=0),
            accuracy_score(truth, pred))


def main():
    key, tag = chosen_model()
    run_dir = C.ROOT / "dl_runs" / f"finetune{tag}"
    set_seed(C.SEED)
    extractor = AutoFeatureExtractor.from_pretrained(MODELS[key])
    model = AutoModelForAudioClassification.from_pretrained(
        MODELS[key], num_labels=len(C.LABELS), apply_spec_augment=False).to(DEVICE)
    model.freeze_feature_encoder()
    if key == "wavlm-large":
        # Recompute in-between values during training instead of storing them: same results, less memory,
        # needed to fit 16 GB of GPU memory. Without it, epoch 2 ran out of memory.
        model.gradient_checkpointing_enable()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"{MODELS[key]}: {sum(p.numel() for p in model.parameters()):,} parameters, {trainable:,} trainable")

    train, dev = load_split("train"), load_split("dev")
    print(f"Loading {len(train)} train and {len(dev)} dev clips ...")
    train_waves, dev_waves = [load_wave(p) for p in train["path"]], [load_wave(p) for p in dev["path"]]
    y_train = torch.tensor(train["y"].to_numpy(), device=DEVICE)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights(y_train))
    new_layers = list(model.projector.parameters()) + list(model.classifier.parameters())
    pretrained = [p for p in model.base_model.parameters() if p.requires_grad]
    opt = torch.optim.Adam([{"params": pretrained, "lr": LR}, {"params": new_layers, "lr": HEAD_LR}])
    rng = np.random.default_rng(C.SEED)

    run_dir.mkdir(parents=True, exist_ok=True)
    history, best, since_best = [], None, 0
    run_start = time.perf_counter()
    for epoch in range(1, MAX_EPOCHS + 1):
        start = time.perf_counter()
        for p in pretrained:
            p.requires_grad = epoch > FROZEN_EPOCHS    # Adam skips weights that get no gradient
        model.train()
        losses = []
        for idx, x, mask in batches(train_waves, length_groups(train_waves, rng), extractor):
            loss = loss_fn(model(x, attention_mask=mask).logits, y_train[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        val_f1, val_acc = scores(dev["y"], predict(model, dev_waves, extractor).argmax(1))
        history.append({"epoch": epoch, "train_loss": np.mean(losses), "val_macro_f1": val_f1,
                        "val_accuracy": val_acc, "seconds": time.perf_counter() - start})
        print(f"  epoch {epoch}: train loss {np.mean(losses):.3f}, dev macro-F1 {val_f1:.3f}, "
              f"dev accuracy {val_acc:.3f} ({history[-1]['seconds']:.0f} s)")
        if best is None or val_f1 > best["best_val_macro_f1"]:
            best = {"best_epoch": epoch, "best_val_macro_f1": round(val_f1, 4), "val_accuracy_at_best": round(val_acc, 4)}
            torch.save(model.state_dict(), run_dir / "best.pt")
            since_best = 0
        else:
            since_best += 1
            if since_best >= PATIENCE:
                break
    pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
    train_secs = time.perf_counter() - run_start
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=DEVICE))

    # Test audio is read from here on, once.
    evals, test = pd.read_csv(C.OUT_DIR / "eval_set.csv"), load_split("test")
    start = time.perf_counter()
    probs = predict(model, [load_wave(p) for p in evals["path"]], extractor)
    eval_secs = time.perf_counter() - start
    out = pd.DataFrame({"item": evals["item"], "clip_id": evals["clip_id"],
                        f"finetuned{tag}_pred": [C.LABELS[i] for i in probs.argmax(1)]})
    for j, lab in enumerate(C.LABELS):
        out[f"prob_{lab}"] = probs[:, j].round(4)
    out.to_csv(C.OUT_DIR / f"finetuned{tag}_predictions.csv", index=False)

    print(f"Scoring all {len(test)} filtered test clips ...")
    pred = predict(model, [load_wave(p) for p in test["path"]], extractor).argmax(1)
    truth = test["y"].to_numpy()
    macro, acc = scores(truth, pred)
    per_class = f1_score(truth, pred, labels=[0, 1, 2, 3], average=None, zero_division=0)
    full = {"model": MODELS[key], "n_clips": len(test), "macro_f1": round(macro, 4), "accuracy": round(acc, 4),
            "per_class_f1": {lab: round(float(f), 4) for lab, f in zip(C.LABELS, per_class)},
            "dev": best, "epochs_run": len(history), "train_seconds": round(train_secs, 1),
            "learning_rates": {"pretrained_layers": LR, "new_layers": HEAD_LR}, "frozen_epochs": FROZEN_EPOCHS,
            "timing_seconds_on_eval": {"loading_and_model": round(eval_secs, 3), "n_clips": len(evals)}}
    (C.OUT_DIR / f"finetuned{tag}_full_test.json").write_text(json.dumps(full, indent=2))
    print(json.dumps(full, indent=2))


if __name__ == "__main__":
    main()
