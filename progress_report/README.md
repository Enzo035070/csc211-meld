# MELD Speech Emotion: Progress Report Pipeline (Oct 20)

Human baseline and symbolic approaches, scored on one fixed evaluation set.

## Setup (once)

```bash
pip install librosa scikit-learn pandas matplotlib soundfile vaderSentiment huggingface_hub tabulate
```

Open `config.py` and set `LABEL_SET`:
- `"emotion4"`: anger / joy / neutral / sadness (default, 200 eval clips)
- `"sentiment"`: negative / neutral / positive (150 eval clips)

Decide this before anyone starts labelling. Changing it later means relabelling.

## Run

| Step | Command | What it does | Time |
|---|---|---|---|
| 1 | `python prepare_data.py` | Downloads MELD dev + test audio (~0.4 GB), builds the fixed eval set and the human labelling pack | 5 to 15 min |
| 2 | (by hand) | Each annotator labels `human_labelling/clips/` in their own `labels_annotator_A.csv` / `_B.csv` | ~1 hr each |
| 3 | `python symbolic.py` | Tunes both rule systems on dev, predicts on the eval set | 5 to 10 min |
| 4 | `python evaluate.py` | Writes the results table, confusion matrices, examples, fairness preview | seconds |

Steps 2 and 3 can happen in parallel. `evaluate.py` skips empty human sheets, so you can run it early.

Working solo? Fill in only sheet A; the kappa line is simply left out.

## Design choices to state in the report

- **Eval set:** class-balanced random sample from the MELD **test** split (fixed seed 211), clips 1 to 10 s long. The same clips will be used for the deep learning and LLM approaches later. Never edit `outputs/eval_set.csv`.
- **No leakage:** rule thresholds are tuned only on the **dev** split. The test clips are seen once.
- **Primary metric: macro-F1.** MELD is about half neutral, so accuracy rewards always guessing neutral. Macro-F1 weights every emotion equally, which matches the goal of detecting the less common emotions. The majority-class row in the table shows the floor.
- **Uncertainty:** 95% bootstrap CIs, since 200 clips is a small sample.
- **Human protocol:** annotators hear audio only (no transcript, no video, no label), label independently, record time taken. Cohen's kappa measures agreement.

## The two symbolic approaches

**Acoustic rules (how it sounds).** Per clip: loudness (dB), pitch spread (semitones, so male and female voices are comparable), speaking rate (onsets per second), and brightness (spectral centroid). These are z-scored against dev, then:

```
arousal = mean(z_loudness, z_pitch_spread, z_rate)
if arousal > hi:   brightness < b ? joy : anger        (sentiment: positive : negative)
elif arousal < lo: sadness                             (sentiment: negative)
else:              neutral
```

`hi`, `lo` and `b` are grid-searched on dev macro-F1. Each prediction records which rule fired (`acoustic_why`).

**Lexicon rules (what is said).** VADER sentiment score on the MELD transcript, with a threshold tuned on dev. For emotion4, negative splits into anger (anger word or "!") or sadness.

Why two? Your human annotators hear the words as well as the tone. Comparing the two rule systems shows how much each source of information carries, and sets up the deep learning approach (audio only) versus the LLM (likely transcript-based) later.

## Outputs (`outputs/`)

| File | Use in report |
|---|---|
| `results_table.md` | Paste as the preliminary results table |
| `confusion_matrices.png` | Figure: where each approach confuses classes |
| `examples.csv` | Sorted hardest first: pick 2 to 3 failures and 1 to 2 successes to discuss |
| `per_class_f1.csv` | Which emotions each approach handles |
| `fairness_by_gender.csv` | Early evidence for the fairness consideration |
| `symbolic_params.json` | Tuned thresholds and timing (cost consideration) |

## Steps 5–9: deep learning (audio only)

Three models, all trained on MELD **train** (7,301 clips after the same 4-emotion, 1 to 10 s filter), tuned on **dev** (the same 794 clips as `tuning_set.csv`), and run on test audio only once, at the end. Each writes a predictions file that `evaluate.py` picks up automatically.

Extra setup (once), into the same environment:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install transformers
```

The CUDA 12.8 build is needed for the RTX 5070 Ti. TensorFlow is not used, because its last GPU release for native Windows was 2.10.

| Step | Command | What it does | Time |
|---|---|---|---|
| 5 | `python dl_features.py` | Turns train and dev clips into log-mel spectrograms and caches them | ~2 min |
| 6 | `python dl_train.py` | Memorisation check, then 9 CNN runs (3 widths × 3 seeds), picks the width on dev | ~17 min |
| 7 | `python dl_predict.py` | The chosen CNN's single pass over test audio | ~1 min |
| 8 | `python dl_pretrained.py` | wav2vec2-base used as-is + logistic regression, tuned on dev, then test once | ~3 min |
| 9 | `python dl_finetune.py` | wav2vec2-base fine-tuned on train, early-stopped on dev, then test once | ~8 min |
| 10 | `python dl_whisper.py frozen` / `finetune` | The largest model, Whisper large-v3's encoder, frozen and fine-tuned | ~4 min / ~30 min |
| 4 | `python evaluate.py` | Re-run to add the deep learning rows to every output | seconds |

### `dl_features.py` (step 5)

- **`load_split(split)`**: the manifest rows for one split, keeping only anger, joy, neutral and sadness and clips 1 to 10 s long (the same filter as `prepare_data.py`). Adds the label number `y` (anger 0, joy 1, neutral 2, sadness 3) and the full audio path.
- **`log_mel(path)`**: loads a clip at 16 kHz, keeps the first 8 s (padding shorter clips with silence at the end), and turns it into a 64-band log-mel spectrogram: 25 ms windows, 10 ms apart, in decibels. A fixed decibel reference is used, so loud and quiet clips stay different. Result: a 64 × 801 grid.
- **`build(df)`**: runs `log_mel` on every clip of a table and stacks the results into one array of shape (clips, 1, 64, 801).
- **`main()`**: first checks that no test clip is in train or dev (by full path, because MELD restarts its dialogue numbers in every split) and that the dev clips match `tuning_set.csv`. Then it builds both splits, computes the mean and spread of each mel band **on train only**, standardises train and dev with those numbers, and saves them as `data/features/{train,dev}.npy` (float16), with an index CSV for each and `norm_stats.npz`.

### `dl_train.py` (step 6)

- **`AudioCNN(w)`**: the network. Three blocks of [3 × 3 convolution → batch normalisation → ReLU → 2 × 2 max-pooling] with w, 2w and 4w filters, then an average over the whole grid, dropout 0.3, a 64-unit dense layer, dropout 0.3, and a final layer with 4 outputs (one raw score per emotion).
- **`count_params(model)`**: the number of trainable numbers in the network (27,940 for w = 16).
- **`set_seed(seed)`**: fixes every source of randomness, so a run can be repeated exactly.
- **`load_cache(name)`**: loads the cached spectrograms and labels for a split straight onto the GPU.
- **`class_weights(y)`**: N / (4 × count of each emotion), so mistakes on rare emotions cost more in the loss: anger 1.85, joy 1.20, neutral 0.44, sadness 2.90.
- **`evaluate(model, X, y, weights)`**: the weighted loss, macro-F1 and accuracy on a whole split, with dropout switched off.
- **`overfit_check(train, weights)`**: a bug test. A working network should be able to memorise 64 training clips; it trains on just those for 500 steps and stops the script if it gets fewer than 95% right.
- **`train_run(w, seed, ...)`**: one training run. Adam (learning rate 0.001, weight decay 0.0001), batches of 32 shuffled every epoch, class-weighted cross-entropy, up to 40 epochs. After every epoch it scores dev; it keeps the checkpoint with the best dev macro-F1 and stops after 8 epochs without improvement. Saves `dl_runs/w{w}_s{seed}/history.csv` and `best.pt`.
- **`choose(tuning)`**: the selection rule. The width with the highest mean dev macro-F1 over its 3 seeds wins, with anything within 0.005 counted as a tie that goes to the smaller width; then that width's best seed.
- **`plot_tuning(tuning)`**, **`plot_curve(choice)`**: draw `dl_tuning.png` (mean ± sd per width) and `training_curve.png` (losses and dev macro-F1 per epoch for the chosen run).
- **`main()`**: runs the check, the 9 runs, the choice and both plots, and writes `dl_tuning.csv` and `dl_choice.json`.

### `dl_predict.py` (step 7)

- **`features(paths, stats)`**: spectrograms for test clips, standardised with the **train** numbers.
- **`predict(model, X)`**: the probability of each emotion for each clip.
- **`main()`**: loads the chosen checkpoint, times the 200 eval clips (feature extraction and model separately), writes `dl_predictions.csv`, then scores all 1,983 filtered test clips into `dl_full_test.json`.

### `dl_pretrained.py` (step 8)

- **`load_wave(path)`**: the first 8 s of a clip, not padded.
- **`embed(paths, extractor, model)`**: runs each clip through wav2vec2-base (pretrained by Facebook AI on unlabelled English speech, never trained on emotions) and averages its last layer over time: 768 numbers per clip.
- **`main()`**: embeds train and dev, standardises the 768 numbers with train statistics, trains a logistic regression with balanced class weights for each C in {0.01, 0.1, 1}, keeps the C with the best dev macro-F1, then reads test once: `pretrained_predictions.csv` and `pretrained_full_test.json`.

### `dl_finetune.py` (step 9)

- **`length_groups(waves, rng)`**: sorts clips by length and cuts them into groups of 8, so the clips in a group are about the same length and need almost no padding. During training the order of the groups is shuffled every epoch.
- **`batches(waves, groups, extractor)`**: one group at a time, zero-padded to the longest clip in the group.
- **`predict(model, waves, extractor)`**, **`scores(truth, pred)`**: probabilities in the original clip order, then macro-F1 and accuracy.
- **`main()`**: wav2vec2-base with a new classification layer on top. Its first block (the part reading the raw waveform) stays frozen. Epoch 1 trains only the two new layers (learning rate 0.001, wav2vec2 frozen); from epoch 2 wav2vec2's layers are unfrozen at 0.00001. Class-weighted cross-entropy, no augmentation, up to 6 epochs, stopping after 2 without dev improvement and keeping the best epoch. Then it reads test once: `finetuned_predictions.csv` and `finetuned_full_test.json`.

**Fine-tuning took four attempts.** Attempts 1 to 3 never learned: training loss stayed at about 1.38, the level of guessing evenly among four emotions, and the model predicted mostly neutral.

| Attempt | Change | Best dev macro-F1 | Test macro-F1 (1,983 clips) |
|---|---|---|---|
| 1 | One learning rate (0.00003) for everything, random groups of 8 | 0.199 | 0.204 |
| 2 | New layers at 0.001 | 0.235 | 0.237 |
| 3 | New layers first (wav2vec2 frozen for epoch 1), then wav2vec2 at 0.00001 | 0.301 | 0.303 |
| 4 | As attempt 3, but each group holds clips of similar length | **0.483** | **0.440** |

The cause was padding. In a random group, a typical 2–3 s clip sat next to an 8 s clip and was padded to 64–80% silence; on training clips, that changed what wav2vec2 made of a clip (similarity to the same clip processed alone fell to 0.30–0.87). Attempts 1 and 2 only changed learning rates. Attempt 3's first epoch, with wav2vec2 frozen, still did worse than the frozen model of step 8, which processes one clip at a time and so never pads; that pointed to the padding. Each attempt was changed only on training and dev evidence, and the final model is the one with the best dev score. Earlier attempts are kept as `dl_runs/finetune_attempt{1,2,3}/` and `outputs/finetuned_attempt{1,2,3}_*`.

### `dl_whisper.py` (step 10, the largest model)

The encoder of OpenAI's Whisper large-v3 (635M parameters), trained to transcribe speech from millions of hours of web audio and never on emotions. Run `python dl_whisper.py frozen` (encoder as-is + logistic regression) and `python dl_whisper.py finetune` (up to 10 epochs, an hour or more).

- **`load_encoder()`**: loads Whisper large-v3 and keeps only its encoder. Whisper reads 30 s windows; every MELD clip here is at most 10 s, so the window is cut to 10 s by keeping the first 500 of the encoder's 1,500 position entries.
- **`real_frames(wave)`**, **`masked_mean(hidden, n_frames)`**: the encoder gives 50 frames per second of audio. Clips are padded with silence to 10 s, and the summary averages only the frames of real audio, so padding cannot dilute short clips (the problem behind fine-tuning attempts 1 to 3).
- **`WhisperEmotion`**: the encoder plus the same two new layers as the other fine-tuned models (a 256-unit projection, then 4 outputs).
- **`batches(...)`**: groups of 16 clips as 10 s log-mel spectrograms (Whisper's own input format), with each clip's number of real frames. 16 was the fastest per clip that fits: about 12.4 GB of the 16 GB GPU (24 overflowed into system memory).
- **`embed(...)`**, **`predict(...)`**: one 1,280-number summary per clip (frozen mode), or class probabilities (fine-tuned mode).
- **`run_frozen(...)`**: same recipe as step 8: logistic regression with balanced class weights, C chosen on dev, then test once.
- **`run_finetune(...)`**: same recipe as step 9: epoch 1 trains only the new layers (0.001), then the encoder is unfrozen at 0.00001; its two convolution layers stay frozen; class-weighted loss; up to 10 epochs, stopping after 3 without dev improvement. To fit 16 GB it computes in bfloat16 (16-bit numbers) and uses gradient checkpointing. Each epoch's row is saved to `history.csv` as it finishes. The weights themselves are loaded in 32-bit: the checkpoint is stored in 16-bit, and training 16-bit weights gave a NaN loss.

**What happened:** frozen, Whisper is the best frozen model (test macro-F1 0.464 on 1,983 clips). Fine-tuned, it overfit: once the encoder was unfrozen in epoch 2, training loss fell from 1.17 to 0.59 by epoch 4 while dev macro-F1 slipped (0.521 at epoch 1, then 0.512, 0.515, 0.503), so early stopping kept epoch 1 (test 0.476). With 630M trainable weights and 7,301 training clips, the largest model did not beat fine-tuned WavLM-large (0.518).

### New outputs

| File | Use |
|---|---|
| `dl_tuning.csv`, `dl_tuning.png`, `dl_choice.json` | The 9 CNN runs and which one was chosen |
| `training_curve.png` | Loss and dev macro-F1 per epoch for the chosen CNN |
| `dl_predictions.csv`, `dl_full_test.json` | CNN predictions on the 200 eval clips; scores on all 1,983 test clips and timing |
| `pretrained_*.csv/json`, `finetuned_*.csv/json` | The same for the two wav2vec2 models |

## Progress report outline

1. **Task and motivation:** input (a short spoken utterance), output (emotion label), intended use (e.g. flagging frustrated callers in support lines), why it is hard (natural, overlapping, laugh-track speech).
2. **Data:** MELD (Poria et al., 2019), *Friends* dialogue, 16 kHz audio from `ajyy/MELD_audio`; label mapping; eval set size and balance; tuning on dev.
3. **Metric:** macro-F1 and why; accuracy as secondary; bootstrap CIs.
4. **Approaches so far:** human protocol; acoustic rules; lexicon rules.
5. **Preliminary results:** the table, kappa, confusion matrices.
6. **Initial comparison:** 3 to 5 sentences on what the numbers and examples show.
7. **Next steps:** deep learning (audio CNN or wav2vec2), LLM prompting, and the three considerations you plan to cover (suggested: fairness, explainability, cost).

## Citation

Poria, S., Hazarika, D., Majumder, N., Naik, G., Cambria, E., and Mihalcea, R. (2019). MELD: A Multimodal Multi-Party Dataset for Emotion Recognition in Conversations. ACL.
