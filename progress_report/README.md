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

**WavLM-large took two attempts** (`python dl_finetune.py wavlm-large`).

| Attempt | Change | Why | Best dev macro-F1 (epoch) | Test macro-F1 | Training time |
|---|---|---|---|---|---|
| 1 | wav2vec2's attempt 4 recipe: up to 6 epochs, stop after 2 without dev improvement | | 0.544 (6) | 0.518 | 26 min |
| 2 | Up to 15 epochs, stop after 3 without improvement | Attempt 1's best epoch was the last one allowed, so the epoch cap ended it, not early stopping; dev had also dipped once (epoch 4) before rising again | **0.562** (7) | 0.512 | 41 min |

Attempt 2 is kept because its dev score is higher (its epochs 1–6 repeat attempt 1 exactly: same seed and data order). Its test score is 0.006 lower, well inside the noise of a 1,983-clip test set; going back to attempt 1 for that reason would be choosing a model by its test score. After epoch 7, dev fell for 3 epochs while training loss kept falling (0.94 to 0.78), so WavLM-large also starts to overfit. The longer training also made it lean towards neutral: on the full test set its accuracy rose (0.573 to 0.591) while macro-F1 dipped, and on the 200 balanced eval clips its macro-F1 fell from 0.544 to 0.478. Attempt 1: `dl_runs/finetune_wavlm-large_attempt1/`, `outputs/finetuned_wavlm-large_attempt1_*`. The run folder also saves the kept epoch's dev probabilities and the test probabilities (`dev_probs.npy`, `test_probs.npy`) for step 11, and `python dl_finetune.py wavlm-large 212` repeats the recipe with another seed (`_seed212` in the names).

### `dl_whisper.py` (step 10, the largest model)

The encoder of OpenAI's Whisper large-v3 (635M parameters), trained to transcribe speech from millions of hours of web audio and never on emotions. Run `python dl_whisper.py frozen` (encoder as-is + logistic regression) and `python dl_whisper.py finetune` (up to 10 epochs, about 20 minutes).

- **`load_encoder()`**: loads Whisper large-v3 and keeps only its encoder. Whisper reads 30 s windows; every MELD clip here is at most 10 s, so the window is cut to 10 s by keeping the first 500 of the encoder's 1,500 position entries.
- **`real_frames(wave)`**, **`masked_mean(hidden, n_frames)`**: the encoder gives 50 frames per second of audio. Clips are padded with silence to 10 s, and the summary averages only the frames of real audio, so padding cannot dilute short clips (the problem behind fine-tuning attempts 1 to 3).
- **`WhisperEmotion`**: the encoder plus the same two new layers as the other fine-tuned models (a 256-unit projection, then 4 outputs).
- **`batches(...)`**: groups of 16 clips as 10 s log-mel spectrograms (Whisper's own input format), with each clip's number of real frames. 16 was the fastest per clip that fits: about 12.4 GB of the 16 GB GPU (24 overflowed into system memory).
- **`embed(...)`**, **`predict(...)`**: one 1,280-number summary per clip (frozen mode), or class probabilities (fine-tuned mode).
- **`run_frozen(...)`**: same recipe as step 8: logistic regression with balanced class weights, C chosen on dev, then test once.
- **`run_finetune(...)`**: same recipe as step 9: epoch 1 trains only the new layers (0.001), then the top 8 of the encoder's 32 layers are unfrozen at 0.00001 (its convolution layers and lower 24 layers stay frozen); class-weighted loss; up to 10 epochs, stopping after 3 without dev improvement. To fit 16 GB it computes in bfloat16 (16-bit numbers) and uses gradient checkpointing. Each epoch's row is saved to `history.csv` as it finishes. The weights themselves are loaded in 32-bit: the checkpoint is stored in 16-bit, and training 16-bit weights gave a NaN loss. `python dl_whisper.py finetune 212` repeats the recipe with another seed.
- **`spec_augment(...)`**: attempt 3 only (`SPEC_AUGMENT = True`): in each training spectrogram, 2 frequency bands of up to 15 of the 128 mel bins and 2 stretches of up to 10% of the clip's real length are set to 0.

**Frozen**, Whisper is the best frozen model (test macro-F1 0.464 on 1,983 clips). **Fine-tuning took three attempts:**

| Attempt | Change | Why | Best dev macro-F1 (epoch) | Test macro-F1 | Training time |
|---|---|---|---|---|---|
| 1 | All 32 encoder layers fine-tuned (step 9's recipe) | | 0.521 (1) | 0.476 | 29 min |
| 2 | Only the top 8 layers fine-tuned (158M trainable weights instead of 630M) | Attempt 1 overfit: once the encoder was unfrozen, training loss fell from 1.17 to 0.59 while dev never beat epoch 1, when only the new layers trained. Fewer trainable weights leave less room to memorise 7,301 clips | **0.552** (3) | **0.522** | 18 min |
| 3 | As attempt 2, plus SpecAugment | Attempt 2 still overfit: training loss fell to 0.19 by epoch 6 while dev peaked at epoch 3. Blanking random parts of each training spectrogram means no epoch shows the model exactly the same clip twice | 0.552 (3) | 0.518 | 17 min |

Attempt 3 slowed the overfitting (training loss 0.67 at epoch 6 instead of 0.19) but tied attempt 2 on dev (0.5516 against 0.5517), so attempt 2 is kept and SpecAugment is switched off in the script. Earlier attempts: `dl_runs/finetune_whisper-large-v3_attempt{1,3}/`, `outputs/finetuned_whisper-large-v3_attempt{1,3}_*`.

### `dl_ensemble.py` (step 11, combining the two best models)

WavLM-large and Whisper were pretrained in very different ways (WavLM by predicting hidden parts of unlabelled speech, Whisper by transcribing labelled speech), so they may make different mistakes. Run `python dl_ensemble.py` after both are fine-tuned.

- **`probs(key, split)`**: the kept attempt's probabilities for dev or test, from `dev_probs.npy` / `test_probs.npy` in its run folder, or recomputed from `best.pt` (`recompute(...)`) for runs that did not save them.
- **`run_dirs(key)`**: the kept run of a model plus its extra-seed runs (`dl_runs/..._seedN`), or only the kept run with `python dl_ensemble.py single`.
- **`main()`**: tries w = 0, 0.1, ..., 1 in w × WavLM + (1 − w) × Whisper on dev (w = 0 or 1 means one model alone), keeps the best dev macro-F1, then reads test once: `ensemble_full_test.json`, `ensemble_predictions.csv` (the 200 eval clips) and `ensemble_tuning.csv`.

**Extra seeds.** The kept recipe of each model was run again with other random seeds (`python dl_whisper.py finetune 212`, `213`; `python dl_finetune.py wavlm-large 212`):

| Run | Best dev macro-F1 (epoch) | Test macro-F1 |
|---|---|---|
| Whisper, seed 211 (kept attempt 2) | 0.552 (3) | 0.522 |
| Whisper, seed 212 | 0.551 (4) | 0.503 |
| Whisper, seed 213 | 0.551 (3) | 0.516 |
| WavLM-large, seed 211 (kept attempt 2) | 0.562 (7) | 0.512 |
| WavLM-large, seed 212 | 0.562 (7) | 0.518 |

The dev scores barely move, but the test scores of the same recipe spread over 0.02, so a single run's test score is only accurate to about ±0.01–0.02.

**Combining took two attempts.**

| Attempt | Change | Why | Best dev macro-F1 (w) | Test macro-F1 |
|---|---|---|---|---|
| 1 | One run of each model, weight chosen on dev | The two models agreed on only 66% of dev clips, so their mistakes differ | 0.590 (0.5) | 0.545 |
| 2 | Each model first averaged over its seed runs (WavLM 2, Whisper 3) | One run depends on its random seed (table above); averaging evens that out | **0.604** (0.6) | 0.539 |

Attempt 2 is kept because its dev score is higher. As with WavLM's attempt 2, its test score is slightly lower (0.006, within the noise above), and going back for that reason would be choosing by test. Attempt 1: `outputs/ensemble_attempt1_*`.

### `make_figures.py` (step 12, every figure)

Run last: `python make_figures.py`. It reads only files the other steps wrote (no audio, no GPU) and writes PNGs into `figures/`:

| Figure | What it shows |
|---|---|
| `training_curves/<run>.png` | Loss and dev macro-F1 per epoch for every training run (CNN runs and every fine-tuning attempt); the grey band marks epochs that trained only the new layers |
| `finetuning_attempts.png` | Dev macro-F1 per epoch for every fine-tuning attempt, one panel per model; the large dot is the epoch kept |
| `cnn_tuning.png`, `frozen_tuning.png` | The dev choices: CNN width (mean ± sd of 3 seeds) and the logistic-regression C of each frozen model |
| `results_full_test.png` | Macro-F1 of every approach on all 1,983 test clips |
| `results_eval_set.png` | Macro-F1 with 95% bootstrap intervals on the 200 balanced eval clips (from `results_table.md`) |
| `per_class_f1_full_test.png` | F1 for each emotion and approach on all test clips |
| `confusion_matrices/*.png` | One confusion matrix per approach (counts and row %): human on the clips labelled, the rules on all test clips and on the eval clips, each deep learning model on the eval clips |
| `size_vs_score.png`, `training_time.png` | Parameters and training time against test macro-F1 |
| `label_distribution.png` | The mix of emotions in each split and in the eval set |

### New outputs

| File | Use |
|---|---|
| `dl_tuning.csv`, `dl_tuning.png`, `dl_choice.json` | The 9 CNN runs and which one was chosen |
| `training_curve.png` | Loss and dev macro-F1 per epoch for the chosen CNN |
| `dl_predictions.csv`, `dl_full_test.json` | CNN predictions on the 200 eval clips; scores on all 1,983 test clips and timing |
| `pretrained_*.csv/json`, `finetuned_*.csv/json` | The same for the frozen and fine-tuned models (`_wavlm-large`, `_whisper-large-v3` in the name for the larger ones; `_attemptN` for attempts that were not kept) |
| `ensemble_*.csv/json` | The combined WavLM + Whisper model |
| `figures/` | Every figure (see `make_figures.py`) |

## Steps 13–14: LLM approach (words written from the audio, then a local LLM)

An LLM reads text, not sound. To keep the whole project audio only, the text is written by Whisper large-v3 from each clip's audio, on this computer. **MELD's own transcript is never shown to the LLM.** (The lexicon rules in `symbolic.py` do read MELD's transcript, so say so in the report.) Nothing is trained: only the prompt changes between attempts. Prompts are compared on dev (the same 794 clips), the best one is run on test once, and the 200 eval clips are picked out of that run by clip id, as for the other approaches.

Extra setup (once). Ollama is a program that runs LLMs on this computer: it starts itself after the install and listens on this computer only, so nothing is sent over the internet. `llama3.1:8b` is Meta's Llama 3.1 with 8 billion parameters (4.9 GB download, runs on the GPU).

```bash
winget install -e --id Ollama.Ollama
ollama pull llama3.1:8b
```

| Step | Command | What it does | Time |
|---|---|---|---|
| 13 | `python llm_transcribe.py dev` | Whisper large-v3 writes down the 794 dev clips | 2.5 min |
| 13 | `python llm_transcribe.py examples` | The same for 12 random train clips (3 per emotion), shown to the LLM in prompt 3 | 30 s |
| 14 | `python llm_prompt.py tune` | Runs the 3 prompts on dev, writes the comparison | 1.5 min |
| 13 | `python llm_transcribe.py test` | Writes down the 1,983 test clips (first test audio read of this approach) | 4.5 min |
| 14 | `python llm_prompt.py test` | Runs the prompt with the best dev macro-F1 on test, once | 1.5 min |
| 4, 12 | `python evaluate.py`, `python make_figures.py` | Add the LLM to the table and the figures | seconds |

### `llm_transcribe.py` (step 13)

- **`load_model()`**: Whisper large-v3 with its decoder (step 10 used only the encoder), in 16-bit numbers to halve the memory.
- **`transcribe(paths, processor, model)`**: 16 clips at a time: each is loaded with librosa, turned into a log-mel spectrogram padded with silence to Whisper's 30 s window, and the decoder writes the English text (at most 128 tokens).
- **`pick_examples(per_class=3)`**: 3 random train clips per emotion (seed 211), for the few-shot prompt. They are random, not hand-picked.
- **`words(text)`**, **`word_errors(reference, heard)`**: word error rate of Whisper's text against MELD's transcript, the only use of MELD's text in this approach. `words` keeps lower-case letters and digits, so "Don't!" becomes "dont". `word_errors` is the fewest word insertions, deletions and swaps that turn one list into the other.
- **`main()`**: transcribes one split and writes `transcripts_<split>.csv` (clip id and Whisper's text, with no MELD text in it) and `transcripts_<split>.json` (word error rate, empty transcripts, time). Whisper's word error rate against MELD's text is 0.233 on dev and 0.265 on test, and no clip came out empty.

### `llm_prompt.py` (step 14)

- **`URL`, `MODEL`, `OPTIONS`**: where Ollama listens (`127.0.0.1`, not the name `localhost`, which made every request wait 2 s on this machine), the model, and `temperature` 0 (always take the most likely word, so a prompt gives the same answer each time), `seed` 211, and at most 8 tokens (pieces of words) of reply.
- **`line(text)`**, **`build(attempt, text, examples)`**: the chat messages for one clip: a system message (the task, plus the label meanings from attempt 2), for attempt 3 the 12 examples as earlier question and answer turns, then the clip.
- **`ask(messages)`**: sends the messages to Ollama with `urllib` (no extra package) and returns the reply.
- **`to_label(reply)`**: the first of the four emotion words in the reply, or `None`. A reply with none (the LLM said "Surprise", "Relief" or "pain") is counted as `unparsed` and predicted as `neutral`, the most common class.
- **`load_clips(name)`**: clip id, true emotion and Whisper's text. It never loads MELD's transcript.
- **`few_shot_examples()`**: the 12 train lines, shuffled so the same emotion never comes twice in a row.
- **`classify(...)`**, **`tune()`**, **`final()`**: one prediction per clip; every prompt on dev (`llm_tuning.csv`, plus each attempt's dev predictions); the best dev prompt on test (`llm_full_test.json`, `llm_test_predictions.csv`, and `llm_predictions.csv` for the 200 eval clips).

The prompt of the kept attempt (attempt 3). Attempt 1 is the first paragraph only, attempt 2 adds the four meanings, and attempt 3 adds the examples:

```
system:  You label the emotion of one spoken line from the TV show Friends. You only see
         the words, written down from the audio. Answer with exactly one word: anger,
         joy, neutral or sadness.

         anger: annoyed, irritated, shouting or furious.
         joy: happy, amused, excited or laughing.
         sadness: upset, disappointed, hurt or crying.
         neutral: a plain statement, question or greeting with no strong feeling.
user:    Line: "<example 1>"          assistant: <its MELD label>
         ... (12 examples) ...
user:    Line: "<this clip's Whisper text>"
         Emotion:
```

The 12 examples (random train clips and their MELD labels): neutral "I mean, all week long, everywhere I look, there's you."; sadness "I can't seem to say goodbye."; joy "Would you look at her? She's so peaceful."; joy "I... Do you think he'll ever forgive me? I-Of course he will. But, Chandler, the most important thing is that you forgive yourself."; sadness "It was embarrassing. The kids made fun of me."; anger "Look, okay, does this look like a garbage can to you? No."; anger "And last year, is that why you sent us to that medieval times restaurant?"; neutral "How would you feel about taking out my assistant, Tag? I'll pay."; neutral "Hey, so was he excited about the tickets?"; joy "Do not take a nap on this stoop, or you could wake up with your shoes gone."; anger "He's coming. Be cool, be cool, be cool."; sadness "Oh. You, uh, you want to hear a freakish coincidence? Guess who's doing laundry there, too?". Some labels are not clear from the words alone, which is true of MELD in general.

**Prompting took three attempts**, all decided before any test result existed:

| Attempt | Change | Why | Dev macro-F1 | Off-label replies on dev | Test macro-F1 |
|---|---|---|---|---|---|
| 1 | The task and the four labels only (zero-shot) | The simplest prompt, as a floor | 0.503 | 12 | not run |
| 2 | Plus one line saying what each label means | 12 of attempt 1's 794 dev replies were not one of the four labels (for example "Relief" or "pain"), and a bare label name says little about how it is used | 0.512 | 4 | not run |
| 3 | Plus 12 example lines from train with their labels | Shows the LLM how MELD uses the four labels, the usual next step after saying what they mean | **0.541** | 4 | **0.483** |

Attempt 3 has the best dev macro-F1, so it is the one run on test. Attempts 1 and 2 were never run on test, so no test score was used to choose between them. Their dev predictions are in `outputs/llm_dev_attempt{1,2}_predictions.csv`.

**Results.** All 1,983 test clips: macro-F1 0.483, accuracy 0.557 (F1 per emotion: anger 0.450, joy 0.358, neutral 0.671, sadness 0.452; one off-label reply). That is above every frozen audio model (best: Whisper 0.464) and below fine-tuned WavLM (0.512), fine-tuned Whisper (0.522) and the combined model (0.539). On the 200 eval clips: 0.444 [0.37, 0.51], accuracy 0.460. That interval overlaps the interval of every audio model except the CNN, so with 200 clips no ranking is claimed. The LLM is weakest on joy and relatively better on sadness than fine-tuned Whisper (0.396). Time on the 1,983 test clips: 274 s to transcribe (0.14 s a clip) plus 81 s for the LLM (0.04 s a clip). The LLM sees only the words, so identical words get the same answer whatever the tone: "Hey. Hey." appears twice in dev, once labelled neutral and once joy.

**Reproducibility note (checked Nov 16).** Ollama and the model run on this computer, and the LLM's answers can shift slightly when Ollama is updated. The saved predictions come from the first run, and the Ollama version used then was not written down. A re-run on the 200 eval clips with Ollama 0.40.15 (same prompt and settings, three times) gave 1 different prediction each time: clip_186, "Come on, I'll only use my left hand, huh?" (true label anger), saved as joy and now neutral. Macro-F1 on the 200 clips is 0.4441 instead of 0.4438, so the table value 0.444 still holds. The saved files were not overwritten. If the LLM is run again, write down the Ollama version (`ollama --version`).

### `llm_harness.py` (step 14, second version: follows Lab 8)

Rebuilt on Nov 19 because the first version (`llm_prompt.py`) did not follow Lab 8: it tried prompts on dev only (no training subset, no control version), read answers with a regular expression and turned unreadable answers into neutral, and did not save the responses. `llm_prompt.py` and its outputs are kept as the first version (`outputs/llm_attempt1_*`, `llm_dev_attempt{1,2,3}_predictions.csv`, `llm_tuning.csv`; its test macro-F1 was 0.483).

Run `python llm_transcribe.py train` once (200 train clips, 50 per emotion, seed 211, not the 12 few-shot example clips; 52 s; word error rate 0.263), then:

| Command | What it does | Time |
|---|---|---|
| `python llm_harness.py` | Every prompt in `PROMPTS` on the 200-clip training subset | ~30 s per prompt |
| `python llm_harness.py val v0 v3 v4 v5` | The best few on the 794 dev clips | ~2 min per prompt |
| `python llm_harness.py test v5` | The chosen prompt on test, once | ~5 min |

- **`PROMPTS`**: one template per version, in Lab 8's labelled sections (`<task>`, `<labels>`, `<examples>`, `<line>`), with the change and the hypothesis written above each.
- **`predict(prompt, text)`**: sends one prompt to Ollama with `format` set to a JSON schema that allows only the four labels (temperature 0, seed 211). Anything else is `None` and is written as INVALID, which counts as wrong.
- **`run(version, clips, set_name)`**: prints the exact prompt for the first clip, then saves every response (raw reply, prediction, seconds, prompt tokens) to `outputs/llm_runs/<version>_<set>.jsonl`, whose first line is the setup. If the setup and clips are unchanged it reuses the saved responses.
- **`compare(...)`**: macro-F1, accuracy, invalid answers, seconds per clip, and fixes and breaks against the first version; appends a row per version to `outputs/llm_prompt_log.csv`.
- **`test(version)`**: the single test run: `llm_full_test.json`, `llm_test_predictions.csv`, `llm_predictions.csv` (the 200 eval clips) and `submission/llm_eval.csv` (Lab 3 format, moved to `submission/bonus/`).

**Prompt log** (Ollama 0.40.15, llama3.1:8b; 0 invalid answers in every run):

| Version | Change | Hypothesis | Train macro-F1 / acc. (200) | Dev macro-F1 / acc. (794) |
|---|---|---|---|---|
| v0 | Baseline: task and the four labels (first version's attempt 1) | | 0.503 / 0.505 | 0.528 / 0.587 |
| v1 | Control: labels listed in reverse order | Should not matter; the change is the noise floor | 0.540 / 0.535 (15 fixes, 9 breaks) | – |
| v2 | v0 + a meaning for each label (first version's attempt 2) | Saying what each emotion sounds like in words moves lines away from neutral | 0.448 / 0.470 (neutral 110 of 200) | – |
| v3 | v2 + 12 labelled train examples (first version's attempt 3) | Real examples show how little some emotions show in the words | 0.488 / 0.510 | 0.518 / 0.596 |
| v4 | v0 + "short greetings, thanks and friendly teasing are usually said happily" | v0's largest error group on train: 22 of 50 joy clips called neutral, mostly greetings and thanks | 0.537 / 0.530 | 0.536 / 0.597 |
| v5 | v4 + "a question or disagreement is not anger unless the speaker is clearly annoyed" | v0's second largest group: 14 of 50 neutral clips called anger, mostly questions | **0.556** / 0.555 (24 fixes, 14 breaks) | **0.541** / 0.581 |

The control moved train macro-F1 by 0.037, so only v5 (+0.053) beats the noise floor on train. On dev, v5 is best but only 0.013 above v0. v5 has the best dev score, so it is the one run on test.

**Results (v5).** All 1,983 test clips: macro-F1 0.484, accuracy 0.538 (F1: anger 0.445, joy 0.464, neutral 0.634, sadness 0.395), 0 invalid. Against the first version: joy up from 0.358, sadness down from 0.452, overall the same (0.483). On the 200 eval clips: 0.494 [0.42, 0.56], accuracy 0.495. Time: 0.14 s a clip for the LLM (the JSON schema made it slower than the first version's 0.04 s), plus 0.14 s a clip to transcribe.

### `submission/bonus/` (bonus progress report, Nov 20)

`ml_train.py` (the combined model's training, self-contained: WavLM-large and Whisper fine-tuning with the kept recipes, `combine` for the weight on dev, `curves` for `weights/training_curves.png`), `ml_inference.py` (loads the 5 checkpoints from `weights/` and predicts `sample.flac`; `csv` writes `ml_eval.csv` from the saved test probabilities, macro-F1 0.5393, same as step 11), `llm_harness.py` (copy of the step above), `llm_inference.py` (Whisper transcript + prompt v5 on `sample.flac`), `eval.py` (every number in the report from the five CSVs), `make_diagram.py` (`model_diagram.png`), `progress.docx` / `progress.pdf`. On this computer `weights/<model>_seed<N>` are links to the run folders in `dl_runs/`; the weight files themselves are not copied.

### New outputs (steps 13–14)

| File | Use |
|---|---|
| `transcripts_dev/test/examples.csv`, `.json` | Whisper's text for each clip, and its word error rate and time |
| `llm_tuning.csv`, `llm_dev_attempt{1,2,3}_predictions.csv` | The 3 prompts on dev |
| `llm_predictions.csv`, `llm_full_test.json` | Predictions for the 200 eval clips (read by `evaluate.py`), and scores on all test clips |
| `llm_test_predictions.csv` | The prediction for every test clip, for the lab-format file |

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
