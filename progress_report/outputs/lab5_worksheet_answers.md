# Lab 5 worksheet answers

**Name:** Tanay Enzo Narang
**Description:** Predict a speaker's emotion (anger, joy, neutral, sadness) from short MELD speech clips, using audio only.

**Q1(a)** Macro-F1. MELD is about half neutral, so accuracy rewards guessing neutral. On my balanced eval set, always guessing neutral gets 25% accuracy but 0.10 macro-F1. My lexicon rules beat the acoustic rules on accuracy (0.370 vs 0.315) mostly by predicting neutral and joy and almost never anger or sadness, but macro-F1 shows they're about equal (0.317 vs 0.305). Macro-F1 counts every emotion equally.
**Q1(b)** Accuracy, 95% bootstrap CIs, per-class F1, confusion matrices, a majority-class baseline, and macro-F1 by speaker gender.
**Q1(c)** Fairness, explainability, cost and capacity.

**Q2(a)** From scratch: a CNN with 3 conv blocks (Conv 3×3, BatchNorm, ReLU, MaxPool; 16/32/64 filters), global average pooling, then a small dense layer.
**Q2(b)** 16 kHz audio cut or padded to 8 s, turned into a log-mel spectrogram (64 mels, 25 ms window, 10 ms hop), standardized with training stats. Shape (B, 1, 64, 801).
**Q2(c)** Linear layer with 4 outputs (logits). Class-weighted cross-entropy loss.
**Q2(d)** Not yet.

**Q3(a)** Python, PyTorch, librosa, NumPy, pandas, scikit-learn, matplotlib.
**Q3(b)** CSC211 notes and Lab 4, PyTorch and librosa docs, the MELD paper (Poria et al., 2019) and dataset card.
**Q3(c)** (Enzo circles this after reviewing the code.)
**Q3(d)** Train loss barely falls (1.38 to 1.33, just under the 1.39 of guessing evenly) and dev loss hovers around 1.30 to 1.40 with spikes up to 1.55, lowest at epoch 20 (1.30). No gap opens between them, so the model underfits rather than overfits. Dev macro-F1 is very noisy, swinging between 0.18 and 0.39 from epoch to epoch; best 0.386 at epoch 16, and early stopping ended training at epoch 24.

**Q4(a)** Number of conv filters (base width 16, 32, or 64).
**Q4(b)** MELD's official dialogue-level splits: train (7,301 clips) for training, dev (794) for validation and early stopping. The test split is held out; my 200-clip balanced eval set comes from it.
**Q4(c)** Train each width with 3 seeds and identical settings, early-stopping on val macro-F1. Pick the width with the best mean val macro-F1, breaking ties toward the smaller model. Then score the test set once. Result: width 16 (mean val macro-F1 0.375 ± 0.016). All three widths were within 0.003 of each other (0.375, 0.372, 0.375), smaller than the spread between seeds.
**Q4(d)** Yes.

**Q5** Yes.

## For the poster draft

- Test-set result for the CNN: macro-F1 0.280 [0.22, 0.34], accuracy 0.310, on the 200-clip eval set; macro-F1 0.335 on all 1,983 test clips.
- The CNN did not beat the rules on the 200 eval clips (0.280 vs 0.305 acoustic and 0.317 lexicon), and all three confidence intervals overlap heavily and sit close to the 0.25 of random guessing.

## Things that did not go exactly as planned

- The memorisation check needed 500 steps, not about 100. With dropout on, the network got only 48% of the 64 clips right after 100 steps but 97% after 500. With dropout off it reached 100% by step 200, so the pipeline was not broken.
- The leakage check compares full audio paths, not `clip_id`. MELD restarts its dialogue numbers in every split, so the same `clip_id` (for example `dia0_utt0`) exists in train, dev and test as different clips.
- The chosen CNN's dev score (0.386) was optimistic: it scored 0.335 on all 1,983 test clips and 0.280 on the 200 eval clips. The noisy dev curve means the best epoch was partly a lucky peak.
