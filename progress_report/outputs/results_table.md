| Approach                           |   N |   Macro-F1 | 95% CI       |   Accuracy |
|:-----------------------------------|----:|-----------:|:-------------|-----------:|
| Majority class (always 'neutral')  | 200 |      0.100 | [0.08, 0.12] |      0.250 |
| Human annotator A                  |  11 |      0.733 | [0.33, 0.93] |      0.727 |
| Symbolic: acoustic rules           | 200 |      0.305 | [0.24, 0.36] |      0.315 |
| Symbolic: lexicon rules            | 200 |      0.317 | [0.25, 0.38] |      0.370 |
| Deep learning: audio CNN           | 200 |      0.280 | [0.22, 0.34] |      0.310 |
| Deep learning: wav2vec2 frozen     | 200 |      0.319 | [0.26, 0.38] |      0.325 |
| Deep learning: wav2vec2 fine-tuned | 200 |      0.271 | [0.21, 0.33] |      0.300 |

- Label set: emotion4 (anger, joy, neutral, sadness). Eval set: 200 MELD test clips, class-balanced, identical for every approach.
- CI = 95% bootstrap interval for macro-F1 (2,000 resamples).
