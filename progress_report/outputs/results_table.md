| Approach                                   |   N |   Macro-F1 | 95% CI       |   Accuracy |
|:-------------------------------------------|----:|-----------:|:-------------|-----------:|
| Majority class (always 'neutral')          | 200 |      0.100 | [0.08, 0.12] |      0.250 |
| Human annotator A                          | 100 |      0.544 | [0.44, 0.64] |      0.550 |
| Symbolic: acoustic rules                   | 200 |      0.305 | [0.24, 0.37] |      0.315 |
| Symbolic: lexicon rules                    | 200 |      0.317 | [0.25, 0.38] |      0.370 |
| Deep learning: audio CNN                   | 200 |      0.280 | [0.22, 0.34] |      0.310 |
| Deep learning: wav2vec2 frozen             | 200 |      0.319 | [0.26, 0.38] |      0.325 |
| Deep learning: wav2vec2 fine-tuned         | 200 |      0.427 | [0.36, 0.49] |      0.445 |
| Deep learning: WavLM-large frozen          | 200 |      0.464 | [0.40, 0.53] |      0.470 |
| Deep learning: WavLM-large fine-tuned      | 200 |      0.478 | [0.40, 0.54] |      0.485 |
| Deep learning: Whisper-large-v3 frozen     | 200 |      0.482 | [0.41, 0.55] |      0.485 |
| Deep learning: Whisper-large-v3 fine-tuned | 200 |      0.557 | [0.48, 0.61] |      0.560 |
| Deep learning: WavLM + Whisper combined    | 200 |      0.512 | [0.44, 0.58] |      0.515 |
| LLM: Llama 3.1 8B on Whisper transcripts   | 200 |      0.444 | [0.37, 0.51] |      0.460 |

- Label set: emotion4 (anger, joy, neutral, sadness). Eval set: 200 MELD test clips, class-balanced, identical for every approach.
- CI = 95% bootstrap interval for macro-F1 (2,000 resamples).
