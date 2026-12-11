# Text model results (2026-12-11 15:58)

Base model: `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`. Test = 163 sentences from the 20 benchmark places, never used for training or for any choice. Epochs and thresholds were chosen by 4-fold cross-validation over the 465 sentences of the training places (whole places held out). Fine-tuning adds 0 place-swap ABOUT pairs (a sentence that names its place, asked about another place of the same kind: not about it). Training uses label smoothing 0.1 and averages the weights of every epoch from epoch 2 on; epochs and thresholds are taken from the middle of the best region of the cross-validation scores, not a single peak.

| Method | ABOUT accuracy | ABOUT 'not this place' F1 | Features, given the right place: P / R / F1 | End to end: P / R / F1 |
|---|---|---|---|---|
| Keyword rules (baseline) | 0.63 | 0.27 | 0.87 / 0.76 / **0.81** | 0.66 / 0.58 / **0.62** |
| Zero-shot NLI | 0.34 | 0.16 | 0.32 / 0.85 / **0.47** | 0.30 / 0.60 / **0.40** |
| Fine-tuned NLI (6 epochs) | 0.77 | 0.51 | 0.89 / 0.86 / **0.87** | 0.83 / 0.68 / **0.75** |

Cross-validation (training places, out-of-fold): keyword 0.67, zero-shot 0.36, fine-tuned 0.76 (end-to-end F1).

Deployed: **fine-tuned** (chosen on validation).

## Per feature (fine-tuned, test, given the right place)

| Feature | present F1 (support) | absent F1 (support) |
|---|---|---|
| ENTRANCE | 0.92 (32) | 0.57 (2) |
| STAIRS | 1.00 (1) | no examples |
| RAMP | 0.88 (7) | no examples |
| LIFT | 1.00 (6) | 1.00 (1) |
| HANDRAIL | no examples | no examples |
| TOILET | 0.60 (5) | no examples |
| PARKING | 0.94 (9) | no examples |
| OBSTRUCTION | no examples | no examples |
| INSIDE | 0.57 (5) | no examples |
| SEATING | 1.00 (4) | no examples |

Support = number of test labels. Features with few or no examples cannot be judged from this test set.
