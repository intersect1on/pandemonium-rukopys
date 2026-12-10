# RF-DETR Small silver-label experiments

All continuations started from the best supervised Small checkpoint. The mixed runs and human-only control used 300 AdamW updates per epoch with the same learning rate, sampling seed and early-stopping rule. The silver-only run used 263 updates per epoch. All checkpoints were scored on the same 133 human validation pages.

| Training data | Best epoch | mAP | AP50 | Handwritten AP | Coverage | Tight matches | Unmatched |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original supervised | — | 0.5105 | 0.7310 | 0.5543 | 89.7% | 1,402 | 201 |
| Silver only | 3 | 0.4448 | 0.7048 | 0.4779 | 91.2% | 1,178 | 271 |
| 75% human / 25% silver | 1 | 0.5180 | **0.7460** | 0.5615 | 88.5% | 1,381 | 154 |
| 50% human / 50% silver | 1 | 0.4988 | 0.7156 | 0.5448 | 89.7% | 1,347 | 186 |
| Human-only continuation | 2 | **0.5185** | 0.7316 | **0.5660** | 88.4% | 1,396 | 151 |

Coverage and unmatched predictions use a score cutoff of 0.55, class-wise NMS at IoU 0.50 and one-to-one matching against eligible handwritten lines at IoU 0.50. Tight matches use IoU 0.75.

The 75:25 mix improved AP50, and the human-only control reached similar mAP. The one-seed runs show no clear overall benefit from silver box labels. The original Small checkpoint remains the pipeline reference. This comparison ends at validation detection metrics.

[Evaluation JSON](comparison.json) · [Run notebook](../../../notebooks/10_rf_small_silver.ipynb)
