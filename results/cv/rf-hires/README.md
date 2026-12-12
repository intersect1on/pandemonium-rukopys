# RF-DETR Small at higher input resolution

These runs were trained on an RTX 5090 (Vast) with `scripts/run_hires_sweep.sh` and `scripts/train_hires_detector.py`.

The recipe uses EMA weights (decay 0.993, ramp 100) and selects the checkpoint by EMA handwritten AP, with early stopping (patience 6, min 8 and max 24 epochs). Effective batch is 8, in BF16.

Weights are not tracked. They are in `models/rf-hires/<run>/best` on the training machine.

Page CER comes from `scripts/detector_diagnostics.py`, with full reports in `results/cv/diagnostics_cloud/`. It is measured on the 133 human validation pages with TrOCR M, class-wise NMS 0.5 and no padding. The Δ column is paired against refined Small at 0.55 (0.1767), with 95% page bootstrap CIs.

| size | seed | EMA HW AP | CER @0.55 | CER @0.35 | Δ @0.35 |
|---|---|---|---|---|---|
| refined Small 640 | – | 0.553 | 0.1767 | 0.1633 | −0.013 [−0.022, −0.003] |
| 640 | 42 | 0.560 | 0.1720 | 0.1605 | −0.016 [−0.031, −0.002] |
| 896 | 42 | 0.577 | 0.1665 | 0.1481 | −0.029 [−0.043, −0.015] |
| 1024 | 42 | 0.576 | 0.1589 | 0.1451 | −0.032 [−0.048, −0.017] |
| 1280 | 42 | 0.576 | 0.1452 | 0.1398 | −0.037 [−0.052, −0.023] |
| 1280 | 43 | 0.575 | 0.1522 | 0.1425 | −0.034 [−0.050, −0.021] |
| 1280 | 44 | 0.572 | 0.1834 | 0.1524 | −0.024 [−0.037, −0.013] |
| 1536 | 42 | 0.573 | 0.1445 | 0.1342 | −0.043 [−0.063, −0.026] |
| 1536 | 43 | 0.581 | 0.1493 | 0.1408 | −0.036 [−0.053, −0.021] |
| 1536 | 44 | 0.575 | 0.1429 | 0.1389 | −0.038 [−0.054, −0.023] |

## Takeaways

- **Resolution helps page CER much more than AP shows.** Handwritten AP plateaus at 896 and above, but CER keeps falling up to 1536.
- **1536 is the best and most stable size.** The mean CER over three seeds is 0.138 at threshold 0.35, against 0.145 at 1280.
- **1280 seed 44 is poorly calibrated.** It misses many lines at 0.55 and only recovers at lower thresholds.
- **Use a score threshold of 0.35 to 0.50, not 0.55.**
- **Crop padding does not help.** 5% is neutral and 10% is slightly worse; see `results/cv/diagnostics/`.
- **Large did not help.** RF-DETR Large (earlier runs) was worse than Small on page CER.
- **TrOCR A shows the same ordering.**
