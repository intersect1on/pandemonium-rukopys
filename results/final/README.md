# Final test results

Three systems on the 382 pages of the v3.0 test set. The configuration was chosen on validation and frozen before any test scoring. All systems use the same text normalization, and lines are joined with spaces.

Page CER, lower is better. Brackets show 95% intervals from resampling pages.

| System | All | Archive | Dictation | School | University |
| --- | ---: | ---: | ---: | ---: | ---: |
| RF-DETR Small 640 (score 0.55) + TrOCR A | 0.2408 [0.220-0.262] | 0.2579 | 0.1856 | 0.2461 | 0.3696 |
| RF-DETR Small 1536 (score 0.35) + TrOCR M | 0.1784 [0.159-0.198] | 0.1634 | **0.1215** | 0.2261 | 0.2961 |
| **RF-DETR Small 1536 (score 0.35) + Qwen3.5-4B** | **0.1578** [0.139-0.178] | **0.1443** | 0.1228 | **0.1836** | **0.2345** |

Paired differences on the same pages:

| Comparison | Difference | 95% interval | Pages better / worse / tied |
| --- | ---: | --- | --- |
| 1536 + Qwen vs 640 + TrOCR A | -0.0829 | -0.0970 to -0.0707 | 283 / 87 / 12 |
| 1536 + TrOCR M vs 640 + TrOCR A | -0.0624 | -0.0743 to -0.0518 | 277 / 96 / 9 |
| 1536 + Qwen vs 1536 + TrOCR M | -0.0205 | -0.0270 to -0.0145 | 239 / 112 / 31 |

## Annotated lines

The same test set without the detector: 6,612 lines cropped from the human boxes.

| Reader | CER | WER | Archive | Dictation | School | University |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TrOCR A | 0.1273 [0.115-0.142] | 0.3538 | 0.1319 | 0.0800 | 0.1939 | 0.2014 |
| **Qwen3.5-4B** | **0.0911** [0.080-0.104] | **0.2111** | **0.0793** | **0.0725** | **0.1400** | **0.1109** |

Source columns are CER. The paired difference in CER is -0.0362 (95% interval -0.0434 to -0.0293).

## Notes

- On validation the same three systems had page CER 0.1849, 0.1342 and 0.1067. All of them score worse on test.
- The step from 640 + TrOCR A to 1536 + TrOCR M changes the detector, the score cutoff and the recognizer together, so it does not show how much each one adds. The last comparison changes only the recognizer.
- Page CER includes missed, extra and misordered lines. It covers handwriting only and is not a Kaggle score.

`metrics.json` has all scores and `decision.json` the frozen configuration. The CSV files have the predicted and reference text. They come from `scripts/final_eval.py`.
