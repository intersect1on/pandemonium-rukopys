# Final test results

Three systems on the 382 pages of the v3.0 test set. The configuration was chosen on validation and frozen before any test scoring. All systems use the same text normalization, and lines are joined with spaces.

## Handwritten page character error rate (CER)

Lower is better. We divide total character edits by total reference characters. Brackets show 95% intervals from resampling pages.

| System | All | Archive | Dictation | School | University |
| --- | ---: | ---: | ---: | ---: | ---: |
| RF-DETR Small 640 (score 0.55) + TrOCR A | 0.2408 [0.220-0.262] | 0.2579 | 0.1856 | 0.2461 | 0.3696 |
| RF-DETR Small 1536 (score 0.35) + TrOCR M | 0.1784 [0.159-0.198] | 0.1634 | **0.1215** | 0.2261 | 0.2961 |
| **RF-DETR Small 1536 (score 0.35) + Qwen3.5-4B** | **0.1578** [0.139-0.178] | **0.1443** | 0.1228 | **0.1836** | **0.2345** |

Paired differences use 2,000 bootstrap samples of the same pages (seed 42).

| Comparison | Difference | 95% interval | Pages better / worse / tied |
| --- | ---: | --- | --- |
| 1536 + Qwen vs 640 + TrOCR A | -0.0829 | -0.0970 to -0.0707 | 283 / 87 / 12 |
| 1536 + TrOCR M vs 640 + TrOCR A | -0.0624 | -0.0743 to -0.0518 | 277 / 96 / 9 |
| 1536 + Qwen vs 1536 + TrOCR M | -0.0205 | -0.0270 to -0.0145 | 239 / 112 / 31 |

The final system made 32,859 character errors, down 34.44% from the baseline’s 50,122. On identical 1536 boxes it beat TrOCR M by 2.05 percentage points. TrOCR M retained a small advantage on dictation. Differences use unrounded rates.

## Annotated lines

The same test set without the detector: 6,612 lines cropped from the human boxes.

| Reader | CER | WER | Archive | Dictation | School | University |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TrOCR A | 0.1273 [0.115-0.142] | 0.3538 | 0.1319 | 0.0800 | 0.1939 | 0.2014 |
| **Qwen3.5-4B** | **0.0911** [0.080-0.104] | **0.2111** | **0.0793** | **0.0725** | **0.1400** | **0.1109** |

Source columns are CER. The paired difference in CER is -0.0362 (95% interval -0.0434 to -0.0293).

## RF-DETR Small on the same pages

| Detector | Raw mAP | Handwriting AP | Type macro-F1 | Line coverage | Missed | Extra | Seconds/page |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 640, cutoff 0.55 | 0.4914 | 0.6672 | 0.8658 | 85.83% | 937 | 501 | 0.091 |
| EMA 1536, cutoff 0.35 | 0.4914 | 0.6988 | 0.8855 | 89.28% | 709 | 749 | 0.919 |

AP uses raw predictions at IoU 0.50–0.95. Type macro-F1 and coverage use one-to-one matches at IoU ≥ 0.50 after class-wise NMS at 0.50 and the stated cutoffs. The 1536 detector matched 228 more of the 6,612 eligible handwriting lines but produced 248 more unmatched handwriting predictions. Timing covers detection on an Apple M3 Pro (MPS).

## Recognition time

| Reader | Boxes | Hardware | Seconds/page | Lines/second |
| --- | --- | --- | ---: | ---: |
| TrOCR A | 640 | RTX 5060 Laptop, 8 GB | 2.3 | 7.2 |
| TrOCR M | 1536 | RTX 5060 Laptop, 8 GB | 2.2 | 7.8 |
| Qwen3.5-4B | 1536 | RTX 4090, 24 GB | 1.8 | 9.8 |

Measured over all 382 test pages, without detection. TrOCR uses beam 4, one page at a time in batches of 16, and its time includes loading the model and cutting crops. Qwen uses greedy decoding in batches of 32 lines across pages, with the model loaded and crops cut beforehand. The readers ran on different GPUs, so these times do not show which one is faster.

## Public benchmarks

On all 8,616 reference regions, we reproduced the [UCU detection metric](https://huggingface.co/UkrainianCatholicUniversity/rukopys-eval/blob/0834890c9e6113dd7cb0c0e27432a9c19a2b9d18/kaggle_metric.py#L572) locally. It matches boxes greedily by descending IoU ≥ 0.50 regardless of class and pools counts across pages (column `ucu_detection_F1`). Our frozen 640 and 1536 detectors scored **0.8699 and 0.8722 F1**. [UCU community results](https://huggingface.co/datasets/UkrainianCatholicUniversity/rukopys-leaderboard-results/tree/0fc87aa074d2213bb53d924ece75deac2605bc7a/community/detection) on the same v3.0 split report 0.9135 for DocLayout-YOLOv10, 0.8786 for D-FINE Egret-X and 0.7565 for RT-DETRv2 Heron-101. Each detector uses its own cutoff.

[Handwritten to Data](https://www.kaggle.com/competitions/handwritten-to-data/overview) had 198 teams. [KavunLM won with 0.92320](https://www.kaggle.com/competitions/handwritten-to-data/leaderboard) on a composite of detection, classification and region and page transcription. We made two late submissions after the competition had ended, so they have no official rank.

| Handwriting reader | Other text | Kaggle score | Detection F1 | Type accuracy | Region CER | Page CER |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| TrOCR M | Qwen3.5-9B | 0.85682 | 0.8722 | 0.9645 | 11.00% | 17.84% |
| **Qwen3.5-4B** | Qwen3.5-9B | **0.87008** | 0.8722 | 0.9645 | 9.52% | 16.08% |

Both use the 1536 detector, and Qwen3.5-9B reads printed text, formulas, tables and annotations. The last four columns come from running the [official metric](https://huggingface.co/UkrainianCatholicUniversity/rukopys-eval/blob/0834890c9e6113dd7cb0c0e27432a9c19a2b9d18/kaggle_metric.py) on the same files, and its total matches Kaggle's. This page CER covers all text types, averages over pages and normalises text differently, so it is not the same as the handwritten page CER above. We chose Qwen3.5-9B on [validation](../vlm/README.md), but ran it on test after the handwriting results were known.

[Submission with Qwen3.5-4B](submission_qwen.csv) · [Submission with TrOCR M](submission_trocr_m.csv)

## Notes

- On validation the same three systems had page CER 0.1849, 0.1342 and 0.1067. All of them score worse on test.
- The step from 640 + TrOCR A to 1536 + TrOCR M changes the detector, the score cutoff and the recognizer together, so it does not show how much each one adds. The last comparison changes only the recognizer.
- Page CER includes missed, extra and misordered lines.

[Recognition metrics](metrics.json) · [Frozen configuration](decision.json) · [Detector scores](../cv/final/test.csv)

`scripts/final_eval.py` produced the recognition CSVs. Recompute the page results from the saved text with `uv run --locked python scripts/page_comparison.py`.
