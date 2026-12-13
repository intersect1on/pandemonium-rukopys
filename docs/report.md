# Reading Ukrainian handwritten pages: technical report

Oleh Hutsuliak and Oleksandr Stadnik. AI course project, Ukrainian Catholic University, December 2026.

## Summary

We built a pipeline that takes a photo of a Ukrainian handwritten page and returns its regions and the handwritten text in reading order. Our research question was whether training a recognizer on its own confident predictions helps it read better. It did not. Three other changes worked: mixing human and automatic labels, giving the detector a larger input image, and replacing TrOCR with a fine-tuned vision-language model.

On the 382 test pages the final system has a character error rate (CER) of **15.78%**, down from 24.08% for our first full pipeline. With a second model for the other text types, it scored **0.87008** on Kaggle in a late submission.

## Task and data

[RUKOPYS](https://huggingface.co/datasets/UkrainianCatholicUniversity/rukopys) has page images from four sources: dictations, archives, school notebooks and university exams. Every region has a box, one of seven types and, for text, a transcript. Besides the human labels there is a large "silver" part that was labelled automatically.

| Use | Data |
| --- | --- |
| Training | 1,197 human pages from v2.2 |
| Validation | 133 human pages from v2.2, split by source with seed 42 |
| Extra training | 1,050 silver pages from v3.0, 350 each from archive, school and university |
| Test | 382 pages from v3.0 |

The silver pages went through a [review](../data/silver.md), and 120 of them are replacements. We also screened them for near-duplicates of validation and test pages. They contain no dictations, which turned out to matter. For the formula, table and printed text models we added 567 more silver pages that went through the duplicate screening but not the review.

We made every model choice on validation and fixed the configuration before scoring anything on test.

## Pipeline

`page -> RF-DETR -> handwritten line crops -> TrOCR or Qwen -> lines sorted top to bottom`

The detector finds all seven region types. Our main comparison uses handwriting only. For the Kaggle score, Qwen3.5-9B also reads printed text, formulas, tables and annotations. Lines are sorted by vertical centre, then by left edge, and joined with spaces.

**Metrics.** CER and WER are character and word edit errors divided by reference length. Line scores use human boxes, so they measure only the recognizer. Page CER uses detected boxes and also counts missed, extra and misordered lines. Brackets show 95% intervals from resampling whole pages.

## Experiments on validation

### 1. Does self-training help?

We started from TrOCR A, trained on human lines, and continued it in four ways for the same 2,800 steps.

| Run | Training lines | Line CER |
| --- | --- | ---: |
| A | human (starting point) | 11.50% |
| B | silver with the supplied transcripts | 12.17% |
| C | silver with A's own confident transcripts | 12.41% |
| H | human again, as a control | 11.31% |
| **M** | human and silver together | **10.46%** |

- **Self-training (C) was worse than A on every source.** The filter kept 8,572 of 14,918 lines, but the model only learned to repeat what it already knew.
- **Silver alone (B) helped on the three sources it contains** and hurt dictation, where CER rose from 7.8% to 11.5%.
- **Mixing in human lines (M) kept the gains without the loss.** The control H shows that extra training steps explain little of this.

We designed M after seeing B and C, so it was not part of the original comparison. [Details](../results/htr/silver-finetune.md)

### 2. Which detector helps reading?

RF-DETR Small won a [comparison of six detectors](../results/cv/benchmark/comparison.md) with equal training time. After that, two ideas did not work:

- **Silver boxes** gave no clear gain over continuing on human pages.
- **RF-DETR Large** had a higher mAP (0.531 against 0.510) but missed more lines, and page CER with TrOCR M rose from 17.64% to 19.35%.

The second result surprised us. mAP averages seven classes equally, and some of them have only four to eight validation regions. Handwriting is most of the text but only one seventh of the score. After this we selected detectors by handwriting AP and checked page CER.

Input size had a much bigger effect. At 640 pixels, thin lines on a large page are only a few pixels tall. With TrOCR M and score cutoff 0.35:

| Input size | 640 | 896 | 1024 | 1280 | 1536 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Page CER, seed 42 | 16.05% | 14.81% | 14.51% | 13.98% | **13.42%** |

We repeated the 1536 run with two more seeds. The average of the three is 13.80%, so 13.42% is slightly lucky. Lowering the cutoff from 0.55 to 0.35 also helped, and padding the crops did not. [Details](../results/cv/rf-hires/README.md)

### 3. Does a vision-language model read better?

We fine-tuned Qwen3.5-4B with LoRA, first on human and silver lines, then on human lines only.

| Reader | Line CER | Line WER |
| --- | ---: | ---: |
| TrOCR M | 10.46% | 29.67% |
| Qwen3.5-4B, no fine-tuning | 33.40% | 62.06% |
| **Qwen3.5-4B, fine-tuned** | **7.25%** | **19.13%** |

One likely reason is that TrOCR squeezes every line into a square image, while Qwen keeps its shape. We did not test this separately. With the 1536 detector, page CER on validation was 10.67% for Qwen and 13.42% for TrOCR M, so we chose Qwen.

We also trained Qwen3.5-9B and Qwen3-VL-8B on formulas, tables, printed text and annotations. Their overall CER on 332 validation crops was about 33%, with no clear winner. There were only 10 tables and 3 printed regions, so this comparison is weak. We used Qwen3.5-9B for the Kaggle score because it led on our selection score. [Details](../results/vlm/README.md)

## Final test results

| System | Page CER | Archive | Dictation | School | University |
| --- | ---: | ---: | ---: | ---: | ---: |
| 640 + TrOCR A | 24.08% [22.0-26.2] | 25.79% | 18.56% | 24.61% | 36.96% |
| 1536 + TrOCR M | 17.84% [15.9-19.8] | 16.34% | **12.15%** | 22.61% | 29.61% |
| **1536 + Qwen** | **15.78%** [13.9-17.8] | **14.43%** | 12.28% | **18.36%** | **23.45%** |

- The final system makes 8.3 points fewer errors than the first one (95% interval 7.1-9.7). That is about a third fewer character errors.
- With the same boxes, Qwen beats TrOCR M by 2.1 points (1.5-2.7). On dictation they are about equal.
- The first row uses score cutoff 0.55 and the other two 0.35. Between the first two rows the detector, cutoff and recognizer all change, so we cannot say how much each one added.

On the 6,612 annotated lines, Qwen has CER 9.11% and WER 21.11%, against 12.73% and 35.38% for TrOCR A.

| Detector | mAP | Handwriting AP | Type macro-F1 | Line coverage | Missed | Extra |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Small 640 | 0.4914 | 0.6672 | 0.8658 | 85.83% | 937 | 501 |
| Small 1536 | 0.4914 | 0.6988 | 0.8855 | 89.28% | 709 | 749 |

Both detectors have the same mAP, yet the larger input finds 228 more lines. It also returns 248 more extra ones.

### Kaggle score

The [Handwritten to Data](https://www.kaggle.com/competitions/handwritten-to-data) competition scores all region types together: detection F1 (15%), type accuracy (5%), region CER (30%) and page CER (50%). It had already ended, so these are late submissions without an official rank.

| Handwriting reader | Other text | Kaggle score | Detection F1 | Type accuracy | Region CER | Page CER |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| TrOCR M | Qwen3.5-9B | 0.85682 | 0.8722 | 0.9645 | 11.00% | 17.84% |
| **Qwen3.5-4B** | Qwen3.5-9B | **0.87008** | 0.8722 | 0.9645 | 9.52% | 16.08% |

The winning score was 0.92320. Reading the other text types matters a lot: with their text left empty, the second system would score 0.759 by the official metric. Detection holds the score back too, because the text of a missed region is lost for every reader.

This page CER covers all text and averages over pages, so it differs from the handwriting table above. We ran Qwen3.5-9B on test after seeing the handwriting results, but we had chosen it on validation.

### Speed

| Step | Hardware | Seconds per page |
| --- | --- | ---: |
| Detection, 640 | Apple M3 Pro | 0.09 |
| Detection, 1536 | Apple M3 Pro | 0.92 |
| TrOCR M | RTX 5060 Laptop, 8 GB | 2.2 |
| Qwen3.5-4B | RTX 4090, 24 GB | 1.8 |

These come from different machines, so they should not be added up or compared directly. The TrOCR time includes loading the model and cutting crops. The Qwen time does not, and it reads 32 lines at once.

## Errors and limitations

- **Test is harder than validation.** All three systems lose 4 to 6 points. The final detector misses 10.7% of test lines against 8.2% on validation, and lines are also harder to read.
- **Dictations repeat the same text.** Training and validation dictations are copies of one 2024 dictation, so a model can partly remember it. The test set has other texts. Page CER of the final system on dictations rose from 7.16% to 12.28%.
- **Reading order is simple.** On skewed or crowded pages, correctly read lines can end up in the wrong place, and page CER counts that as errors.
- **University and school pages remain the weakest**, at 23.45% and 18.36%.
- **Validation was used many times** for choosing models and cutoffs, so validation scores are a bit optimistic.
- **Single seeds.** Only the two largest detector sizes were trained with three seeds.
- Qwen can produce fluent text that is not on the page. A person should check the output before using it.
- The demo reads handwriting only. Qwen3.5-9B was used for the Kaggle submissions, not in the demo.

## What changed from the proposal

- **The answer is negative.** Filtered self-training did not help, and the final reader does not use it.
- **The filter was simpler.** We used confidence and basic text checks, with no consistency check or lower weight for automatic labels.
- **Added:** high-resolution detection, the Qwen models and run M.
- **Not done:** skew and blur augmentation, and retraining on all 1,330 human pages.

## Reproducing the results

`uv run --locked python scripts/page_comparison.py` recomputes the page CER table from saved predictions, without a GPU. Commands for the detector and the demo are in the [README](../README.md), and all test tables are in [results/final](../results/final/README.md).

## References

1. Li et al. [TrOCR: Transformer-based Optical Character Recognition with Pre-trained Models](https://arxiv.org/abs/2109.10282), 2021.
2. Carion et al. [End-to-End Object Detection with Transformers](https://arxiv.org/abs/2005.12872), 2020.
3. Ukrainian Catholic University. [RUKOPYS dataset](https://huggingface.co/datasets/UkrainianCatholicUniversity/rukopys), 2026. CC BY 4.0.
4. Models we started from: [RF-DETR Small](https://huggingface.co/Roboflow/rf-detr-small), [TrOCR for Ukrainian handwriting](https://huggingface.co/cyrillic-trocr/trocr-ukrainian-handwritten), [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B).
