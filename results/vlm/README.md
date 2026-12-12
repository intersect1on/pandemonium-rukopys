# Fine-tuned Qwen VLMs

Three Qwen models fine-tuned with LoRA: one reads handwritten lines, the other two are alternatives for formulas, tables, printed text and annotations. All scores are on the v2.2 human validation split (133 pages). The v3.0 test set was not used.

CER is the character error rate and WER is the word error rate, lower is better. Brackets show 95% intervals from resampling pages.

## Handwriting

Cropped lines, 2,076 validation lines:

| Model | CER | WER |
| --- | ---: | ---: |
| TrOCR A | 0.1150 [0.083-0.158] | 0.3153 |
| TrOCR M | 0.1046 [0.075-0.147] | 0.2967 |
| Qwen3.5-4B, not fine-tuned | 0.3340 [0.277-0.396] | 0.6206 |
| Qwen3.5-4B, mixed stage | 0.0754 [0.045-0.131] | 0.1924 |
| **Qwen3.5-4B, human polish** | **0.0725** [0.047-0.116] | **0.1913** |

Full pages, with regions found by RF-DETR Small (`rf-small-refined`, threshold 0.55). Page CER by source:

| Model | All | Archive | Dictation | School | University |
| --- | ---: | ---: | ---: | ---: | ---: |
| TrOCR A | 0.1850 | 0.1631 | 0.1381 | 0.2269 | 0.2709 |
| TrOCR M | 0.1764 | 0.1403 | 0.1393 | 0.2197 | 0.2498 |
| **Qwen3.5-4B** | **0.1544** | **0.1168** | **0.1312** | **0.2014** | **0.1897** |

On the same pages Qwen is 2.2 points better than TrOCR M (95% interval 1.5-2.9). It is better on 84 pages, worse on 36 and tied on 13.

## Formulas, tables, printed text and annotations

Cropped regions, 332 in total. Region counts are in the header.

| Model | Best stage | Selection score | Overall CER | Formula (258) | Annotation (61) | Table (10) | Printed (3) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-9B, not fine-tuned | - | 0.8713 | 1.0289 | 1.0948 | 0.6125 | 0.4336 | 0.0000 |
| Qwen3.5-9B | mixed | **0.3050** | 0.3319 [0.171-0.529] | 0.3496 | 0.3625 | **0.1219** | 0.0286 |
| Qwen3-VL-8B, not fine-tuned | - | 0.7008 | 0.7787 | 0.8162 | 0.6375 | 0.4151 | 0.0000 |
| Qwen3-VL-8B | human polish | 0.3152 | **0.3258** [0.226-0.433] | **0.3338** | **0.3375** | 0.2423 | 0.0000 |

The selection score picks the best epoch. It is the average of the overall CER and the mean CER of the types with at least 10 regions, so that formulas do not decide everything.

There is no clear winner here. Qwen3.5-9B leads on the selection score because of tables, but that is only 10 regions. Qwen3-VL-8B is slightly better overall and on formulas. The intervals overlap a lot.

## Training

1. **Mixed stage:** 3 epochs on human and silver crops, learning rate 1.5e-4.
2. **Human polish:** starts from the best mixed epoch and uses human crops only, learning rate 3e-5. 3 epochs, or 2 for handwriting.

Everything ran on one rented RTX 5090. `scripts/run_vlm_all.sh` runs all three trainings one after another, and `scripts/train_vlm.py` holds the settings.

## Limitations

- The best epoch was picked on this same validation split, so the scores are a bit optimistic.
- Only handwriting was scored on full pages. The other region types were scored on cropped regions only.
- Page CER also includes missed, extra and misordered lines, so it is higher than line CER.

## Files

Each model has its own folder:

- `comparison.json` - scores before training and after each stage
- `mixed/` and `human_polish/` - settings and per-epoch history (`training.json`), and predictions of the best epoch (`val_predictions.csv`)
- `htr-qwen35-4b/page_metrics.json` and `page_predictions.csv` - full-page results

The trained adapters are not in Git because of their size. Ask for the `models/vlm-*` folders. The base Qwen models download from Hugging Face on first run.

To repeat the full-page evaluation (needs a GPU with more than 8 GB of memory):

```bash
uv run --locked python scripts/train_vlm.py eval-pages \
  --model qwen35-4b --task htr \
  --adapter models/vlm-htr-qwen35-4b/human_polish/best \
  --detector-checkpoint models/rf-small-refined/best
```
