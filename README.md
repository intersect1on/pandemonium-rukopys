# Pandemonium Rukopys

Ukrainian handwriting recognition on [RUKOPYS](https://huggingface.co/datasets/UkrainianCatholicUniversity/rukopys), an AI course project at UCU. We studied how automatic labels and page resolution affect the text recovered from a document.

RF-DETR Small finds seven region types. Handwritten boxes are cropped from the original page, read by TrOCR or Qwen and ordered by vertical centre, then left edge. For the Kaggle score, a separate Qwen3.5-9B reads formulas, annotations, tables and print. Images and graphs have no text target.

## Frozen system · v3.0 test

RF-DETR Small EMA (1536 px, seed 42, score ≥ 0.35, class-wise NMS 0.50) + Qwen3.5-4B with the human-polish adapter reached **15.78% handwritten page CER** on 382 pages (95% page-bootstrap interval 13.91–17.76%). On 6,612 annotated lines, CER was **9.11%** and WER **21.11%**. Page CER includes missing, extra and misordered text. The 640 + TrOCR A baseline scored 24.08%. On the same 1536 boxes, TrOCR M scored 17.84%. [Final comparison by source and public benchmarks](results/final/README.md)

With Qwen3.5-9B reading the other text types, the full system scored **0.87008** in an unranked late submission to [Handwritten to Data](https://www.kaggle.com/competitions/handwritten-to-data) on Kaggle. With TrOCR M for handwriting it scored 0.85682. The winning score was 0.92320. [Score breakdown](results/final/README.md#public-benchmarks)

| RF-DETR Small | Raw mAP | Handwriting AP | Type macro-F1 | Line coverage | Missed | Extra |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Refined 640, cutoff 0.55 | 0.4914 | 0.6672 | 0.8658 | 85.83% | 937 | 501 |
| EMA 1536, cutoff 0.35 | 0.4914 | 0.6988 | 0.8855 | 89.28% | 709 | 749 |

[Detector test results](results/cv/final/test.csv). AP uses raw predictions at IoU 0.50–0.95. After NMS and the stated cutoffs, type macro-F1 uses one-to-one box matches at IoU ≥ 0.50. Line coverage uses eligible handwriting. The 1536 system recovered 228 more lines overall and produced 248 more unmatched predictions. Detector time on an Apple M3 Pro rose from 0.09 to 0.92 seconds per page. Reading took 1.8 seconds per page with Qwen on an RTX 4090 and 2.2 with TrOCR M on an RTX 5060 Laptop. [Timing details](results/final/README.md#recognition-time)

## Validation and model selection

We kept the [v2.2 split](data/splits/README.md) fixed at 1,197 training and 133 validation pages. The [reviewed pool](data/silver.md) adds 1,050 v3.0 silver pages. With the 1536 detector, validation page CER was **10.67% for Qwen** and **13.42% for TrOCR M**. We [selected Qwen](results/final/decision.json) before test evaluation. [Detector validation results](results/cv/final/val.csv)

- **Detection.** [Six-model benchmark](results/cv/benchmark/comparison.md), [silver mixtures](results/cv/rf-small-mixed/comparison.md) and [Large diagnostics](results/cv/diagnostics/report.md). Large increased mAP but missed more lines. With TrOCR M at cutoff 0.35, [higher-resolution training](results/cv/rf-hires/README.md) reduced page CER from 16.05% at 640 to 13.42% at 1536 for seed 42. The 1536 three-seed mean was 13.80%.
- **Recognition.** [TrOCR experiments](results/htr/silver-finetune.md) gave annotated-line CER of 11.50% supervised, 12.17% with silver alone, 12.41% with filtered self-training and 10.46% with human replay. Silver alone hurt dictation. [Fine-tuned Qwen3.5-4B](results/vlm/README.md) reached 7.25% on the same lines.

![Validation examples from a dictation and a school diagram](results/cv/final/examples.png)

## Reproduce

Python 3.13 and [uv](https://docs.astral.sh/uv/). Recompute test page CER overall and by source from saved predictions without weights or a GPU. The comparison uses 2,000 paired page resamples to estimate uncertainty in the differences.

```sh
uv sync --locked
uv run --locked python scripts/page_comparison.py
```

[Data setup, attribution and split revisions](data/README.md) · [Technical report](docs/report.md) · [Proposal](docs/proposal/main.tex) · [Training and evaluation notebooks](notebooks/)

### Single-page demo

Download the [RF-DETR Small 1536](https://huggingface.co/St4lex/rukopys-rf-detr-small-1536) detector and either [TrOCR M](https://huggingface.co/St4lex/rukopys-trocr-ukrainian-handwriting) or the [Qwen3.5-4B LoRA](https://huggingface.co/St4lex/rukopys-qwen3.5-4b-handwriting-lora) adapter. The Qwen reader also downloads the [pinned base model](src/vlm.py) on first use.

```sh
uv run --locked hf download St4lex/rukopys-rf-detr-small-1536 --revision ad7003c89b90c5acaab50b6aae07ffb9dc6530c4 --local-dir models/rf-hires/rf-small-1536-seed42/best
uv run --locked hf download St4lex/rukopys-trocr-ukrainian-handwriting --revision 5596a11514aa89f01c29ebd7f33ce8d411aa9ac0 --local-dir models/trocr-uk-silver-human-M
uv run --locked hf download St4lex/rukopys-qwen3.5-4b-handwriting-lora --revision d04b785a4b9c78326b41f31664ca523090aaceb3 --local-dir models/vlm-htr-qwen35-4b/human_polish/best
```

```sh
uv run --locked python main.py page.jpg
uv run --locked python main.py page.jpg --reader trocr
uv run --locked python main.py page.jpg --reader qwen
```

The first command runs detection alone. TrOCR M is the lightweight demo reader. Qwen is the frozen evaluation reader. Each run writes a page image, overlay and ordered JSON to `outputs/<image stem>/`. Readers transcribe handwriting only. Qwen requires substantially more memory than TrOCR. The demo omits the separate Qwen3.5-9B reader used on Kaggle.

### Detector comparison

With both detector checkpoints (including `models/rf-small-refined/best/`) and the pinned dataset available, these commands score each split.

```sh
uv run --locked python scripts/final_detector.py val
uv run --locked python scripts/final_detector.py test
```

The exporter caches raw predictions and ordered boxes in `.cache/final/<split>/` and writes aggregate scores under `results/cv/final/`. The `--export-only` option skips scoring. Small numeric differences across devices can change borderline detections.

## Contribution statement

- **Oleh Hutsuliak:** data audit, silver pool preparation and review, detector benchmarks and local fine-tuning, detector evaluation, demo, poster and slides.
- **Oleksandr Stadnik:** TrOCR and self-training experiments, cloud training of RF-DETR Large and the high-resolution detectors, detector diagnostics, VLM training, recognition evaluation.
- **Shared:** split design, pipeline integration, analysis, writing and presentation.
- **Agreement:** both members agreed to these roles and shared responsibilities.

## AI usage

- **Codex** assisted with detector and demo code, training checks, evaluation, benchmark research, documentation. Luna agents reviewed silver page layouts and sampled transcripts. We checked model outputs against the saved results.
- **Claude** assisted with code for TrOCR, the silver experiments, high-resolution detector training, diagnostics and the final recognition evaluation. It also ran and monitored the cloud training, and drafted result summaries, model cards and the technical report.

We chose the experiments and made the decisions. Checks included split IDs, box overlays, training and checkpoint tests, comparing outputs with annotated crops, recomputing metrics from saved predictions and UCU's published matching rule.
