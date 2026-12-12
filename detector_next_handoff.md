# Next Detector Experiments on Vast.ai

## Context & Diagnosis from RF-DETR Large

The RF-DETR Large run on Vast.ai did **not** reliably beat RF-DETR Small:
- Large `human` reached `0.5176` mAP vs. best Small's `0.5185` (tie). Large `human_finish`'s `0.5328` was a single peak epoch inside ±0.03–0.04 epoch-to-epoch swings (e.g., Large `human`: `0.508 → 0.464 → 0.518 → 0.514 → 0.476`).
- 7-class COCO mAP on the 133 validation pages is heavily distorted by rare classes: `printed` (4 boxes, AP swings `0.13–0.33`), `graph` (4 boxes, AP swings `0.69–0.87`), and `image` (8 boxes) make up 3/7 (43%) of headline mAP.
- **`Handwritten AP` stayed flat at `0.545–0.566` across every model and stage**, and tight IoU 0.75 matches stayed below Small (`1,327` vs. `1,402`). Neither parameter count (33.9M vs. 31.8M) nor the small resolution bump (`640 → 704 px`) nor silver boxes moved handwriting detection.
- Downstream evaluation in `README.md` already shows what drives page CER: on matched validation lines, TrOCR CER on detected vs. ground-truth crops is nearly identical (`0.1119` vs. `0.1102`), whereas **page CER jumps to `0.1849`** (TrOCR A) / `0.1763` (TrOCR M) because of **214 missed lines and 201 extra predictions**. Therefore, **line recall and clean line separation** (avoiding misses, merges, and splits) matter far more than chasing 7-class mAP or tight IoU 0.75 edges.

## Ordered Plan (Target Budget: $4–$8 on 1× RTX 5090 @ ~$0.55/hr)

All tuning and model selection strictly use the pinned v2.2 split (`1,197` train / `133` val pages from `data/splits/train_val.csv`). **Do not touch the 382-page v3.0 test set.**

### Step 1 — Fix Measurement, Selection & Failure Breakdown First (Free)

Before launching new training runs:
1. **Replace 7-class mAP as the selection metric:**
   - Select checkpoints using **`handwritten_AP`** (or a composite of `handwritten_AP` + `handwritten_coverage` at matched false-positive rate), and compute **page-bootstrap 95% confidence intervals** over the 133 validation pages for `handwritten_AP`, `handwritten_coverage`, and `unmatched_predictions` so a ±0.01 swing is never mistaken for a real gain.
   - Track reliable non-handwritten AP (`formula`, `table`, `annotation` — skipping tiny 4–8 box classes in selection) as a regression guard.
   - Confirm every winning detector candidate with **end-to-end 133-page TrOCR CER** (using the fixed TrOCR checkpoint and reading order in `src/pipeline.py`, comparing paired page-bootstrap CIs against RF-DETR Small refined: `0.1849` with TrOCR A / `0.1763` with TrOCR M).
2. **Categorize Small's 214 misses and 201 extras (`results/cv/rf-small-refined_failures.png`):**
   - Break failures down by source (`dictation`, `archive`, `school`, `university`) into:
     - completely missed lines (no overlapping prediction),
     - merged or split lines (1-to-many / many-to-1 IoU overlaps),
     - wrong class (e.g., handwritten line predicted as `formula` or `annotation`),
     - box-edge / IoU-cutoff misses (overlaps at IoU `0.25–0.50` but fails `0.50`).
   - Also run a quick zero-training threshold sweep (`0.40, 0.45, 0.50, 0.55, 0.60`) and mild vertical crop-padding check on existing Small/Large predictions to see how much page CER is just threshold calibration or tight-edge clipping.

### Step 2 — Add EMA Weights to the RF-DETR Trainer (~$0.40 Control Run)

The official RF-DETR recipe evaluates an **Exponential Moving Average (EMA)** copy of the weights, whereas `scripts/train_large_detector.py` and `src/detectors.py` currently evaluate raw weights (causing ±0.03–0.04 epoch swings). Ultralytics already uses EMA in `src/detectors.py:409`.

1. Implement a clean `ModelEMA` wrapper for the Transformers RF-DETR trainer:
   - Update after every optimizer step with warmup ramp `d = decay * (1 - exp(-updates / 200))` (`decay = 0.999`).
   - Run validation after each epoch on the **EMA weights**, and save both raw + EMA state in resumable `epoch-*.pt` checkpoints and publish EMA weights to `best/`.
2. Run a **640 px RF-DETR Small + EMA control** on the 1,197 human training pages (same `rf_backbone_lr=1.5e-4` recipe that worked for Small, ~24 epochs, BF16, effective batch 8).
   - Goal: verify smooth epoch curves and establish the clean EMA baseline at 640 px (~15–20 min on a 5090, ~$0.20).

### Step 3 — High-Resolution Sweep on RF-DETR Small + EMA (~$1.50–$2.50)

This is the main hypothesis for handwritten lines: squeezing ~2500 px tall pages into `640×640` or `704×704` leaves thin lines ~8–10 px tall.

- Verified from `Roboflow/rf-detr-small` config: `patch_size=16`, `num_windows=2` → valid input sizes are multiples of `32` (cleanly `64`). Positional embeddings interpolate automatically via `AutoImageProcessor(..., size={'height': S, 'width': S})`.
- Make `--size` configurable in the trainer and sweep **human-only training (1,197 pages)** with EMA:
  1. **`896 × 896`** (`--batch-size 4`, effective batch 8)
  2. **`1024 × 1024`** (`--batch-size 2`, effective batch 8)
  3. **`1280 × 1280`** (`--batch-size 1` or `2`, effective batch 8; enable gradient checkpointing on backbone if needed for 32 GB VRAM)
- Run a quick smoke test at each resolution first (`smoke --size <S> --batch-size <B>`) to verify VRAM and BF16 stability.
- **Keep human-only data first** (silver boxes are 20–30% taller than human boxes and hurt tight localization in earlier runs). Only test a `75:25 mixed → human_finish` follow-up if high-res human training shows clear headroom.
- **Multi-seed check:** Once the best resolution is identified, run **2 additional seeds (`43, 44`)** of that resolution (and `640 + EMA` if close) and compare paired page-bootstrap CIs on `handwritten_AP`, `handwritten_coverage`, `unmatched_predictions`, and **133-page TrOCR page CER**.

### Step 4 — If High-Res RF-DETR Small Still Plateaus (~$1.50–$3.00)

Only proceed here if Step 3 does not clearly beat refined RF-DETR Small (`handwritten_AP 0.5543`, `coverage 89.7%`, `page CER 0.1849` A / `0.1763` M):

1. **Option 4A (First Choice) — High-Res Letterboxed `YOLO26-Medium` / `YOLO26-Large` at `imgsz=1280`:**
   - Why before D-FINE-X: in `results/cv/benchmark/comparison.md`, even 50 minutes of `YOLO26 Small` at 640 px on M3 Pro **already beat refined RF-DETR Small on handwritten line coverage (`90.1%` vs. `89.7%`)**.
   - Unlike RF-DETR (which stretches portrait pages into squares), Ultralytics YOLO natively uses **letterboxing** (preserving portrait aspect ratio), built-in EMA, multi-scale/mosaic augmentation, and trains very fast at `1280 px` on a 5090 (~30–60 min).
   - Enable mild scale/color augmentation (no horizontal flip or 90° rotation) and evaluate on the exact same 133 validation pages + TrOCR page CER.
2. **Option 4B (Domain-Pretrained Detector) — `PaddlePaddle/PP-DocLayoutV3_safetensors` or `PP-DocLayoutV2_safetensors`:**
   - Both are ungated and **natively supported in `transformers 5.20.2`** (`pp_doclayout_v3` / `pp_doclayout_v2` via `AutoModelForObjectDetection`).
   - Unlike COCO/Objects365 models, they are pretrained specifically on document layouts (text lines, formulas, tables, figures), which transfers far better to RUKOPYS on 1,197 pages.
3. **Option 4C (Only if 4A/4B also plateau):**
   - **Specialized 2-detector split:** train a dedicated high-res `handwritten`-only line detector (no competition from 6 rare classes in loss/queries) and keep RF-DETR Small for the other 6 classes; or
   - **`ustc-community/dfine-xlarge-obj2coco`** (original fallback from `detector_vast_handoff.md`, noting D-FINE Small trailed RF-DETR Small `0.279` vs `0.425` at 640 px, so only test it at higher resolution if tried).

## Vast.ai Setup & Discipline

Rent one on-demand **RTX 5090 (32 GB)** on a verified host (CUDA 13.0 compatible driver, ≥ 8 CPU threads, 50–60 GB disk, ≤ $0.65/hr). Run inside `tmux`:

```bash
cd /workspace
git clone https://github.com/intersect1on/pandemonium-rukopys.git
cd pandemonium-rukopys
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
export HF_HOME="$PWD/.cache/huggingface"
uv sync --locked --no-dev --python 3.13
uv run --locked python scripts/sync_rukopys.py --detector-train
```

- Always run a short `smoke` check before each new resolution or architecture (verifies VRAM, BF16 stability, gradient update, EMA update, and checkpoint save/reload).
- Enforce per-run `--deadline` caps tied to the recorded `RENT_STARTED` timestamp so nothing runs past budget.
- Decision gate to adopt a new detector: must improve **133-page TrOCR CER** (paired page-bootstrap 95% CI excluding 0, or clear reduction in missed + extra lines without regressing reliable non-HW classes).
- Before destroying the instance, archive all `comparison.json`, `training.json`, `train.log`, `best/` checkpoints, and page-eval outputs, download and verify `tar -tzf` locally, then **destroy the instance immediately** in the Vast.ai dashboard.
