# RF-DETR Large on Vast.ai

## Why Large

RF-DETR Large is the next detector candidate for the seven RUKOPYS region types. Its native 704-pixel input gives thin handwritten lines more pixels than our Small run at 640. Large also has a four-layer decoder. Compared with Medium at 576 pixels, Large is the more direct test of higher resolution. Its pretrained parameter count is about 33.9M, so the change in spatial resolution and decoder matters more than the parameter count. The pinned Transformers checkpoint is `Roboflow/rf-detr-large@f62f7dd5252b61097cbace33886045816dadbde9`. COCO ranks Large above Medium and Small. RUKOPYS validation will decide whether that transfers. [Model and configuration](https://huggingface.co/Roboflow/rf-detr-large) · [RF-DETR benchmarks](https://rfdetr.roboflow.com/latest/learn/benchmarks/)

## Data and fine-tuning

The cloud sync fetches 1,330 v2.2 human images and the 1,050 v3.0 silver images listed in the reviewed manifest, about 4.6 GiB of images. Training uses the existing 1,197 human train pages and the separate 133 human validation pages. The silver pool has 350 pages per source. The trainer uses original full-page boxes and labels for all seven classes. TrOCR crops and the v3.0 test images are outside this workflow.

| Stage | Initialization | Training data | Head / peak backbone LR | Epochs | Patience |
| --- | --- | --- | --- | --- | --- |
| `human` | COCO-pretrained Large with a new seven-class head | All 1,197 human train pages each epoch | 1e-4 / 5e-5 | 8–24 | 5 |
| `mixed` | Best `human` | Six human and two silver pages per eight-page optimizer update, 1,200 exposures per epoch | 3e-5 / 1.5e-5 | 4–8 | 3 |
| `human_finish` | Best `mixed` | All 1,197 human train pages each epoch | 1.5e-5 / 7.5e-6 | 3–8 | 3 |

The 75:25 stage sees the full reviewed pool by epoch four. Human pages keep the experiment anchored to the target annotation conventions, and the final stage gives the mixed model another pass on human boxes. The Large human stage provides a candidate even if the mixed branch loses. The later stages use additional optimizer steps, so this sequence measures the resulting checkpoints and cannot isolate the effect of silver alone.

Each stage uses fresh AdamW, weight decay 1e-4, 0.8 layer-wise backbone LR decay, clipping at 0.1, seed 42 and a cosine schedule with a 10% floor. Warmup is 100, 45 and 30 updates respectively. Use CUDA BF16, microbatch 4 and effective batch 8. Training applies mild brightness and contrast jitter on 60% of pages and light blur on 10%. Those transforms preserve the box coordinates and reading direction. Validation runs unaugmented after each complete epoch. Early stopping tracks a cumulative mAP gain of 0.002 after each stage's minimum epoch count. Each stage saves its best inference export and resumable epoch state.

## Rent and launch

Use one on-demand **RTX 5090 (32 GB)** on a verified host with a recent PyTorch template, a driver compatible with the lockfile's CUDA 13.0 runtime, about 8 CPU threads and 50–60 GB disk. An RTX 4090 is a fallback if the 5090 offer is poor. Budget **up to $15 for the detector**, leaving up to $35 of the shared $50 for VLM work. Filter for at most **$1/hour including storage**. Allow ten paid hours for setup and training, two for recovery and copying outputs, and at most $3 for transfer or residual storage. Verify all rates on the offer and track actual charges in the dashboard. Use the recorded rental start to set the deadline. The trainer's deadline stops training. Vast billing ends through the instance controls after you copy the files. [Blackwell templates](https://docs.vast.ai/rtx-5-series) · [Vast pricing](https://docs.vast.ai/guides/instances/pricing) · [Instance controls](https://docs.vast.ai/guides/instances/manage-instances)

Before renting, record the Unix timestamp with `date +%s`. After connecting, clone the branch with both detector commits. An optional read-only Hugging Face token can be exported as `HF_TOKEN` in the instance shell for the downloads.

```bash
cd /workspace
git clone https://github.com/intersect1on/pandemonium-rukopys.git
cd pandemonium-rukopys
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
export HF_HOME="$PWD/.cache/huggingface"
uv sync --locked --no-dev --python 3.13
nvidia-smi
uv run --locked python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name()); print(torch.ones(1, device="cuda")); print("BF16:", torch.cuda.is_bf16_supported())'
uv run --locked python scripts/sync_rukopys.py --detector-train
uv run --locked python -u scripts/train_large_detector.py smoke --batch-size 4
```

The smoke test uses both image sources, updates weights, runs eight validation pages and reloads a checkpoint. If CUDA is out of memory, run the smoke test and the full job with `--batch-size 2` (effective batch remains eight). If the smoke test reveals a BF16 numerical or kernel error, retry it with `--fp32` and use that setting for training too. Keep batch size, precision and worker count consistent when resuming. The Mac smoke test passed in FP32 on MPS. The rented GPU's CUDA/BF16 path needs its own smoke check.

Run in a persistent SSH session such as `tmux`. Paste the recorded rental start at the prompt. The timeout uses the original deadline on every resume. A partially completed epoch can be repeated from the last saved epoch.

```bash
read -r -p 'Rental start Unix timestamp: ' RENT_STARTED
DETECTOR_DEADLINE=$((RENT_STARTED + 10 * 3600))
DETECTOR_SECONDS=$((DETECTOR_DEADLINE - $(date +%s)))
mkdir -p models/rf-large
set -o pipefail
if (( DETECTOR_SECONDS > 0 )); then
  timeout --signal=TERM --kill-after=30s "${DETECTOR_SECONDS}s" \
    uv run --locked python -u scripts/train_large_detector.py train \
    --deadline "$DETECTOR_DEADLINE" --batch-size 4 2>&1 | tee -a models/rf-large/train.log
fi
```

## Evaluation and files

The trainer prints a table and saves `models/rf-large/comparison.json`. If the time cap interrupts the process, regenerate the table from saved epochs with:

```bash
uv run --locked python scripts/train_large_detector.py report
```

Compare Large with the saved Small result on the same 133 pages. Use mAP, handwritten AP, tight matches at IoU 0.75 and unmatched predictions at the shared threshold. For the pipeline decision, compare the leading detector and Small with the same TrOCR checkpoint, reading order and decoding. Then evaluate the frozen baseline and final pipeline on v3.0 test.

If none of the Large stages yields a substantial validation improvement over Small, try D-FINE-X Objects365→COCO next. [Pretrained checkpoint](https://huggingface.co/ustc-community/dfine-xlarge-obj2coco)

From Git, review:

- `scripts/train_large_detector.py` for the recipe, checkpointing and comparison.
- `src/detectors.py` and `scripts/sync_rukopys.py` for pretrained loading and selective downloads.
- `scripts/train_silver_detector.py` and `results/cv/rf-small-mixed/comparison.json` from the preceding commit for shared helpers and the Small reference.
- `data/splits/train_val.csv`, `data/splits/silver_pool.csv`, `pyproject.toml` and `uv.lock` for the pinned data and environment. A clean checkout can download everything needed for this detector from public sources.

Copy back the comparison, log and every completed stage's `training.json` and `best/` directory. For a finished run:

```bash
tar -czf /workspace/rf-large-results.tar.gz -C models/rf-large \
  comparison.json train.log human/{training.json,best} \
  mixed/{training.json,best} human_finish/{training.json,best}
```

If capped early, include only the saved stages. Keep `epoch-*.pt` as well if you expect to resume on another instance. Download and verify the archive, then destroy the instance in the Vast dashboard to end storage charges.
