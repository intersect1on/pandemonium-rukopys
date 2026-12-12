"""Train and evaluate VLMs on RUKOPYS non-handwritten, handwritten, or unified regions.

Supports Vast.ai single-GPU BF16 + PEFT LoRA training with exact resume, deadline capping,
zero-shot baseline evaluation, class-balanced mixed training, human-only polish, and
133-page pipeline evaluation.

    uv run --locked python -u scripts/train_vlm.py smoke --model qwen35-9b --task non_hw
    uv run --locked python -u scripts/train_vlm.py zeroshot --model qwen35-9b --task non_hw
    uv run --locked python -u scripts/train_vlm.py train --model qwen35-9b --task non_hw --deadline <unix_ts>
    uv run --locked python -u scripts/train_vlm.py report --output models/vlm-non_hw-qwen35-9b
"""
import argparse
import gc
import hashlib
import json
import math
import shutil
import sys
import time
from contextlib import nullcontext
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from transformers import get_cosine_with_min_lr_schedule_with_warmup

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from cv import device_for, pages_with_split, subset  # noqa: E402
from htr import REVISION, SILVER_TEST_REVISION, SPLIT_FILE, cer_interval, split_root  # noqa: E402
from pipeline import NMS_IOU, THRESHOLD, detect, page_errors, reference_lines, transcribe_page_vlm  # noqa: E402
from vlm import (  # noqa: E402
    EXTRA_SILVER_MANIFEST,
    MAX_PIXELS_BY_TYPE,
    NON_HW_TYPES,
    VLM_CROP_DIR,
    VLM_MODELS,
    VLMCollator,
    VLMCropDataset,
    drop_overlong_targets,
    load_processor,
    load_vlm,
    predict_crops,
    response_only_loss,
    score_predictions,
)

SEED = 42
POOL_MANIFEST = ROOT / 'data/splits/silver_pool.csv'

TASK_DEFAULTS = {
    'non_hw': dict(
        lora_r=32,
        lora_alpha=64,
        effective_batch=16,
        batch_size=4,
        eval_batch_size=8,
        stages=dict(
            mixed=dict(epochs=3, lr=1.5e-4, warmup_fraction=0.1, weight_decay=0.01),
            human_polish=dict(epochs=3, lr=3e-5, warmup_fraction=0.1, weight_decay=0.01),
        ),
    ),
    'htr': dict(
        lora_r=64,
        lora_alpha=128,
        effective_batch=32,
        batch_size=8,
        eval_batch_size=16,
        stages=dict(
            mixed=dict(epochs=3, lr=1.5e-4, warmup_fraction=0.08, weight_decay=0.01),
            human_polish=dict(epochs=2, lr=3e-5, warmup_fraction=0.1, weight_decay=0.01),
        ),
    ),
    'unified': dict(
        lora_r=64,
        lora_alpha=128,
        effective_batch=32,
        batch_size=4,
        eval_batch_size=8,
        stages=dict(
            mixed=dict(epochs=3, lr=1.5e-4, warmup_fraction=0.08, weight_decay=0.01),
            human_polish=dict(epochs=2, lr=3e-5, warmup_fraction=0.1, weight_decay=0.01),
        ),
    ),
}

# Stage-1 silver caps and human upsampling keep rare table/printed/annotation classes well-represented.
NON_HW_MIXED_HUMAN_MULT = dict(table=5, printed=3, annotation=2, formula=1)
NON_HW_MIXED_SILVER_CAP = dict(table=None, printed=1600, annotation=None, formula=3500)
NON_HW_MIXED_SILVER_MULT = dict(table=2, printed=1, annotation=1, formula=1)
NON_HW_POLISH_HUMAN_MULT = dict(table=4, printed=2, annotation=2, formula=1)


def sha(path):
    path = Path(path)
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        staged.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')
        staged.replace(path)


def read_crop_csv(path):
    return pd.read_csv(path, keep_default_na=False)


def load_task_frames(task, crop_dir, silver_scope):
    """Return `(human_train, silver_train, val_frames_dict)` for `non_hw`, `htr`, or `unified`."""
    crop_dir = Path(crop_dir)
    nh_h_tr = read_crop_csv(crop_dir / 'non_hw_train_human.csv')
    nh_h_va = read_crop_csv(crop_dir / 'non_hw_val_human.csv')
    nh_s_tr = read_crop_csv(crop_dir / 'non_hw_train_silver.csv')
    if silver_scope == 'pool' and 'silver_origin' in nh_s_tr.columns:
        nh_s_tr = nh_s_tr[nh_s_tr['silver_origin'] == 'pool'].reset_index(drop=True)

    htr_h_tr = read_crop_csv(crop_dir / 'htr_train_human.csv')
    htr_h_va = read_crop_csv(crop_dir / 'htr_val_human.csv')
    htr_s_tr = read_crop_csv(crop_dir / 'htr_train_silver.csv')

    if task == 'non_hw':
        return nh_h_tr, nh_s_tr, {'non_hw': nh_h_va}
    if task == 'htr':
        return htr_h_tr, htr_s_tr, {'htr': htr_h_va}
    if task == 'unified':
        h_tr = pd.concat([htr_h_tr, nh_h_tr], ignore_index=True)
        s_tr = pd.concat([htr_s_tr, nh_s_tr], ignore_index=True)
        return h_tr, s_tr, {'htr': htr_h_va, 'non_hw': nh_h_va}
    raise ValueError(f'Unknown task: {task}')


def sample_source_balanced(df, cap, rng):
    """Sample up to `cap` rows balanced across document sources."""
    if cap is None or len(df) <= cap:
        return df.copy()
    groups = [g for _, g in df.groupby('source', sort=True)]
    parts = []
    remaining = cap
    left = list(groups)
    while left and remaining > 0:
        quota = max(1, remaining // len(left))
        nxt = []
        for g in left:
            if len(g) <= quota:
                parts.append(g)
                remaining -= len(g)
            else:
                nxt.append(g)
        if len(nxt) == len(left):
            # All remaining groups exceed quota: sample evenly.
            for idx, g in enumerate(nxt):
                take = quota + (1 if idx < remaining - quota * len(nxt) else 0)
                chosen = rng.choice(len(g), size=take, replace=False)
                parts.append(g.iloc[chosen])
            break
        left = nxt
    return pd.concat(parts, ignore_index=True)


def build_epoch_frame(task, stage, human_df, silver_df, epoch):
    """Build deterministic class-balanced training DataFrame for a given task, stage, and epoch."""
    rng = np.random.default_rng(SEED + 1000 * epoch + (0 if stage == 'mixed' else 500))
    parts = []

    if task in ('non_hw', 'unified'):
        nh_h = human_df[human_df['region_type'].isin(NON_HW_TYPES)]
        mults = NON_HW_MIXED_HUMAN_MULT if stage == 'mixed' else NON_HW_POLISH_HUMAN_MULT
        for rtype, m in mults.items():
            sub = nh_h[nh_h['region_type'] == rtype]
            if len(sub):
                parts.extend([sub] * m)
        if stage == 'mixed':
            nh_s = silver_df[silver_df['region_type'].isin(NON_HW_TYPES)]
            for rtype in NON_HW_TYPES:
                sub = nh_s[nh_s['region_type'] == rtype]
                if not len(sub):
                    continue
                sampled = sample_source_balanced(sub, NON_HW_MIXED_SILVER_CAP[rtype], rng)
                parts.extend([sampled] * NON_HW_MIXED_SILVER_MULT[rtype])

    if task in ('htr', 'unified'):
        hw_h = human_df[human_df['region_type'] == 'handwritten']
        parts.append(hw_h)
        if stage == 'mixed':
            hw_s = silver_df[silver_df['region_type'] == 'handwritten']
            parts.append(hw_s)

    combined = pd.concat(parts, ignore_index=True)
    order = rng.permutation(len(combined))
    return combined.iloc[order].reset_index(drop=True)


def bucket_batches(frame, batch_size, seed):
    """Order rows so each micro-batch holds crops of the same type and similar size, then shuffle batches.

    Mixing a 100-token annotation with a 2,000-token table in one batch wastes most of the compute on
    padding. Sorting by (type, capped pixels, target length) with a random tiebreak and shuffling the
    order of whole micro-batches keeps padding small while the batch sequence stays random.
    """
    rng = np.random.default_rng(seed)
    caps = frame['region_type'].map(MAX_PIXELS_BY_TYPE).fillna(327_680).to_numpy()
    pixels = np.minimum(frame['width'].astype(int).to_numpy() * frame['height'].astype(int).to_numpy(), caps)
    chars = frame['target'].astype(str).str.len().to_numpy()
    order = np.lexsort((rng.random(len(frame)), chars, pixels, frame['region_type'].to_numpy()))
    starts = np.arange(0, len(frame), batch_size)
    batches = [order[i:i + batch_size] for i in starts]
    full = [i for i, b in enumerate(batches) if len(b) == batch_size]
    rest = [i for i, b in enumerate(batches) if len(b) < batch_size]  # short batch stays last, keeping alignment
    shuffled = np.concatenate([batches[i] for i in list(rng.permutation(full)) + rest])
    return frame.iloc[shuffled].reset_index(drop=True)


def evaluate_frame(model, processor, model_key, val_df, crop_dir, batch_size, bf16):
    """Grouped greedy evaluation (by region_type & area for fast batching), preserving row order."""
    work = val_df.copy()
    work['_orig_idx'] = np.arange(len(work))
    work['_area'] = work['width'].astype(int) * work['height'].astype(int)
    grouped_preds = {}
    for rtype, g in work.groupby('region_type', sort=True):
        g_sorted = g.sort_values('_area', ascending=True).reset_index(drop=True)
        # Tables have higher pixel/token budgets, so halve batch size for tables to prevent OOM.
        bs = max(1, batch_size // 2) if rtype == 'table' else batch_size
        print(f'  evaluating {rtype}: {len(g_sorted):,} crops (batch {bs})', flush=True)
        preds = predict_crops(model, processor, model_key, g_sorted, crop_dir, batch_size=bs, bf16=bf16, log_every=200)
        for orig_i, p in zip(g_sorted['_orig_idx'].tolist(), preds):
            grouped_preds[orig_i] = p
    out = val_df.copy()
    out['prediction'] = [grouped_preds[i] for i in range(len(out))]
    metrics = score_predictions(out, pred_col='prediction')
    return metrics, out


def evaluate_task(model, processor, model_key, val_frames, crop_dir, batch_size, bf16):
    """Evaluate all validation splits for a task and compute a single scalar `selection_cer`."""
    all_metrics = {}
    all_preds = {}
    for split_name, df in val_frames.items():
        m, pred_df = evaluate_frame(model, processor, model_key, df, crop_dir, batch_size, bf16)
        all_metrics[split_name] = m
        all_preds[split_name] = pred_df
    if len(all_metrics) == 1:
        sole = next(iter(all_metrics.values()))
        selection_cer = sole['selection_cer']
    else:
        # Unified task balances HTR line CER and non-HW selection CER equally.
        selection_cer = 0.5 * all_metrics['htr']['selection_cer'] + 0.5 * all_metrics['non_hw']['selection_cer']
    return dict(selection_cer=float(selection_cer), splits=all_metrics), all_preds


def save_epoch_checkpoint(epoch_dir, model, optimizer, scheduler, record):
    epoch_dir = Path(epoch_dir)
    epoch_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=epoch_dir.parent) as tmp:
        staging = Path(tmp) / 'staged'
        staging.mkdir()
        model.save_pretrained(staging)
        torch.save(
            dict(
                optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict(),
                record=record,
            ),
            staging / 'trainer_state.pt',
        )
        if epoch_dir.exists():
            shutil.rmtree(epoch_dir)
        staging.replace(epoch_dir)


def publish_best_adapter(best_dir, model, processor, epoch, metrics, preds_by_split):
    best_dir = Path(best_dir)
    best_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=best_dir.parent) as tmp:
        staging = Path(tmp) / 'best'
        staging.mkdir()
        model.save_pretrained(staging)
        processor.save_pretrained(staging)
        write_json(staging / 'epoch.json', dict(epoch=epoch, metrics=metrics))
        for name, df in preds_by_split.items():
            df.to_csv(staging / f'val_predictions_{name}.csv', index=False)
        if best_dir.exists():
            shutil.rmtree(best_dir)
        staging.replace(best_dir)


def train_epoch(model, loader, optimizer, scheduler, effective_batch, epoch, bf16, deadline=None):
    model.train()
    model.config.use_cache = False
    optimizer.zero_grad(set_to_none=True)
    device = next(model.parameters()).device
    accum = max(1, effective_batch // loader.batch_size)
    losses = []
    started = time.monotonic()
    amp = torch.autocast('cuda', dtype=torch.bfloat16) if (bf16 and device.type == 'cuda') else nullcontext()

    for step, batch in enumerate(loader):
        if deadline is not None and time.time() >= deadline:
            return None
        offset = step % accum
        remaining_batches = len(loader) - (step - offset)
        window = min(accum, remaining_batches)
        batch = {k: v.to(device, non_blocking=True) if hasattr(v, 'to') else v for k, v in batch.items()}
        with amp:
            loss = response_only_loss(model, batch)
        if not torch.isfinite(loss):
            raise RuntimeError(f'Non-finite loss at epoch {epoch}, step {step + 1}')
        (loss / window).backward()
        losses.append(loss.detach().float().item())
        if offset + 1 == accum or step + 1 == len(loader):
            torch.nn.utils.clip_grad_norm_(
                (p for p in model.parameters() if p.requires_grad), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
        if step == 0 or (step + 1) % 50 == 0 or step + 1 == len(loader):
            lr_now = scheduler.get_last_lr()[0]
            print(
                f'  epoch {epoch}: {step + 1}/{len(loader)} batches, '
                f'loss {np.mean(losses[-50:]):.4f}, lr {lr_now:.2e}, '
                f'{(time.monotonic() - started) / 60:.2f} min',
                flush=True,
            )
    return float(np.mean(losses))


def run_zeroshot(args, val_frames, device, bf16):
    zs_dir = args.output / 'zeroshot'
    metrics_path = zs_dir / 'metrics.json'
    if metrics_path.is_file() and not args.force:
        print(f'zeroshot: reusing existing {metrics_path}', flush=True)
        return json.loads(metrics_path.read_text())
    print(f'zeroshot: loading {args.model} ({VLM_MODELS[args.model]["id"]})', flush=True)
    started = time.monotonic()
    processor, model = load_vlm(args.model, device=device, bf16=bf16, for_training=False)
    metrics, preds = evaluate_task(model, processor, args.model, val_frames, args.crop_dir, args.eval_batch_size, bf16)
    metrics['minutes'] = (time.monotonic() - started) / 60
    zs_dir.mkdir(parents=True, exist_ok=True)
    write_json(metrics_path, metrics)
    for name, df in preds.items():
        df.to_csv(zs_dir / f'val_predictions_{name}.csv', index=False)
    print(f'zeroshot: selection_cer={metrics["selection_cer"]:.4f} ({metrics["minutes"]:.2f} min)', flush=True)
    del model, processor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return metrics


def train_stage(stage, parent_adapter, frames, args, identity, device, bf16):
    human_df, silver_df, val_frames = frames
    stage_dir = args.output / stage
    stage_dir.mkdir(parents=True, exist_ok=True)
    stage_cfg = TASK_DEFAULTS[args.task]['stages'][stage]
    epochs = args.epochs_override if args.epochs_override else stage_cfg['epochs']
    lr = args.lr_override if args.lr_override else stage_cfg['lr']

    # A finished stage needs no model load or identity re-check (a later stage may run on a newer torch).
    done_path = stage_dir / 'training.json'
    if done_path.is_file() and (stage_dir / 'best').is_dir():
        done = json.loads(done_path.read_text())
        if done.get('status') == 'completed' and len(done.get('history', [])) == epochs:
            print(f'{stage}: already completed (best epoch {done["best_epoch"]}), skipping', flush=True)
            return True

    stage_identity = identity | dict(
        stage=stage,
        epochs=epochs,
        lr=lr,
        weight_decay=stage_cfg['weight_decay'],
        warmup_fraction=stage_cfg['warmup_fraction'],
        parent_adapter=str(parent_adapter) if parent_adapter else None,
        parent_adapter_sha256=sha(Path(parent_adapter) / 'adapter_model.safetensors') if parent_adapter else None,
    )

    epoch_dirs = sorted(p for p in stage_dir.glob('epoch-*') if (p / 'trainer_state.pt').is_file())
    resume_dir = epoch_dirs[-1] if epoch_dirs else None
    init_adapter = resume_dir if resume_dir is not None else parent_adapter

    torch.manual_seed(SEED)
    processor, model = load_vlm(
        args.model,
        adapter=init_adapter,
        device=device,
        bf16=bf16,
        for_training=True,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
    )
    model.print_trainable_parameters()

    # Exact total optimizer updates across all epochs for cosine schedule.
    total_updates = 0
    for ep in range(1, epochs + 1):
        ep_len = len(build_epoch_frame(args.task, stage, human_df, silver_df, ep))
        total_updates += math.ceil(ep_len / args.effective_batch)
    warmup_steps = max(1, round(total_updates * stage_cfg['warmup_fraction']))

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=stage_cfg['weight_decay'])
    scheduler = get_cosine_with_min_lr_schedule_with_warmup(
        optimizer, warmup_steps, total_updates, min_lr_rate=0.1
    )

    if resume_dir is not None:
        state = torch.load(resume_dir / 'trainer_state.pt', map_location='cpu', weights_only=False)
        record = state['record']
        if record['identity'] != stage_identity:
            raise ValueError(f'{stage}: dataset, parent adapter, or hyperparameters changed since last checkpoint.')
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        history = record['history']
        print(f'{stage}: resumed from {resume_dir.name} (completed {len(history)}/{epochs} epochs)', flush=True)
    else:
        history = []

    collator = VLMCollator(processor, args.model)
    best_epoch = min(history, key=lambda r: r['selection_cer'])['epoch'] if history else None

    for ep in range(len(history) + 1, epochs + 1):
        if time.time() >= args.deadline:
            print(f'{stage}: deadline reached before epoch {ep}.', flush=True)
            del model, processor, optimizer, scheduler
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return False

        ep_frame = build_epoch_frame(args.task, stage, human_df, silver_df, ep)
        ep_frame = bucket_batches(ep_frame, args.batch_size, SEED + 1000 * ep + (0 if stage == 'mixed' else 500))
        counts_by_type = ep_frame.groupby('region_type').size().to_dict()
        print(f'{stage}: epoch {ep}/{epochs} ({len(ep_frame):,} exposures: {counts_by_type})', flush=True)
        dataset = VLMCropDataset(ep_frame, args.crop_dir, augment=True)
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,  # already deterministically permuted in build_epoch_frame
            num_workers=args.workers,
            collate_fn=collator,
            pin_memory=device.type == 'cuda',
        )
        started = time.monotonic()
        train_loss = train_epoch(model, loader, optimizer, scheduler, args.effective_batch, ep, bf16, args.deadline)
        if train_loss is None:
            print(f'{stage}: deadline reached during epoch {ep}. Last complete epoch is resumable.', flush=True)
            del model, processor, optimizer, scheduler
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return False

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        val_metrics, val_preds = evaluate_task(
            model, processor, args.model, val_frames, args.crop_dir, args.eval_batch_size, bf16
        )
        elapsed_min = (time.monotonic() - started) / 60
        row = dict(
            epoch=ep,
            exposures=int(len(ep_frame)),
            counts_by_type=counts_by_type,
            train_loss=train_loss,
            selection_cer=val_metrics['selection_cer'],
            metrics=val_metrics,
            minutes=elapsed_min,
        )
        history.append(row)
        best_row = min(history, key=lambda r: r['selection_cer'])
        best_epoch = best_row['epoch']
        status = 'completed' if ep == epochs else 'running'
        record = dict(identity=stage_identity, status=status, best_epoch=best_epoch, history=history)

        ep_dir = stage_dir / f'epoch-{ep:03d}'
        best_ep_dir = stage_dir / f'epoch-{best_epoch:03d}'
        save_epoch_checkpoint(ep_dir, model, optimizer, scheduler, record)
        if best_epoch == ep:
            publish_best_adapter(stage_dir / 'best', model, processor, ep, val_metrics, val_preds)
        write_json(stage_dir / 'training.json', record)

        for old in stage_dir.glob('epoch-*'):
            if old not in (ep_dir, best_ep_dir):
                shutil.rmtree(old)

        print(
            f'{stage}: epoch {ep} saved, loss {train_loss:.4f}, '
            f'selection_cer {val_metrics["selection_cer"]:.4f} (best {best_row["selection_cer"]:.4f} @ ep {best_epoch}), '
            f'{elapsed_min:.2f} min',
            flush=True,
        )

    del model, processor, optimizer, scheduler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f'{stage}: completed, best epoch {best_epoch}', flush=True)
    return True


def run_smoke(args, frames, device, bf16):
    human_df, silver_df, val_frames = frames
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    processor, model = load_vlm(
        args.model, device=device, bf16=bf16, for_training=True, lora_r=args.lora_r, lora_alpha=args.lora_alpha
    )
    model.print_trainable_parameters()

    # First batch is the worst case for VRAM: the largest crops after the per-type pixel cap, longest
    # targets first, so an OOM shows up here rather than hours into an epoch. Second batch is typical.
    pool = pd.concat([human_df, silver_df], ignore_index=True)
    caps = pool['region_type'].map(MAX_PIXELS_BY_TYPE).fillna(327_680)
    pool['_pixels'] = np.minimum(pool['width'].astype(int) * pool['height'].astype(int), caps)
    pool['_chars'] = pool['target'].astype(str).str.len()
    worst = pool.sort_values(['_pixels', '_chars'], ascending=False).head(args.batch_size)
    print(
        'Smoke worst-case batch:',
        list(zip(worst['region_type'], worst['_pixels'].astype(int), worst['_chars'])),
        flush=True,
    )
    sample_train = pd.concat(
        [worst.drop(columns=['_pixels', '_chars']), human_df.head(args.batch_size)], ignore_index=True
    )
    collator = VLMCollator(processor, args.model)
    loader = torch.utils.data.DataLoader(
        VLMCropDataset(sample_train, args.crop_dir, augment=True),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collator,
    )
    # The response-only loss must equal the default full-logits loss (checked on a typical batch).
    check = collator([loader.dataset[i] for i in range(len(sample_train) - args.batch_size, len(sample_train))])
    check = {k: v.to(device) if hasattr(v, 'to') else v for k, v in check.items()}
    amp = torch.autocast('cuda', dtype=torch.bfloat16) if (bf16 and device.type == 'cuda') else nullcontext()
    model.eval()  # no LoRA dropout, so both losses see the same forward pass
    with torch.no_grad(), amp:
        full = model(**check).loss.float().item()
        tail = response_only_loss(model, check).float().item()
    print(f'Smoke loss check: full {full:.5f} vs response-only {tail:.5f}', flush=True)
    if not math.isclose(full, tail, rel_tol=2e-3, abs_tol=2e-3):
        raise RuntimeError(f'response_only_loss mismatch: {full} vs {tail}')
    del check
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    trainable = [p for p in model.parameters() if p.requires_grad]
    before = trainable[0].detach().cpu().clone()
    optimizer = torch.optim.AdamW(trainable, lr=1e-4)
    scheduler = get_cosine_with_min_lr_schedule_with_warmup(optimizer, 0, 2, min_lr_rate=0.1)
    loss = train_epoch(model, loader, optimizer, scheduler, args.batch_size, 0, bf16)
    if torch.equal(before, trainable[0].detach().cpu()) or scheduler.last_epoch < 1:
        raise RuntimeError('Smoke step did not update LoRA weights or scheduler.')

    first_val = next(iter(val_frames.values())).head(4).reset_index(drop=True)
    preds = predict_crops(model, processor, args.model, first_val, args.crop_dir, batch_size=2, bf16=bf16, log_every=0)
    print('Smoke sample predictions:', list(zip(first_val['region_type'], preds)), flush=True)

    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output) as tmp:
        ckpt = Path(tmp) / 'epoch-000'
        save_epoch_checkpoint(ckpt, model, optimizer, scheduler, dict(smoke=True))
        state = torch.load(ckpt / 'trainer_state.pt', map_location='cpu', weights_only=False)
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        assert (ckpt / 'adapter_model.safetensors').is_file() or (ckpt / 'adapter_model.bin').is_file()

    peak_gb = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
    print(
        f'Smoke PASSED: {args.model} ({args.task}), device={device}, bf16={bf16}, '
        f'batch={args.batch_size}, loss={loss:.4f}, peak_vram={peak_gb:.2f} GiB',
        flush=True,
    )


def run_eval_pages(args, device, bf16):
    """Evaluate an HTR/unified VLM inside the 133-page detection-to-text pipeline (comparable to TrOCR A/M)."""
    detector_ckpt = Path(args.detector_checkpoint)
    if not detector_ckpt.is_dir():
        raise FileNotFoundError(f'Detector checkpoint not found: {detector_ckpt}')
    val_pages = subset(pages_with_split(), 'val')
    image_root = split_root('train')
    print(f'Detecting regions on {len(val_pages)} val pages with {detector_ckpt}...', flush=True)
    detected = detect(val_pages, checkpoint=detector_ckpt, threshold=THRESHOLD, device=str(device), image_root=image_root)

    print(f'Loading VLM {args.model} adapter={args.adapter}...', flush=True)
    processor, model = load_vlm(args.model, adapter=args.adapter, device=device, bf16=bf16, for_training=False)

    rows = []
    for idx, page in enumerate(val_pages, 1):
        regions = detected[page['file_name']]
        transcribed = transcribe_page_vlm(
            page,
            regions,
            htr_vlm=(model, processor, args.model),
            image_root=image_root,
            batch_size=args.eval_batch_size,
            bf16=bf16,
        )
        hyp_lines = [r['text'] for r in transcribed if r['type'] == 'handwritten' and r.get('text')]
        ref_lines = reference_lines(page)
        ref_text = '\n'.join(ref_lines)
        hyp_text = '\n'.join(hyp_lines)
        errs = page_errors(ref_text, hyp_text)
        rows.append(dict(
            page_id=Path(page['file_name']).stem,
            source=page['source'],
            ref_lines=len(ref_lines),
            hyp_lines=len(hyp_lines),
            chars=len(ref_text),
            char_errors=errs,
            reference=ref_text,
            hypothesis=hyp_text,
        ))
        if idx % 20 == 0 or idx == len(val_pages):
            print(f'  pages {idx}/{len(val_pages)}', flush=True)

    df = pd.DataFrame(rows)
    total_chars = int(df['chars'].sum())
    total_errs = int(df['char_errors'].sum())
    lo, hi = cer_interval(df)
    by_source = {}
    for src, g in df.groupby('source', sort=True):
        s_lo, s_hi = cer_interval(g)
        by_source[src] = dict(
            pages=int(len(g)),
            cer=float(g['char_errors'].sum() / g['chars'].sum()),
            cer_ci95=[float(s_lo), float(s_hi)],
        )
    summary = dict(
        model=args.model,
        adapter=str(args.adapter) if args.adapter else None,
        detector_checkpoint=str(detector_ckpt),
        threshold=THRESHOLD,
        nms_iou=NMS_IOU,
        pages=int(len(df)),
        page_cer=float(total_errs / total_chars),
        page_cer_ci95=[float(lo), float(hi)],
        by_source=by_source,
    )
    out_dir = args.output / 'page_eval'
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / 'page_metrics.json', summary)
    df.to_csv(out_dir / 'page_predictions.csv', index=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


def run_report(output_dir):
    output_dir = Path(output_dir)
    rows = {}
    zs_path = output_dir / 'zeroshot/metrics.json'
    if zs_path.is_file():
        rows['zeroshot'] = json.loads(zs_path.read_text())
    for stage in ('mixed', 'human_polish'):
        path = output_dir / stage / 'training.json'
        if path.is_file():
            run = json.loads(path.read_text())
            best = next(r for r in run['history'] if r['epoch'] == run['best_epoch'])
            rows[f'{stage} (ep {best["epoch"]})'] = best['metrics']
    if not rows:
        print(f'No results found under {output_dir}', flush=True)
        return

    table_rows = []
    for label, m in rows.items():
        flat = {'stage': label, 'selection_cer': m['selection_cer']}
        for split_name, sm in m['splits'].items():
            prefix = '' if len(m['splits']) == 1 else f'{split_name}_'
            flat[f'{prefix}overall_cer'] = sm['overall']['cer']
            flat[f'{prefix}wer'] = sm['overall']['wer']
            for rtype, tm in sm['by_type'].items():
                flat[f'{rtype}_cer'] = tm['cer']
        table_rows.append(flat)

    frame = pd.DataFrame(table_rows).set_index('stage')
    write_json(output_dir / 'comparison.json', dict(summary=table_rows, raw=rows))
    print(frame.round(4).to_string(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('smoke', 'zeroshot', 'train', 'eval', 'eval-pages', 'report'))
    parser.add_argument('--model', choices=tuple(VLM_MODELS), default='qwen35-9b')
    parser.add_argument('--task', choices=('non_hw', 'htr', 'unified'), default='non_hw')
    parser.add_argument('--silver-scope', choices=('extra', 'pool'), default=None)
    parser.add_argument('--crop-dir', type=Path, default=VLM_CROP_DIR)
    parser.add_argument('--output', type=Path, default=None)
    parser.add_argument('--adapter', type=Path, default=None, help='Adapter path for eval / eval-pages')
    parser.add_argument('--detector-checkpoint', type=Path, default=ROOT / 'models/rf-small-refined/best')
    parser.add_argument('--stages', default='mixed,human_polish', help='Comma-separated stages to run in train')
    parser.add_argument('--skip-zeroshot', action='store_true')
    parser.add_argument('--force', action='store_true')
    parser.add_argument('--device', default='cuda', choices=('cuda', 'mps', 'cpu'))
    parser.add_argument('--batch-size', type=int, default=None)
    parser.add_argument('--effective-batch', type=int, default=None)
    parser.add_argument('--eval-batch-size', type=int, default=None)
    parser.add_argument('--lora-r', type=int, default=None)
    parser.add_argument('--lora-alpha', type=int, default=None)
    parser.add_argument('--epochs-override', type=int, default=None)
    parser.add_argument('--lr-override', type=float, default=None)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--fp32', action='store_true')
    parser.add_argument('--deadline', type=int, help='UTC Unix timestamp shared across resumes')
    args = parser.parse_args()

    defaults = TASK_DEFAULTS[args.task]
    if args.silver_scope is None:
        args.silver_scope = 'pool' if args.task == 'htr' else 'extra'
    if args.output is None:
        args.output = ROOT / f'models/vlm-{args.task}-{args.model}'
    if args.batch_size is None:
        args.batch_size = defaults['batch_size']
    if args.effective_batch is None:
        args.effective_batch = defaults['effective_batch']
    if args.eval_batch_size is None:
        args.eval_batch_size = defaults['eval_batch_size']
    if args.lora_r is None:
        args.lora_r = defaults['lora_r']
    if args.lora_alpha is None:
        args.lora_alpha = defaults['lora_alpha']
    if args.effective_batch % args.batch_size != 0:
        parser.error('--effective-batch must be divisible by --batch-size')

    if args.action == 'report':
        run_report(args.output)
        return

    if args.action == 'train' and not (args.deadline and 0 < args.deadline - time.time() <= 24 * 3600):
        parser.error('train requires a future --deadline, at most 24 hours away')

    device = device_for(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable. Check the Vast.ai image, driver, and PyTorch.')
    if device.type == 'cuda':
        torch.set_float32_matmul_precision('high')
    bf16 = device.type == 'cuda' and torch.cuda.is_bf16_supported() and not args.fp32

    if args.action == 'eval-pages':
        run_eval_pages(args, device, bf16)
        return

    frames = load_task_frames(args.task, args.crop_dir, args.silver_scope)
    human_df, silver_df, val_frames = frames
    silver_dropped = {}
    if args.action in ('smoke', 'train'):
        # Silver only: human training data and validation are never filtered.
        silver_df, silver_dropped = drop_overlong_targets(silver_df, load_processor(args.model).tokenizer)
        print(f'Dropped silver targets longer than the generation cap: {silver_dropped or "none"}', flush=True)
        frames = (human_df, silver_df, val_frames)
    args.output.mkdir(parents=True, exist_ok=True)

    with (args.output / 'run.lock').open('a') as lock:
        try:
            flock(lock, LOCK_EX | LOCK_NB)
        except BlockingIOError:
            parser.exit(1, f'Another VLM process already holds the lock in {args.output}\n')

        if args.action == 'smoke':
            run_smoke(args, frames, device, bf16)
            return

        if args.action == 'zeroshot':
            run_zeroshot(args, val_frames, device, bf16)
            return

        if args.action == 'eval':
            processor, model = load_vlm(args.model, adapter=args.adapter, device=device, bf16=bf16, for_training=False)
            metrics, preds = evaluate_task(model, processor, args.model, val_frames, args.crop_dir, args.eval_batch_size, bf16)
            eval_dir = args.output / 'eval'
            eval_dir.mkdir(parents=True, exist_ok=True)
            write_json(eval_dir / 'metrics.json', metrics)
            for name, df in preds.items():
                df.to_csv(eval_dir / f'val_predictions_{name}.csv', index=False)
            print(json.dumps(metrics, indent=2, ensure_ascii=False), flush=True)
            return

        # action == 'train'
        spec = VLM_MODELS[args.model]
        identity = dict(
            model_key=args.model,
            model_id=spec['id'],
            model_revision=spec['revision'],
            task=args.task,
            silver_scope=args.silver_scope,
            seed=SEED,
            human_revision=REVISION,
            silver_revision=SILVER_TEST_REVISION,
            validation_split_sha256=sha(SPLIT_FILE),
            silver_pool_sha256=sha(POOL_MANIFEST),
            extra_silver_sha256=sha(EXTRA_SILVER_MANIFEST),
            silver_dropped_overlong=silver_dropped,
            crop_summary_sha256=sha(args.crop_dir / 'summary.json'),
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            # batch_size is deliberately not part of the identity: an OOM retry at a smaller micro-batch
            # keeps the same effective batch via gradient accumulation and must resume cleanly.
            effective_batch=args.effective_batch,
            bf16=bf16,
            torch_version=torch.__version__,
        )

        if not args.skip_zeroshot and time.time() < args.deadline:
            run_zeroshot(args, val_frames, device, bf16)

        stages = [s.strip() for s in args.stages.split(',') if s.strip()]
        parent = args.adapter
        for stage in stages:
            if stage not in TASK_DEFAULTS[args.task]['stages']:
                parser.error(f'Unknown stage {stage!r} for task {args.task}')
            if time.time() >= args.deadline:
                print('Training deadline reached. Latest complete epoch is resumable.', flush=True)
                break
            finished = train_stage(stage, parent, frames, args, identity, device, bf16)
            if not finished:
                break
            parent = args.output / stage / 'best'
        run_report(args.output)


if __name__ == '__main__':
    main()
