"""Train RF-DETR on the 1,197 human pages at a chosen square input size, with EMA weights, selected by handwritten AP.

    uv run --locked python -u scripts/train_hires_detector.py smoke --size 1024 --batch-size 2
    uv run --locked python -u scripts/train_hires_detector.py train --size 1024 --batch-size 2 --deadline "$DEADLINE"
    uv run --locked python scripts/train_hires_detector.py report

Validation after every epoch uses the EMA copy (RF-DETR defaults: decay 0.993, ramp 1 - exp(-updates / 100); one epoch
is ~150 updates, so 0.999 would average over ~7 epochs); the raw weights are scored
too, for the curve comparison. `best/` holds the EMA weights of the epoch with the highest handwritten AP.
"""
import argparse
import copy
import json
import math
import time
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path
from tempfile import TemporaryDirectory

from train_large_detector import AugmentedPages, evaluate, make_loader, publish_best, train_epoch
from train_silver_detector import sha, write_json

import numpy as np
import pandas as pd
import torch
from transformers import get_cosine_with_min_lr_schedule_with_warmup

from cv import check_pages, detection_metrics, device_for, pages_with_split, predict_pages, subset
from detectors import VARIANTS, load_variant, optimizer_groups
from htr import REVISION, ROOT, SPLIT_FILE, split_root

EFFECTIVE_BATCH = 8
OUTPUT = ROOT / 'models/rf-hires'
RELIABLE = ('formula', 'table', 'annotation')
RECIPE = dict(lr=1e-4, backbone_lr=1.5e-4, layer_decay=.8, weight_decay=1e-4, warmup=100, min_lr_rate=.1, clip=.1,
              min_epochs=8, max_epochs=24, patience=6, min_delta=.002, ema_decay=.993, ema_ramp=100,
              select='handwritten_AP')


class ModelEMA:
    """Exponential moving average of all floating-point parameters and buffers."""

    def __init__(self, model, decay, ramp, updates=0):
        self.module = copy.deepcopy(model).eval().requires_grad_(False)
        self.decay, self.ramp, self.updates = decay, ramp, updates

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        d = self.decay * (1 - math.exp(-self.updates / self.ramp))
        current = model.state_dict()
        for key, value in self.module.state_dict().items():
            if value.dtype.is_floating_point:
                value.mul_(d).add_(current[key].detach(), alpha=1 - d)
            else:
                value.copy_(current[key])

    def state_dict(self):
        return dict(module=self.module.state_dict(), updates=self.updates)

    def load_state_dict(self, state):
        self.module.load_state_dict(state['module'])
        self.updates = state['updates']


def score(model, processor, val, batch_size, full=True):
    if full:
        metrics = evaluate(model, processor, val, batch_size)
    else:
        raw = detection_metrics(val, predict_pages(model, processor, val, batch_size=batch_size))
        metrics = {key: raw[key] for key in ('mAP', 'AP_by_type')}
    ap = metrics['AP_by_type']
    return metrics | dict(handwritten_AP=ap['handwritten'], reliable_nonHW_AP=float(np.mean([ap[c] for c in RELIABLE if ap[c] is not None] or [np.nan])))


def status(history, config):
    reference, waiting = -1., 0
    for row in history:
        if row[config['select']] >= reference + config['min_delta']:
            reference, waiting = row[config['select']], 0
        else:
            waiting += 1
    epoch = history[-1]['epoch']
    if waiting >= config['patience'] and epoch >= config['min_epochs']:
        return 'early_stopped', waiting
    if epoch >= config['max_epochs']:
        return 'complete', waiting
    return 'running', waiting


def build(args, device, config):
    torch.manual_seed(args.seed)
    processor, model = load_variant(args.model, size=args.size, device=device, attention='sdpa')
    if processor.size != {'height': args.size, 'width': args.size} or model.config.num_labels != 7:
        raise ValueError(f'Expected {args.size}-pixel square inputs and seven RUKOPYS classes.')
    if args.grad_checkpoint:
        model.gradient_checkpointing_enable()
    groups = optimizer_groups(args.model, model, lr=config['lr'], rf_backbone_lr=config['backbone_lr'])
    optimizer = torch.optim.AdamW(groups, weight_decay=config['weight_decay'])
    return processor, model, optimizer


def scheduler_for(optimizer, config, updates_per_epoch):
    return get_cosine_with_min_lr_schedule_with_warmup(
        optimizer, config['warmup'], updates_per_epoch * config['max_epochs'], min_lr_rate=config['min_lr_rate'])


def save_state(path, model, ema, optimizer, scheduler, metadata):
    device = next(model.parameters()).device
    temporary = path.with_suffix('.tmp')
    torch.save(dict(model=model.state_dict(), ema=ema.state_dict(), optimizer=optimizer.state_dict(),
                    scheduler=scheduler.state_dict(), rng=torch.get_rng_state(),
                    device_rng=torch.cuda.get_rng_state(device) if device.type == 'cuda' else None,
                    metadata=metadata), temporary)
    temporary.replace(path)


def restore_state(state, model, ema, optimizer, scheduler):
    model.load_state_dict(state['model'])
    ema.load_state_dict(state['ema'])
    optimizer.load_state_dict(state['optimizer'])
    scheduler.load_state_dict(state['scheduler'])
    torch.set_rng_state(state['rng'])
    device = next(model.parameters()).device
    if device.type == 'cuda':
        torch.cuda.set_rng_state(state['device_rng'], device)


def train(pages, root, args, identity, device, bf16, config):
    directory = args.output
    train_pages, val = pages
    processor, model, optimizer = build(args, device, config)
    updates = math.ceil(len(train_pages) / EFFECTIVE_BATCH)
    scheduler = scheduler_for(optimizer, config, updates)
    ema = ModelEMA(model, config['ema_decay'], config['ema_ramp'])
    dataset = AugmentedPages(train_pages, processor, root)
    checkpoints = sorted(directory.glob('epoch-*.pt'))
    history = []
    if checkpoints:
        last = torch.load(checkpoints[-1], map_location='cpu', weights_only=False, mmap=True)
        if last['metadata']['identity'] != identity:
            raise ValueError('The dataset, model, size, seed or training settings changed since the saved run.')
        restore_state(last, model, ema, optimizer, scheduler)
        history = last['metadata']['history']
        del last
        best_epoch = max(history, key=lambda row: row[config['select']])['epoch']
        marker = directory / 'best/epoch.json'
        if not marker.exists() or json.loads(marker.read_text())['epoch'] != best_epoch:
            saved = torch.load(directory / f'epoch-{best_epoch:03d}.pt', map_location='cpu', weights_only=False, mmap=True)
            publish_best(ema.module, processor, directory, best_epoch, state_dict=saved['ema']['module'])
            del saved
    print(f'{args.model} {args.size}px seed {args.seed}: {len(train_pages)} pages, {updates} updates per epoch, '
          f'batch {args.batch_size} x {EFFECTIVE_BATCH // args.batch_size}, BF16={bf16}', flush=True)
    while not history or status(history, config)[0] == 'running':
        epoch = history[-1]['epoch'] + 1 if history else 1
        if time.time() >= args.deadline:
            return False
        started = time.monotonic()
        order = np.random.default_rng(args.seed + epoch).permutation(len(train_pages)).tolist()
        loader = make_loader(dataset, order, args.batch_size, args.workers, epoch, device)
        loss = train_epoch(model, loader, optimizer, scheduler, epoch, bf16, args.deadline, ema=ema)
        if loss is None:
            return False
        trained = (time.monotonic() - started) / 60
        row = dict(epoch=epoch, train_loss=loss, ema_updates=ema.updates, train_minutes=trained,
                   **score(ema.module, processor, val, args.batch_size))
        raw = score(model, processor, val, args.batch_size, full=False)
        row |= dict(raw_mAP=raw['mAP'], raw_handwritten_AP=raw['handwritten_AP'],
                    raw_reliable_nonHW_AP=raw['reliable_nonHW_AP'], minutes=(time.monotonic() - started) / 60)
        if device.type == 'cuda':
            row['peak_gib'] = torch.cuda.max_memory_allocated(device) / 2**30
        history.append(row)
        best = max(history, key=lambda r: r[config['select']])
        state, waiting = status(history, config)
        record = dict(identity=identity, status=state, best_epoch=best['epoch'], history=history)
        last_path, best_path = directory / f'epoch-{epoch:03d}.pt', directory / f'epoch-{best["epoch"]:03d}.pt'
        save_state(last_path, model, ema, optimizer, scheduler, record)
        if best['epoch'] == epoch:
            publish_best(ema.module, processor, directory, epoch)
        write_json(directory / 'training.json', record)
        for old in directory.glob('epoch-*.pt'):
            if old not in (last_path, best_path):
                old.unlink()
        print(f'epoch {epoch}: EMA HW AP {row["handwritten_AP"]:.4f} (raw {row["raw_handwritten_AP"]:.4f}), '
              f'EMA mAP {row["mAP"]:.4f} (raw {row["raw_mAP"]:.4f}), coverage {row["handwritten_coverage"]:.1%}, '
              f'extras {row["unmatched_predictions"]}, {row["minutes"]:.1f} min, patience {waiting}/{config["patience"]}',
              flush=True)
    print(f'{status(history, config)[0]}: best epoch {max(history, key=lambda r: r[config["select"]])["epoch"]}',
          flush=True)
    return True


def smoke(pages, root, args, device, bf16, config):
    train_pages, val = pages
    processor, model, optimizer = build(args, device, config)
    scheduler = scheduler_for(optimizer, config | dict(warmup=0, max_epochs=1), 2)
    ema = ModelEMA(model, config['ema_decay'], config['ema_ramp'])
    samples = sorted(train_pages, key=lambda p: -len(p['regions']))[:2 * EFFECTIVE_BATCH]  # densest pages
    loader = make_loader(AugmentedPages(samples, processor, root), list(range(len(samples))), args.batch_size,
                         args.workers, args.seed, device)
    weight = model.class_embed.weight.detach().cpu().clone()
    started = time.monotonic()
    loss = train_epoch(model, loader, optimizer, scheduler, 'smoke', bf16, ema=ema)
    seconds = (time.monotonic() - started) / len(samples)
    raw_weight, ema_weight = model.class_embed.weight.detach().cpu(), ema.module.class_embed.weight.detach().cpu()
    if torch.equal(weight, raw_weight) or ema.updates != 2 or torch.equal(ema_weight, weight) or torch.equal(ema_weight, raw_weight):
        raise RuntimeError('The smoke steps did not update the classifier, scheduler and EMA as expected.')
    metrics = score(ema.module, processor, subset(val, 'val', limit=8), args.batch_size)
    with TemporaryDirectory(dir=args.output) as temporary:
        checkpoint = Path(temporary) / 'smoke.pt'
        save_state(checkpoint, model, ema, optimizer, scheduler, {'metrics': metrics})
        state = torch.load(checkpoint, map_location='cpu', weights_only=False, mmap=True)
        restore_state(state, model, ema, optimizer, scheduler)
        if not torch.equal(ema.module.class_embed.weight.detach().cpu(), ema_weight):
            raise RuntimeError('The EMA weights did not survive the checkpoint round trip.')
        publish_best(ema.module, processor, Path(temporary), 0)
        load_variant(args.model, Path(temporary) / 'best', None, 'cpu')
    peak = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == 'cuda' else float('nan')
    print(f'Smoke passed: {args.model} {args.size}px, batch {args.batch_size}, BF16={bf16}, loss {loss:.3f}, '
          f'{seconds:.2f} s/page incl. warmup (~{seconds * len(train_pages) / 60:.0f} min/epoch upper bound), '
          f'peak {peak:.1f} GiB, 8-page EMA HW AP {metrics["handwritten_AP"]:.3f}, checkpoint and export reloaded.',
          flush=True)


def report(root):
    rows = {}
    for path in sorted(root.glob('*/training.json')):
        run = json.loads(path.read_text())
        best = next(row for row in run['history'] if row['epoch'] == run['best_epoch'])
        ident = run['identity']
        rows[path.parent.name] = dict(model=ident['model_name'], size=ident['size'], seed=ident['seed'],
                                      status=run['status'], epochs=run['history'][-1]['epoch'], best_epoch=run['best_epoch'],
                                      **{k: best[k] for k in ('handwritten_AP', 'raw_handwritten_AP', 'handwritten_coverage',
                                                              'unmatched_predictions', 'tight_matches', 'reliable_nonHW_AP',
                                                              'mAP')},
                                      minutes=sum(r['minutes'] for r in run['history']))
    frame = pd.DataFrame.from_dict(rows, orient='index')
    write_json(root / 'comparison.json', rows)
    print(frame.round(4).to_string() if len(frame) else 'No runs yet.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('action', choices=('smoke', 'train', 'report'))
    parser.add_argument('--model', default='rf-small', choices=('rf-small', 'rf-large'))
    parser.add_argument('--size', type=int, default=640)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--batch-size', type=int, choices=(1, 2, 4, 8), default=4)
    parser.add_argument('--grad-checkpoint', action='store_true', help='activation checkpointing to save VRAM')
    parser.add_argument('--ema-decay', type=float, default=RECIPE['ema_decay'])
    parser.add_argument('--ema-ramp', type=float, default=RECIPE['ema_ramp'])
    parser.add_argument('--max-epochs', type=int, default=RECIPE['max_epochs'])
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--fp32', action='store_true')
    parser.add_argument('--device', default='cuda', choices=('cuda', 'mps', 'cpu'))
    parser.add_argument('--deadline', type=int, help='UTC Unix timestamp shared across resumes')
    parser.add_argument('--root', type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.action == 'report':
        report(args.root)
        return
    if args.size % 32:
        parser.error('--size must be a multiple of 32 (patch 16 x 2 windows)')
    if args.action == 'train' and not (args.deadline and 0 < args.deadline - time.time() <= 12 * 3600):
        parser.error('train requires a future --deadline, at most 12 hours away')
    config = RECIPE | dict(ema_decay=args.ema_decay, ema_ramp=args.ema_ramp, max_epochs=args.max_epochs, min_epochs=min(RECIPE['min_epochs'], args.max_epochs))
    args.output = args.root / f'{args.model}-{args.size}-seed{args.seed}'
    device = device_for(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable. Check the image, driver and PyTorch.')
    if device.type == 'cuda':
        torch.set_float32_matmul_precision('high')
    bf16 = device.type == 'cuda' and torch.cuda.is_bf16_supported() and not args.fp32
    human = pages_with_split()
    train_pages, val = subset(human, 'train'), subset(human, 'val')
    if (len(train_pages), len(val)) != (1197, 133):
        raise ValueError('Expected 1,197 human train and 133 human val pages.')
    root = split_root('train')
    identity = dict(model_name=args.model, model=VARIANTS[args.model][0], model_revision=VARIANTS[args.model][1],
                    size=args.size, seed=args.seed, human_revision=REVISION, validation_split_sha256=sha(SPLIT_FILE),
                    human_annotations_sha256=sha(root / 'metadata.jsonl'), config=config, batch_size=args.batch_size,
                    effective_batch=EFFECTIVE_BATCH, grad_checkpoint=args.grad_checkpoint, workers=args.workers,
                    device=str(device), bf16=bf16, torch_version=torch.__version__)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / 'run.lock').open('a') as lock:
        try:
            flock(lock, LOCK_EX | LOCK_NB)
        except BlockingIOError:
            parser.exit(1, f'Another process uses {args.output}.\n')
        if args.action == 'smoke':
            smoke((train_pages, val), root, args, device, bf16, config)
            return
        check_pages(human, image_root=root)
        if not train((train_pages, val), root, args, identity, device, bf16, config):
            print('Training deadline reached. The latest complete epoch is resumable.', flush=True)
        report(args.root)


if __name__ == '__main__':
    main()
