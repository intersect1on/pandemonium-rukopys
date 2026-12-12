"""Train RF-DETR Large on RUKOPYS human and reviewed silver pages."""
import argparse
import json
import math
import time
from contextlib import nullcontext
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path
from tempfile import TemporaryDirectory

from train_silver_detector import fixed_filter, restore_state, sample_indices, save_state, sha, training_status, write_json

import numpy as np
import pandas as pd
import torch
from torchvision.transforms import ColorJitter, GaussianBlur, RandomApply
from transformers import get_cosine_with_min_lr_schedule_with_warmup

from cv import PageDataset, check_pages, collate_pages, detection_metrics, device_for, pages_with_split, predict_pages, subset
from detectors import VARIANTS, batch_loss, load_variant, optimizer_groups
from htr import REVISION, ROOT, SILVER_TEST_REVISION, SPLIT_FILE, load_pages, split_root
from pipeline import NMS_IOU, THRESHOLD
from prepare_silver_pool import approved_pages

SIZE = 704
SEED = 42
EFFECTIVE_BATCH = 8
MANIFEST = ROOT / 'data/splits/silver_pool.csv'
SMALL = ROOT / 'results/cv/rf-small-mixed/comparison.json'
OUTPUT = ROOT / 'models/rf-large'
STAGES = {
    'human': dict(min_epochs=8, max_epochs=24, patience=5, lr=1e-4, backbone_lr=5e-5, warmup=100),
    'mixed': dict(min_epochs=4, max_epochs=8, patience=3, lr=3e-5, backbone_lr=1.5e-5, warmup=45),
    'human_finish': dict(min_epochs=3, max_epochs=8, patience=3, lr=1.5e-5, backbone_lr=7.5e-6, warmup=30),
}


class AugmentedPages(PageDataset):
    def __init__(self, pages, processor, image_root):
        super().__init__(pages, processor, image_root)
        self.mean = torch.tensor(processor.image_mean)[:, None, None]
        self.std = torch.tensor(processor.image_std)[:, None, None]
        self.color = RandomApply([ColorJitter(brightness=.15, contrast=.15)], p=.6)
        self.blur = RandomApply([GaussianBlur(3, sigma=(.25, .6))], p=.1)

    def __getitem__(self, index):
        pixels, labels, page = super().__getitem__(index)
        image = (pixels * self.std + self.mean).clamp(0, 1)
        return (self.blur(self.color(image)) - self.mean) / self.std, labels, page


def mixed_order(human_count, silver_count, epoch):
    human = sample_indices(human_count, 900, epoch, SEED)
    silver = sample_indices(silver_count, 300, epoch, SEED + 1000)
    order = np.column_stack((np.array(human).reshape(-1, 3), np.array(silver) + human_count))
    rng = np.random.default_rng(SEED + 2000 + epoch)
    return rng.permuted(order, axis=1).reshape(-1).tolist()


def make_loader(dataset, order, batch_size, workers, epoch, device):
    return torch.utils.data.DataLoader(
        dataset, sampler=order, batch_size=batch_size, collate_fn=collate_pages, num_workers=workers,
        pin_memory=device.type == 'cuda', generator=torch.Generator().manual_seed(SEED + epoch),
    )


def evaluate(model, processor, val, batch_size):
    predictions = predict_pages(model, processor, val, batch_size=batch_size)
    metrics = detection_metrics(val, predictions)
    _, coverage = fixed_filter(val, predictions)
    return {key: metrics[key] for key in ('mAP', 'AP50', 'AP_by_type')} | coverage


def train_epoch(model, loader, optimizer, scheduler, epoch, bf16, deadline=None, ema=None):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    losses = []
    accumulation = EFFECTIVE_BATCH // loader.batch_size
    started = time.monotonic()
    device = next(model.parameters()).device
    for index, batch in enumerate(loader):
        if deadline is not None and time.time() >= deadline:
            return None
        offset = index % accumulation
        block = index - offset
        group_size = min(EFFECTIVE_BATCH, len(loader.sampler) - block * loader.batch_size)
        with (torch.autocast('cuda', dtype=torch.bfloat16) if bf16 else nullcontext()):
            loss = batch_loss(model, batch)
        if not torch.isfinite(loss):
            raise RuntimeError(f'Non-finite loss at epoch {epoch}, minibatch {index + 1}')
        (loss * (len(batch['pages']) / group_size)).backward()
        losses.append(loss.detach().float().item())
        if offset + 1 == accumulation or index + 1 == len(loader):
            torch.nn.utils.clip_grad_norm_(model.parameters(), .1, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            if ema is not None:
                ema.update(model)
        if index == 0 or (index + 1) % 25 == 0 or index + 1 == len(loader):
            print(f'{device} epoch {epoch}: {index + 1}/{len(loader)} batches, '
                  f'loss {np.mean(losses[-25:]):.3f}, {(time.monotonic() - started)/60:.2f} min', flush=True)
    return float(np.mean(losses))


def optimizer_for(model, config, updates):
    groups = optimizer_groups('rf-large', model, lr=config['lr'], rf_backbone_lr=config['backbone_lr'])
    optimizer = torch.optim.AdamW(groups, weight_decay=1e-4)
    scheduler = get_cosine_with_min_lr_schedule_with_warmup(
        optimizer, config['warmup'], updates * config['max_epochs'], min_lr_rate=.1)
    return optimizer, scheduler


def publish_best(model, processor, directory, epoch, state_dict=None):
    best = directory / 'best'
    best.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=directory) as temporary:
        staging = Path(temporary)
        model.save_pretrained(staging, state_dict=state_dict)
        processor.save_pretrained(staging)
        for file in staging.iterdir():
            file.replace(best / file.name)
        write_json(best / 'epoch.json', {'epoch': epoch})


def train_stage(name, parent, pages, roots, args, identity, device, bf16):
    directory = args.output / name
    directory.mkdir(parents=True, exist_ok=True)
    best_dir = directory / 'best'
    config = STAGES[name] | dict(min_delta=.002)
    identity = identity | dict(stage=name, config=config,
                               parent_weights_sha256=sha(parent / 'model.safetensors') if parent else None)
    torch.manual_seed(SEED)
    processor, model = load_variant('rf-large', parent, SIZE, device, attention='sdpa')
    train, silver, val = pages
    dataset = AugmentedPages(train, processor, roots[0])
    if name == 'mixed':
        dataset = torch.utils.data.ConcatDataset([dataset, AugmentedPages(silver, processor, roots[1])])
    exposures = 1200 if name == 'mixed' else len(train)
    optimizer, scheduler = optimizer_for(model, config, math.ceil(exposures / EFFECTIVE_BATCH))
    checkpoints = sorted(directory.glob('epoch-*.pt'))
    print(f'{name}: {exposures} training exposures per epoch, head LR {config["lr"]:g}', flush=True)
    if checkpoints:
        last = torch.load(checkpoints[-1], map_location='cpu', weights_only=False, mmap=True)
        record = last['metadata']
        if record['identity'] != identity:
            raise ValueError(f'{name}: the dataset, parent weights, or training settings changed.')
        restore_state(last, model, optimizer, scheduler)
        del last
        history = record['history']
        best_epoch = record['best_epoch']
        marker = best_dir / 'epoch.json'
        if (not all((best_dir / f).is_file() for f in ('model.safetensors', 'config.json', 'preprocessor_config.json'))
                or not marker.exists() or json.loads(marker.read_text())['epoch'] != best_epoch):
            saved = torch.load(directory / f'epoch-{best_epoch:03d}.pt', map_location='cpu',
                               weights_only=False, mmap=True)
            publish_best(model, processor, directory, best_epoch, state_dict=saved['model'])
            del saved
        write_json(directory / 'training.json', record)
    else:
        history = [dict(epoch=0, epoch_complete=False, **evaluate(model, processor, val, args.batch_size))] if parent else []
    while not history or training_status(history, config)[0] == 'running':
        epoch = history[-1]['epoch'] + 1 if history else 1
        if time.time() >= args.deadline:
            return False
        started = time.monotonic()
        order = (mixed_order(len(train), len(silver), epoch) if name == 'mixed' else
                 np.random.default_rng(SEED + epoch).permutation(len(train)).tolist())
        loader = make_loader(dataset, order, args.batch_size, args.workers, epoch, device)
        loss = train_epoch(model, loader, optimizer, scheduler, epoch, bf16, args.deadline)
        if loss is None:
            return False
        history.append(dict(epoch=epoch, epoch_complete=True, train_loss=loss,
                            **evaluate(model, processor, val, args.batch_size)))
        history[-1]['minutes'] = (time.monotonic() - started) / 60
        best = max((row for row in history if row['epoch']), key=lambda row: row['mAP'])
        status, waiting = training_status(history, config)
        record = dict(identity=identity, status=status, best_epoch=best['epoch'], history=history)
        last_path = directory / f'epoch-{epoch:03d}.pt'
        best_path = directory / f'epoch-{best["epoch"]:03d}.pt'
        save_state(last_path, model, optimizer, scheduler, record)
        if best['epoch'] == epoch:
            publish_best(model, processor, directory, epoch)
        write_json(directory / 'training.json', record)
        for old in directory.glob('epoch-*.pt'):
            if old not in (last_path, best_path):
                old.unlink()
        current = history[-1]
        print(f'{name}: epoch {epoch} saved, mAP {current["mAP"]:.4f}, AP50 {current["AP50"]:.4f}, '
              f'tight matches {current["tight_matches"]}, {current["minutes"]:.2f} min, '
              f'patience {waiting}/{config["patience"]}', flush=True)
    print(f'{name}: {record["status"]}, best epoch {record["best_epoch"]}', flush=True)
    return True


def report(directory):
    small = json.loads(SMALL.read_text())
    rows = {'Small supervised': small['runs']['supervised']}
    runs = {}
    for name in STAGES:
        path = directory / name / 'training.json'
        if path.exists():
            run = json.loads(path.read_text())
            if run['identity']['validation_split_sha256'] != small['identity']['validation_split_sha256']:
                raise ValueError('The Large and Small validation splits differ.')
            runs[name] = run
            rows[name] = next(row for row in run['history'] if row['epoch'] == run['best_epoch'])
    result = dict(score_threshold=THRESHOLD, nms_iou=NMS_IOU, comparison=rows, training=runs)
    write_json(directory / 'comparison.json', result)
    frame = pd.DataFrame.from_dict(rows, orient='index')
    frame['handwritten_AP'] = frame['AP_by_type'].map(lambda row: row['handwritten'])
    columns = ['mAP', 'AP50', 'handwritten_AP', 'handwritten_coverage', 'tight_matches', 'unmatched_predictions']
    print(frame[columns].round(4).to_string(), flush=True)


def smoke(pages, roots, args, device, bf16):
    torch.manual_seed(SEED)
    processor, model = load_variant('rf-large', size=SIZE, device=device, attention='sdpa')
    human, silver, val = pages
    samples = torch.utils.data.ConcatDataset([
        AugmentedPages(human[:EFFECTIVE_BATCH // 2], processor, roots[0]),
        AugmentedPages(silver[:EFFECTIVE_BATCH // 2], processor, roots[1]),
    ])
    loader = make_loader(samples, np.random.default_rng(SEED).permutation(len(samples)).tolist(),
                         args.batch_size, args.workers, SEED, device)
    if processor.size != {'height': SIZE, 'width': SIZE} or model.config.num_labels != 7:
        raise ValueError('Expected native 704-pixel inputs and seven RUKOPYS classes.')
    optimizer, scheduler = optimizer_for(model, STAGES['human'] | {'warmup': 0}, 1)
    weight = model.class_embed.weight.detach().cpu().clone()
    loss = train_epoch(model, loader, optimizer, scheduler, 'smoke', bf16)
    if torch.equal(weight, model.class_embed.weight.detach().cpu()) or scheduler.last_epoch != 1:
        raise RuntimeError('The smoke training step did not update the classifier and scheduler.')
    metrics = evaluate(model, processor, subset(val, 'val', limit=8), args.batch_size)
    with TemporaryDirectory(dir=args.output) as temporary:
        checkpoint = Path(temporary) / 'smoke.pt'
        save_state(checkpoint, model, optimizer, scheduler, {'metrics': metrics})
        state = torch.load(checkpoint, map_location='cpu', weights_only=False, mmap=True)
        restore_state(state, model, optimizer, scheduler)
    print(f'Smoke passed: {device}, BF16={bf16}, loss {loss:.3f}, eight validation pages, '
          f'checkpoint saved and reloaded.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('smoke', 'train', 'report'))
    parser.add_argument('--device', default='cuda', choices=('cuda', 'mps', 'cpu'))
    parser.add_argument('--batch-size', type=int, choices=(1, 2, 4, 8), default=4)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--fp32', action='store_true')
    parser.add_argument('--deadline', type=int, help='UTC Unix timestamp shared across resumes')
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.action == 'train' and not (args.deadline and 0 < args.deadline - time.time() <= 12 * 3600):
        parser.error('train requires a future --deadline, at most 12 hours away')
    if args.workers < 0:
        parser.error('--workers must be non-negative')
    if args.action == 'report':
        report(args.output)
        return
    device = device_for(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable. Check the Vast image, driver and PyTorch.')
    if device.type == 'cuda':
        torch.set_float32_matmul_precision('high')
    bf16 = device.type == 'cuda' and torch.cuda.is_bf16_supported() and not args.fp32

    small = json.loads(SMALL.read_text())
    split_hash = sha(SPLIT_FILE)
    if split_hash != small['identity']['validation_split_sha256'] or REVISION != small['identity']['human_revision']:
        raise ValueError('RUKOPYS human validation differs from the Small detector experiment.')
    human = pages_with_split()
    train, val = subset(human, 'train'), subset(human, 'val')
    silver = approved_pages(load_pages('silver'), MANIFEST)
    if (len(train), len(val), len(silver)) != (1197, 133, 1050):
        raise ValueError('Expected 1,197 human train, 133 human val and 1,050 reviewed silver pages.')
    if {p['file_name'] for p in human} & {p['file_name'] for p in silver}:
        raise ValueError('The reviewed silver pages overlap the human split.')
    roots = (split_root('train'), split_root('silver'))
    identity = dict(model=VARIANTS['rf-large'][0], model_revision=VARIANTS['rf-large'][1], size=SIZE, seed=SEED,
                    human_revision=REVISION, validation_split_sha256=split_hash, silver_revision=SILVER_TEST_REVISION,
                    human_annotations_sha256=sha(roots[0] / 'metadata.jsonl'),
                    silver_manifest_sha256=sha(MANIFEST), batch_size=args.batch_size, effective_batch=EFFECTIVE_BATCH,
                    workers=args.workers, device=str(device), bf16=bf16, torch_version=torch.__version__)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / 'run.lock').open('a') as lock:
        try:
            flock(lock, LOCK_EX | LOCK_NB)
        except BlockingIOError:
            parser.exit(1, 'An RF-DETR Large process already uses this output directory.\n')
        if args.action == 'smoke':
            smoke((train, silver, val), roots, args, device, bf16)
            return
        check_pages(human, image_root=roots[0])
        check_pages(silver, image_root=roots[1])
        parent = None
        for stage in STAGES:
            if (time.time() >= args.deadline
                    or not train_stage(stage, parent, (train, silver, val), roots, args, identity, device, bf16)):
                print('Training deadline reached. The latest complete epoch is resumable.', flush=True)
                break
            parent = args.output / stage / 'best'
        report(args.output)


if __name__ == '__main__':
    main()
