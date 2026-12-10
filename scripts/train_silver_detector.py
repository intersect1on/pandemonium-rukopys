"""Fine-tune supervised RF-DETR Small with the reviewed silver pool."""
import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from detectors import batch_loss, early_stopping, load_variant, optimizer_groups

import numpy as np
import pandas as pd
import torch

from cv import CLASSES, PageDataset, check_pages, collate_pages, detection_metrics, device_for, loader_for
from cv import match_boxes, pages_with_split
from cv import predict_pages, subset, suppress_duplicates
from htr import REVISION, ROOT, SILVER_TEST_REVISION, SPLIT_FILE, clean_text, is_htr_line, load_pages, split_root
from pipeline import NMS_IOU, THRESHOLD, page_errors, reference_lines, transcribe

BASELINE = ROOT / 'models/rf-small-refined'
RUN = ROOT / 'models/rf-small-silver'
MIXED_RUN = ROOT / 'models/rf-small-mixed'
POOL = ROOT / 'data/silver_pool/pages.jsonl'
MANIFEST = ROOT / 'data/splits/silver_pool.csv'
REPORT = ROOT / 'results/cv/rf-small-silver/comparison.json'
MIXED_REPORT = ROOT / 'results/cv/rf-small-mixed/comparison.json'
TROCR_A = ROOT / 'models/trocr-uk-baseline'
DECODING = dict(num_beams=4, no_repeat_ngram_size=0, max_length=130)
CONFIG = dict(seed=42, size=640, accumulation=4, lr_scale=.1, warmup_steps=100, patience=5, min_delta=.002)
MIXES = {'human75-silver25': 3, 'human50-silver50': 2, 'human-only': 4}


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2) + '\n')
    temporary.replace(path)


def experiment():
    split_hash = sha(SPLIT_FILE)
    baseline = json.loads((BASELINE / 'training.json').read_text())
    if baseline['split_sha256'] != split_hash or baseline['dataset_revision'] != REVISION:
        raise ValueError('The human validation split differs from the supervised run.')
    val = subset(pages_with_split(), 'val')
    if len(val) != 133:
        raise ValueError('Expected 133 human validation pages.')
    return val, dict(human_revision=REVISION, validation_split_sha256=split_hash,
                     supervised_weights_sha256=sha(BASELINE / 'best/model.safetensors'))


def silver_pages():
    pages = [json.loads(row) for row in POOL.read_text().splitlines()]
    ids = [(Path(p['file_name']).stem, p['source']) for p in pages]
    manifest = pd.read_csv(MANIFEST)
    upstream = {p['file_name']: p for p in load_pages('silver')}
    if (list(manifest.itertuples(index=False, name=None)) != ids
            or Counter(p['source'] for p in pages) != dict(archive=350, school=350, university=350)
            or len({page_id for page_id, _ in ids}) != len(ids)
            or any(p != upstream.get(p['file_name']) for p in pages)):
        raise ValueError('The pool must match the reviewed v3.0 manifest and supplied annotations.')
    return pages


def train_epoch(model, optimizer, scheduler, loader, epoch):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    count, accumulation = len(loader), CONFIG['accumulation']
    losses = []
    started = time.monotonic()
    for step, batch in enumerate(loader, 1):
        loss = batch_loss(model, batch)
        if not torch.isfinite(loss):
            raise RuntimeError(f'Non-finite training loss at epoch {epoch}, page {step}')
        group_size = min(accumulation, count - ((step - 1) // accumulation) * accumulation)
        (loss / group_size).backward()
        losses.append(loss.item())
        if step % accumulation == 0 or step == count:
            torch.nn.utils.clip_grad_norm_(model.parameters(), .1, error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
        if step == 1 or step % 100 == 0 or step == count:
            print(f'Epoch {epoch}, page {step}/{count}, loss {np.mean(losses[-100:]):.3f}, '
                  f'{(time.monotonic() - started) / 60:.1f} min', flush=True)
    return float(np.mean(losses))


def save_state(path, model, optimizer, scheduler, metadata):
    device = next(model.parameters()).device
    temporary = path.with_suffix('.tmp')
    torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                    rng=torch.get_rng_state(),
                    device_rng=torch.mps.get_rng_state() if device.type == 'mps' else
                    torch.cuda.get_rng_state(device) if device.type == 'cuda' else None,
                    metadata=metadata), temporary)
    temporary.replace(path)


def restore_state(state, model, optimizer, scheduler):
    model.load_state_dict(state['model'])
    optimizer.load_state_dict(state['optimizer'])
    scheduler.load_state_dict(state['scheduler'])
    torch.set_rng_state(state['rng'])
    device = next(model.parameters()).device
    if device.type == 'mps':
        torch.mps.set_rng_state(state['device_rng'])
    elif device.type == 'cuda':
        torch.cuda.set_rng_state(state['device_rng'], device)


def aligned_batches(pages, processor, image_root):
    batches = list(loader_for(pages, processor, image_root=image_root))
    for batch, page in zip(batches, pages, strict=True):
        labels = batch['labels'][0]
        x1, y1, x2, y2 = torch.tensor([r['bbox'] for r in page['regions']]).float().T
        expected = torch.stack([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], dim=1)
        expected /= torch.tensor([page['image_width'], page['image_height']] * 2)
        torch.testing.assert_close(labels['boxes'], expected, atol=2e-5, rtol=0)
        assert labels['class_labels'].tolist() == [CLASSES.index(r['type']) for r in page['regions']]
        assert batch['pixel_values'].shape == (1, 3, CONFIG['size'], CONFIG['size'])
    return batches


def sample_indices(size, count, epoch, seed):
    start = (epoch - 1) * count
    indices = []
    while len(indices) < count:
        cycle, offset = divmod(start + len(indices), size)
        order = np.random.default_rng(seed + cycle).permutation(size)
        indices.extend(order[offset:offset + count - len(indices)].tolist())
    return indices


def mixed_loader(dataset, epoch, config):
    human, silver = [len(part) for part in dataset.datasets]
    per_step = config['accumulation']
    human_count = config['human_per_step']
    steps = config['steps_per_epoch']
    seed = config['seed']
    human_ids = iter(sample_indices(human, human_count * steps, epoch, seed))
    silver_ids = iter(sample_indices(silver, (per_step - human_count) * steps, epoch, seed + 1000))
    rng = np.random.default_rng(seed + 2000 + epoch)
    order = []
    for _ in range(steps):
        group = [next(human_ids) for _ in range(human_count)]
        group += [human + next(silver_ids) for _ in range(per_step - human_count)]
        rng.shuffle(group)
        order.extend(group)
    return torch.utils.data.DataLoader(dataset, batch_size=1, sampler=order, collate_fn=collate_pages)


def training_status(history, config):
    epoch = history[-1]['epoch']
    waiting, stopped = early_stopping(history, config['patience'], config['min_delta'])
    if stopped and epoch >= config.get('min_epochs', 1):
        return 'early_stopped', waiting
    if epoch >= config.get('max_epochs', float('inf')):
        return 'complete', waiting
    return 'running', waiting


def train(device, *, smoke=False, mix=None):
    train_pages = silver_pages()
    image_root = split_root('silver')
    val, identity = experiment()
    config, run = CONFIG, RUN
    if mix:
        run = MIXED_RUN / mix
        run.mkdir(parents=True, exist_ok=True)
        config = CONFIG | dict(human_per_step=MIXES[mix], steps_per_epoch=300,
                               min_epochs=5, max_epochs=8, patience=4)
        human_pages = subset(pages_with_split(), 'train')
        human_root = split_root('train')
        if len(human_pages) != 1197 or {p['file_name'] for p in train_pages} & {
            p['file_name'] for p in human_pages + val
        }:
            raise ValueError('Expected 1,197 human training pages and a disjoint silver pool.')
        identity['human_annotations_sha256'] = sha(human_root / 'metadata.jsonl')
    identity.update(silver_revision=SILVER_TEST_REVISION, silver_manifest_sha256=sha(MANIFEST),
                    silver_annotations_sha256=sha(POOL), device=str(device), config=config)
    torch.manual_seed(config['seed'])
    processor, model = load_variant('rf-small', BASELINE / 'best', config['size'], device)
    groups = optimizer_groups('rf-small', model)
    for group in groups:
        group['lr'] *= config['lr_scale']
    optimizer = torch.optim.AdamW(groups, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=.1, total_iters=config['warmup_steps'])

    if smoke:
        samples = [next(p for p in train_pages if p['source'] == source)
                   for source in ('archive', 'school', 'university')]
        samples.append(max((p for p in train_pages if p not in samples), key=lambda p: len(p['regions'])))
        check_pages(samples, image_root=image_root)
        batches = aligned_batches(samples, processor, image_root)
        weight = model.class_embed.weight
        initial = weight.detach().cpu().clone()
        loss = train_epoch(model, optimizer, scheduler, batches, 'smoke')
        updated = weight.detach().cpu().clone()
        if torch.equal(initial, updated):
            raise RuntimeError('Smoke test did not update the classification head.')
        val = subset(val, 'val', limit=8)
        metrics = detection_metrics(val, predict_pages(model, processor, val))
        with TemporaryDirectory(dir=RUN) as directory:
            path = Path(directory) / 'smoke.pt'
            save_state(path, model, optimizer, scheduler, identity)
            state = torch.load(path, map_location='cpu', weights_only=False)
            restore_state(state, model, optimizer, scheduler)
            torch.testing.assert_close(weight.detach().cpu(), updated, atol=0, rtol=0)
            assert optimizer.state and scheduler.last_epoch == 1
        print(f'Smoke passed on {device}: {len(samples)} aligned pages, one optimizer update (loss {loss:.3f}), '
              f'{len(val)} validation pages (mAP {metrics["mAP"]:.4f}), checkpoint saved and restored.', flush=True)
        return

    if mix:
        dataset = torch.utils.data.ConcatDataset([
            PageDataset(human_pages, processor, human_root), PageDataset(train_pages, processor, image_root)
        ])
    checkpoints = sorted(run.glob('epoch-*.pt'))
    if checkpoints:
        state = torch.load(checkpoints[-1], map_location='cpu', weights_only=False)
        metadata = state['metadata']
        if metadata['identity'] != identity:
            raise ValueError('Data, baseline checkpoint, device or training settings changed since the saved run.')
        restore_state(state, model, optimizer, scheduler)
        del state
        history = metadata['history']
    else:
        if mix:
            print(check_pages(human_pages, image_root=human_root), flush=True)
        if not mix or MIXES[mix] < config['accumulation']:
            print(check_pages(train_pages, image_root=image_root), flush=True)
        print('Evaluating the supervised starting checkpoint', flush=True)
        metrics = detection_metrics(val, predict_pages(model, processor, val))
        history = [dict(epoch=0, epoch_complete=False, mAP=metrics['mAP'], AP50=metrics['AP50'])]
        print(f'Supervised validation: mAP {metrics["mAP"]:.4f}, AP50 {metrics["AP50"]:.4f}', flush=True)

    if mix:
        human_count = config['human_per_step'] * config['steps_per_epoch']
        silver_count = config['accumulation'] * config['steps_per_epoch'] - human_count
        print(f'{mix}: {human_count} human and {silver_count} silver page exposures per epoch', flush=True)
    print(f'RF-DETR Small {mix or "silver"}: {device}, {len(val)} validation pages; '
          f'head LR {groups[-1]["base_lr"] * config["lr_scale"]:g} after warmup', flush=True)
    while training_status(history, config)[0] == 'running':
        epoch = history[-1]['epoch'] + 1
        started = time.monotonic()
        if mix:
            loader = mixed_loader(dataset, epoch, config)
        else:
            order = np.random.default_rng(config['seed'] + epoch).permutation(len(train_pages))
            loader = loader_for([train_pages[i] for i in order], processor, image_root=image_root)
        loss = train_epoch(model, optimizer, scheduler, loader, epoch)
        predictions = predict_pages(model, processor, val)
        metrics = detection_metrics(val, predictions)
        history.append(dict(epoch=epoch, epoch_complete=True, train_loss=loss, mAP=metrics['mAP'],
                            AP50=metrics['AP50'], minutes=(time.monotonic() - started) / 60))
        if mix:
            _, coverage = fixed_filter(val, predictions)
            history[-1].update(handwritten_AP=metrics['AP_by_type']['handwritten'], **coverage)
        best = max(history[1:], key=lambda row: row['mAP'])
        status, waiting = training_status(history, config)
        metadata = dict(identity=identity, history=history, best_epoch=best['epoch'], status=status)
        last_path = run / f'epoch-{epoch:04d}.pt'
        best_path = run / f'epoch-{best["epoch"]:04d}.pt'
        save_state(last_path, model, optimizer, scheduler, metadata)
        write_json(run / 'training.json', metadata)
        for old in run.glob('epoch-*.pt'):
            if old not in (last_path, best_path):
                old.unlink()
        print(f'{mix or "silver"}: epoch {epoch} checkpoint saved in {history[-1]["minutes"]:.2f} min: '
              f'mAP {metrics["mAP"]:.4f}, AP50 {metrics["AP50"]:.4f}; best epoch {best["epoch"]}; '
              f'patience {waiting}/{config["patience"]}', flush=True)
        if mix:
            print(f'Handwritten coverage {coverage["handwritten_coverage"]:.1%}; '
                  f'IoU 0.75 matches {coverage["tight_matches"]}; unmatched {coverage["unmatched_predictions"]}', flush=True)

    state = torch.load(run / f'epoch-{metadata["best_epoch"]:04d}.pt', map_location='cpu', weights_only=False)
    model.load_state_dict(state['model'])
    model.save_pretrained(run / 'best')
    processor.save_pretrained(run / 'best')
    write_json(run / 'training.json', metadata)
    print(f'{mix or "silver"}: {metadata["status"]} at epoch {history[-1]["epoch"]}; '
          f'exported epoch {metadata["best_epoch"]}.', flush=True)


def fixed_filter(pages, raw):
    counts = Counter()
    found = {}
    for page, pred in zip(pages, suppress_duplicates(raw, NMS_IOU), strict=True):
        if page['file_name'] != pred['file_name']:
            raise ValueError('Predictions do not match validation pages.')
        regions = [dict(box=box, type=CLASSES[label], score=score)
                   for box, label, score in zip(pred['boxes'], pred['labels'], pred['scores']) if score >= THRESHOLD]
        found[page['file_name']] = sorted(regions, key=lambda r: ((r['box'][1] + r['box'][3]) / 2, r['box'][0]))
        gt = [r['bbox'] for r in page['regions'] if is_htr_line(r) and clean_text(r['text'])]
        boxes = [r['box'] for r in regions if r['type'] == 'handwritten']
        counts.update(eligible_lines=len(gt), predicted_lines=len(boxes), matched_lines=len(match_boxes(boxes, gt)),
                      tight_matches=len(match_boxes(boxes, gt, threshold=.75)))
    return found, dict(counts, handwritten_coverage=counts['matched_lines'] / counts['eligible_lines'],
                       unmatched_predictions=counts['predicted_lines'] - counts['matched_lines'],
                       missed_lines=counts['eligible_lines'] - counts['matched_lines'])


def compare(device, trocr=None, *, mixed=False):
    val, identity = experiment()
    report = dict(identity=identity, score_threshold=THRESHOLD, nms_iou=NMS_IOU, match_iou=.5, runs={})
    comparison = {'supervised': BASELINE, 'silver': RUN}
    if mixed:
        comparison.update({name: MIXED_RUN / name for name in MIXES})
    detections = {}
    for name, directory in comparison.items():
        checkpoint = directory / 'best'
        print(f'Validation comparison: {name}', flush=True)
        processor, model = load_variant('rf-small', checkpoint, CONFIG['size'], device)
        raw = predict_pages(model, processor, val)
        del model
        metrics = detection_metrics(val, raw)
        detections[name], coverage = fixed_filter(val, raw)
        report['runs'][name] = dict(mAP=metrics['mAP'], AP50=metrics['AP50'], AP_by_type=metrics['AP_by_type'],
                                   checkpoint=str(checkpoint.relative_to(ROOT)), **coverage)

    if trocr:
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel

        processor = TrOCRProcessor.from_pretrained(trocr)
        model = VisionEncoderDecoderModel.from_pretrained(trocr).to(device)
        report['recognizer'] = dict(checkpoint=trocr.name, decoding=DECODING)
        for name, found in detections.items():
            rows = []
            for index, page in enumerate(val, 1):
                ref = ' '.join(reference_lines(page))
                regions = transcribe(page, found[page['file_name']], model, processor, **DECODING)
                hyp = ' '.join(r['text'] for r in regions if r['text'])
                rows.append(dict(page_id=Path(page['file_name']).stem, source=page['source'],
                                 chars=len(ref), char_errors=page_errors(ref, hyp)))
                if index % 25 == 0 or index == len(val):
                    print(f'TrOCR A with {name}: {index}/{len(val)} pages', flush=True)
            frame = pd.DataFrame(rows)
            frame.to_csv((MIXED_RUN if mixed else RUN) / f'page_cer_{name}.csv', index=False)
            by_source = frame.groupby('source')[['char_errors', 'chars']].sum()
            report['runs'][name]['page_CER'] = frame.char_errors.sum() / frame.chars.sum()
            report['runs'][name]['page_CER_by_source'] = (by_source.char_errors / by_source.chars).to_dict()
    write_json(MIXED_REPORT if mixed else REPORT, report)
    columns = ['mAP', 'AP50', 'handwritten_coverage', 'tight_matches', 'unmatched_predictions']
    if trocr:
        columns.append('page_CER')
    print(pd.DataFrame.from_dict(report['runs'], orient='index')[columns].round(4).to_string(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('smoke', 'train', 'compare', 'train-mixed', 'compare-mixed'))
    parser.add_argument('--device', default='gpu', choices=('gpu', 'mps', 'cuda', 'cpu'))
    parser.add_argument('--trocr-a', type=Path)
    args = parser.parse_args()
    if args.trocr_a and not args.action.startswith('compare'):
        parser.error('--trocr-a requires an evaluation action')
    device = device_for(args.device)
    if device.type == 'mps' and not torch.backends.mps.is_available():
        parser.error('MPS is unavailable in this process')
    mixed = args.action.endswith('-mixed')
    directory = MIXED_RUN if mixed else RUN
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / 'run.lock').open('a') as lock:
        try:
            flock(lock, LOCK_EX | LOCK_NB)
        except BlockingIOError:
            parser.exit(1, f'Another detector process is running in {directory}.\n')
        if args.action.startswith('compare'):
            compare(device, args.trocr_a, mixed=mixed)
        elif mixed:
            for mix in MIXES:
                train(device, mix=mix)
            compare(device, mixed=True)
        else:
            train(device, smoke=args.action == 'smoke')
            if args.action == 'train':
                compare(device, TROCR_A if (TROCR_A / 'config.json').exists() else None)


if __name__ == '__main__':
    main()
