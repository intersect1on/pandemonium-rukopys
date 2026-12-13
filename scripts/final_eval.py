"""Final evaluation of the fine-tuned Qwen handwriting reader on the 1536 px detector.

    prepare  local: write the list of crops to read for each job into data/final_eval/
    qwen     GPU server: sanity check, validation pages, then (only if Qwen beats TrOCR M) the test set
    trocr    local, after the configuration is frozen: 640 + TrOCR A and 1536 + TrOCR M on the test pages,
             and TrOCR A on the annotated test lines
    score    local: CER from the saved predictions

Test boxes come from the shared export (data/final_eval/test_boxes_*.json), so every system reads the same files.

Predictions are appended to results/final/<job>.jsonl after every batch, so an interrupted run continues where it stopped.
"""
import argparse
import io
import json
import math
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]

import pandas as pd
import torch
from PIL import Image

from htr import cer_interval, clean_text, is_htr_line, load_pages, split_root, wer
from pipeline import detect, page_errors, reference_lines
from vlm import char_edit_errors, load_vlm, normalize_prediction, predict_crops, resize_crop

DETECTOR = ROOT / 'models/rf-hires/rf-small-1536-seed42/best'
ADAPTER = ROOT / 'models/vlm-htr-qwen35-4b/human_polish/best'
THRESHOLD = 0.35
TROCR_M_VAL_CER = 0.1342  # page CER of TrOCR M on the same validation boxes
JOBS = ROOT / 'data/final_eval'
OUT = ROOT / 'results/final'
TROCR_DECODING = dict(num_beams=4, no_repeat_ngram_size=0, max_length=130)
# test system -> (job with the boxes, predictions file, TrOCR checkpoint)
SYSTEMS = {
    '640 + TrOCR A': ('test_pages_640', 'test_pages_640_trocr_a', ROOT / 'models/trocr-uk-baseline'),
    '1536 + TrOCR M': ('test_pages', 'test_pages_trocr_m', ROOT / 'models/trocr-uk-silver-human-M'),
    '1536 + Qwen': ('test_pages', 'test_pages', None),
}
LINES = {  # annotated test lines, no detector
    'Qwen': ('test_lines', 'test_lines', None),
    'TrOCR A': ('test_lines', 'test_lines_trocr_a', ROOT / 'models/trocr-uk-baseline'),
}
CHUNK_PAGES = 96  # pages are shuffled, so a cut-short run still covers a random sample of whole pages


def read_job(job):
    return json.loads((JOBS / f'{job}.json').read_text(encoding='utf-8'))


def read_predictions(job):
    path, found = OUT / f'{job}.jsonl', {}
    if path.is_file():
        for line in path.read_text(encoding='utf-8').splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:  # half-written last line after a crash
                continue
            found[row['id']] = row['text']
    return found


# ---------------------------------------------------------------- prepare (local)

def page_job(split, pages, regions_by_file):
    crops = []
    for page in pages:
        stem = Path(page['file_name']).stem
        regions = [r for r in regions_by_file[page['file_name']] if r['type'] == 'handwritten']
        crops += [dict(id=f'{stem}_{i:03d}', file=page['file_name'], box=r['box']) for i, r in enumerate(regions)]
    return dict(split=split, kind='page', crops=crops,
                sizes={p['file_name']: [p['image_width'], p['image_height']] for p in pages})


def prepare():
    from cv import pages_with_split, subset
    JOBS.mkdir(parents=True, exist_ok=True)
    val, test = subset(pages_with_split(), 'val'), load_pages('test')
    jobs = {}
    boxes_path = JOBS / 'boxes_val_pages.json'
    if not boxes_path.is_file():
        boxes_path.write_text(json.dumps(detect(val, DETECTOR, threshold=THRESHOLD, image_root=split_root('train'))))
    jobs['val_pages'] = page_job('train', val, json.loads(boxes_path.read_text()))
    for name, export in (('test_pages', 'test_boxes_1536_t0.35'), ('test_pages_640', 'test_boxes_640_t0.55')):
        shared = read_job(export)['pages'].values()
        jobs[name] = page_job('test', test, {p['file_name']: p['regions'] for p in shared})
    jobs['val_pages']['references'] = {p['file_name']: ' '.join(reference_lines(p)) for p in val}

    lines = [dict(id=f"{Path(p['file_name']).stem}_{i:03d}", file=p['file_name'], box=r['bbox'])
             for p in test for i, r in enumerate(p['regions']) if is_htr_line(r) and clean_text(r['text'])]
    jobs['test_lines'] = dict(split='test', kind='line', crops=lines, sizes=jobs['test_pages']['sizes'])

    saved = pd.read_csv(ADAPTER / 'val_predictions_htr.csv', keep_default_na=False).sample(64, random_state=42)
    by_file = {Path(p['file_name']).stem: p for p in val}
    sanity = [dict(id=f'{r.page_id}_{r.region:03d}', file=by_file[r.page_id]['file_name'],
                   box=by_file[r.page_id]['regions'][r.region]['bbox'], expected=r.prediction)
              for r in saved.itertuples()]
    jobs['sanity'] = dict(split='train', kind='line', crops=sanity, sizes=jobs['val_pages']['sizes'])
    for name, job in jobs.items():
        (JOBS / f'{name}.json').write_text(json.dumps(job, ensure_ascii=False), encoding='utf-8')
        print(f"{name}: {len(job['crops']):,} crops on {len({c['file'] for c in job['crops']})} pages")


# ---------------------------------------------------------------- qwen (server)

def cut_page(task):
    """Cut one page's crops exactly as the earlier evaluations did, and store them without further loss."""
    from prepare_vlm_crops import crop_box, save_crop
    image_path, size, kind, crops, folder = task
    todo = [c for c in crops if not (folder / f"{c['id']}.png").is_file()]
    if not todo:
        return
    with Image.open(image_path) as page:
        if list(page.size) != size:
            raise ValueError(f'{image_path}: size {page.size}, expected {size}')
        page = page.convert('RGB')
        for c in todo:
            if kind == 'line':  # annotated lines went through a JPEG file
                jpg = folder / f"{c['id']}.jpg"
                save_crop(crop_box(page, c['box']), jpg)
                with Image.open(jpg) as im:
                    crop = resize_crop(im, 'handwritten')
            else:
                x1, y1, x2, y2 = c['box']
                crop = resize_crop(page.crop((math.floor(x1), math.floor(y1), math.ceil(x2), math.ceil(y2))), 'handwritten')
            tmp = folder / f"{c['id']}.tmp"
            crop.save(tmp, format='PNG', compress_level=1)
            tmp.rename(folder / f"{c['id']}.png")


def cut_crops(name, job):
    folder = JOBS / 'crops' / name
    folder.mkdir(parents=True, exist_ok=True)
    root, by_file = split_root(job['split']), {}
    for c in job['crops']:
        by_file.setdefault(c['file'], []).append(c)
    tasks = [(root / f, job['sizes'][f], job['kind'], crops, folder) for f, crops in by_file.items()]
    with ProcessPoolExecutor(min(8, os.cpu_count())) as pool:
        list(pool.map(cut_page, tasks, chunksize=4))
    return folder


def ordered_chunks(crops, folder, done):
    files = sorted({c['file'] for c in crops})
    random.Random(42).shuffle(files)

    def aspect(c):
        with Image.open(folder / f"{c['id']}.png") as im:
            return im.width / im.height

    for start in range(0, len(files), CHUNK_PAGES):
        part = set(files[start:start + CHUNK_PAGES])
        # similar line lengths together: less padding and fewer wasted decoding steps
        yield sorted((c for c in crops if c['file'] in part and c['id'] not in done), key=aspect, reverse=True)


def read_batch(reader, batch, folder):
    processor, model = reader
    frame = pd.DataFrame(dict(crop_path=[f"{c['id']}.png" for c in batch], region_type='handwritten'))
    return predict_crops(model, processor, 'qwen35-4b', frame, folder, batch_size=len(batch), log_every=0)


def run_job(name, reader, batch_size):
    job = read_job(name)
    folder = cut_crops(name, job)
    done = set(read_predictions(name))
    total, start, fresh = len(job['crops']), time.time(), 0
    print(f'{name}: {total - len(done):,} of {total:,} crops to read', flush=True)
    with (OUT / f'{name}.jsonl').open('a', encoding='utf-8') as out:
        out.write('\n')  # separates a half-written line left by a crash
        for chunk in ordered_chunks(job['crops'], folder, done):
            i = 0
            while i < len(chunk):
                batch = chunk[i:i + batch_size]
                try:
                    texts = read_batch(reader, batch, folder)
                except torch.OutOfMemoryError:
                    if batch_size == 1:
                        raise
                    batch_size //= 2
                    print(f'out of memory, batch size is now {batch_size}', flush=True)
                    torch.cuda.empty_cache()
                    continue
                for c, text in zip(batch, texts):
                    out.write(json.dumps(dict(id=c['id'], text=text), ensure_ascii=False) + '\n')
                out.flush()
                os.fsync(out.fileno())
                i += len(batch)
                fresh += len(batch)
                speed = fresh / (time.time() - start)
                left = (total - len(done) - fresh) / speed / 60
                print(f'{name}: {len(done) + fresh:,}/{total:,}, {speed:.1f} crops/s, {left:.0f} min left', flush=True)
    missing = {c['id'] for c in job['crops']} - set(read_predictions(name))
    if missing:
        raise RuntimeError(f'{name}: {len(missing)} crops have no prediction')
    return batch_size


def page_text(job, texts):
    lines = {f: [] for f in job['sizes']}
    for c in job['crops']:  # already in reading order
        text = normalize_prediction(texts[c['id']], 'handwritten')  # same normalization for every reader
        if text:
            lines[c['file']].append(text)
    return {f: ' '.join(t) for f, t in lines.items()}


def page_cer(job, texts):
    hyp = page_text(job, texts)
    refs = job['references']
    return sum(page_errors(refs[f], hyp[f]) for f in refs) / sum(map(len, refs.values()))


def qwen(args):
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_float32_matmul_precision('high')
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError('This GPU has no BF16 support')
    jobs = ['sanity', 'val_pages', 'test_pages'] + ([] if args.skip_lines else ['test_lines'])
    with ThreadPoolExecutor(1) as pool:  # cut crops while the model loads
        cutting = pool.submit(lambda: [cut_crops(n, read_job(n)) for n in jobs])
        processor, model = load_vlm('qwen35-4b', adapter=args.adapter, device='cuda')
        cutting.result()
    reader = (processor, model)
    batch = run_job('sanity', reader, args.batch_size)
    got, crops = read_predictions('sanity'), read_job('sanity')['crops']
    drift = sum(char_edit_errors(c['expected'], got[c['id']]) for c in crops) / sum(len(c['expected']) for c in crops)
    print(f'sanity: {drift:.2%} of characters differ from the earlier run, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB', flush=True)
    if drift > args.max_drift:
        raise RuntimeError('Output does not match the earlier run, stopping before the paid work')

    batch = run_job('val_pages', reader, batch)
    cer = page_cer(read_job('val_pages'), read_predictions('val_pages'))
    wins = cer < TROCR_M_VAL_CER
    (OUT / 'decision.json').write_text(json.dumps(dict(
        qwen_val_page_cer=cer, trocr_m_val_page_cer=TROCR_M_VAL_CER, selected='qwen' if wins else 'trocr-m',
        detector=str(DETECTOR.relative_to(ROOT)), threshold=THRESHOLD, nms_iou=0.5, batch_size=batch,
        gpu=torch.cuda.get_device_name()), indent=2))
    print(f'validation page CER: Qwen {cer:.4f}, TrOCR M {TROCR_M_VAL_CER}', flush=True)
    if not wins:
        print('TrOCR M stays the final reader, the test run is skipped', flush=True)
        return
    for name in jobs[2:]:
        batch = run_job(name, reader, batch)


# ---------------------------------------------------------------- trocr (local)

def trocr_crop(page, box, kind):
    if kind == 'line':  # as in cv.prepare_gt_crops
        crop = page.convert('RGB').crop(box)
        crop.thumbnail((1024, 1024))
        jpg = io.BytesIO()
        crop.save(jpg, format='JPEG', quality=95)
        return Image.open(jpg).convert('RGB')
    x1, y1, x2, y2 = box
    crop = page.crop((math.floor(x1), math.floor(y1), math.ceil(x2), math.ceil(y2))).convert('RGB')
    crop.thumbnail((1024, 1024))
    return crop


def trocr():
    """Baselines on test, with the crops and decoding used for TrOCR on validation."""
    from pipeline import recognize
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    if not (OUT / 'decision.json').is_file():
        raise SystemExit('The reader is not frozen yet (results/final/decision.json is missing)')
    for system, (job_name, output, checkpoint) in (SYSTEMS | LINES).items():
        if checkpoint is None:
            continue
        job, done, by_file = read_job(job_name), read_predictions(output), {}
        for c in job['crops']:
            if c['id'] not in done:
                by_file.setdefault(c['file'], []).append(c)
        if not by_file:
            continue
        model = VisionEncoderDecoderModel.from_pretrained(checkpoint).to('cuda')
        processor = TrOCRProcessor.from_pretrained(checkpoint)
        with (OUT / f'{output}.jsonl').open('a', encoding='utf-8') as out:
            out.write('\n')
            for index, (file, crops) in enumerate(by_file.items(), 1):
                with Image.open(split_root(job['split']) / file) as page:
                    page = page.convert('RGB')
                    images = [trocr_crop(page, c['box'], job['kind']) for c in crops]
                for c, text in zip(crops, recognize(model, processor, images, **TROCR_DECODING)):
                    out.write(json.dumps(dict(id=c['id'], text=text), ensure_ascii=False) + '\n')
                out.flush()
                if index % 10 == 0 or index == len(by_file):
                    print(f'{system}: {index}/{len(by_file)} pages', flush=True)
        del model
        torch.cuda.empty_cache()


# ---------------------------------------------------------------- score (local)

def score():
    report = {}
    systems = {'validation: 1536 + Qwen': ('val_pages', 'val_pages')} | {f'test: {k}': v[:2] for k, v in SYSTEMS.items()}
    for name, (job_name, output) in systems.items():
        job, texts = read_job(job_name), read_predictions(output)
        if any(c['id'] not in texts for c in job['crops']):
            print(f"{name}: incomplete ({len(texts):,}/{len(job['crops']):,}), not scored")
            continue
        records = {p['file_name']: p for p in load_pages(job['split'])}
        hyp, rows = page_text(job, texts), []
        for f in job['sizes']:
            ref = ' '.join(reference_lines(records[f]))
            rows.append(dict(page_id=Path(f).stem, source=records[f]['source'], chars=len(ref),
                             char_errors=page_errors(ref, hyp[f]), reference=ref, hypothesis=hyp[f]))
        report[name] = summarize(pd.DataFrame(rows), OUT / f'{output}.csv')
    records = {Path(p['file_name']).stem: p for p in load_pages('test')}
    for job_name, output, _ in LINES.values():
        job, texts = read_job(job_name), read_predictions(output)
        if any(c['id'] not in texts for c in job['crops']):
            print(f'{output}: incomplete, not scored')
            continue
        rows = []
        for c in job['crops']:
            stem, region = c['id'].rsplit('_', 1)
            ref = clean_text(records[stem]['regions'][int(region)]['text'])
            hyp = normalize_prediction(texts[c['id']], 'handwritten')
            rows.append(dict(page_id=stem, region=int(region), source=records[stem]['source'], chars=len(ref),
                             char_errors=char_edit_errors(ref, hyp), reference=ref, hypothesis=hyp))
        frame = pd.DataFrame(rows)
        report[output] = summarize(frame, OUT / f'{output}.csv') | dict(wer=wer(frame.reference.tolist(), frame.hypothesis.tolist()))
    (OUT / 'metrics.json').write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report, indent=2))


def summarize(frame, path):
    frame.to_csv(path, index=False)
    return dict(cer=frame.char_errors.sum() / frame.chars.sum(), ci95=[float(x) for x in cer_interval(frame)],
                by_source={s: g.char_errors.sum() / g.chars.sum() for s, g in frame.groupby('source')},
                pages=int(frame.page_id.nunique()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('action', choices=('prepare', 'qwen', 'trocr', 'score'))
    parser.add_argument('--adapter', type=Path, default=ADAPTER)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--max-drift', type=float, default=0.05)
    parser.add_argument('--skip-lines', action='store_true', help='Skip the annotated test lines')
    args = parser.parse_args()
    {'prepare': prepare, 'trocr': trocr, 'score': score}.get(args.action, lambda: qwen(args))()
