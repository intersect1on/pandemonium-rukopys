"""Export the two frozen RF-DETR systems in the reader's page-ID format."""
import argparse
import csv
import json
import time
from collections import Counter
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from detector_diagnostics import filtered, page_counts, pairwise, sha
from cv import CLASSES, detection_metrics, pages_with_split, predict_pages, subset
from detectors import load_variant
from htr import ROOT, REVISION, SILVER_TEST_REVISION, SPLIT_FILE, load_pages, split_root
from pipeline import NMS_IOU

RUNS = [
    ('small-refined', 'models/rf-small-refined/best', 640, 0.55),
    ('ema1536', 'models/rf-hires/rf-small-1536-seed42/best', 1536, 0.35),
]


def predictions(path, pages, image_root, checkpoint, size, split_hash):
    folder = ROOT / checkpoint
    identity = dict(checkpoint=checkpoint, weights_sha256=sha(folder / 'model.safetensors'),
                    split_sha256=split_hash, size=dict(height=size, width=size))
    if path.exists():
        saved = json.loads(path.read_text())
        if any(saved[k] != v for k, v in identity.items()):
            raise ValueError(f'Incompatible cached predictions in {path}')
    else:
        processor, model = load_variant('rf-small', folder)
        if processor.size != identity['size']:
            raise ValueError(f'Unexpected processor size: {processor.size}')
        start = time.perf_counter()
        inputs = [p | {'regions': []} for p in pages]
        raw = predict_pages(model, processor, inputs, image_root=image_root)
        saved = dict(**identity, predictions=raw, device=str(model.device),
                     seconds_per_page=(time.perf_counter() - start) / len(pages))
        path.write_text(json.dumps(saved, allow_nan=False))
    if [p['file_name'] for p in saved['predictions']] != [p['file_name'] for p in pages]:
        raise ValueError('Cached prediction order differs from the split')
    return saved


def ordered_pages(pages, selected):
    result = {}
    for page, pred in zip(pages, selected, strict=True):
        regions = [dict(box=b, type=CLASSES[c], score=s)
                   for b, c, s in zip(pred['boxes'], pred['labels'], pred['scores'], strict=True)]
        regions.sort(key=lambda r: ((r['box'][1] + r['box'][3]) / 2, r['box'][0]))
        name = page['file_name']
        result[Path(name).stem] = dict(file_name=name, source=page['source'], regions=regions)
    return result


def detection_f1(pages, selected):
    """UCU RUKOPYS detection track. Greedily match all region types by descending IoU."""
    matches = total = 0
    for page, pred in zip(pages, selected, strict=True):
        boxes = [r['bbox'] for r in page['regions']]
        total += len(boxes) + len(pred['boxes'])
        iou = pairwise(boxes, pred['boxes'])[0]
        pairs = zip(*(iou >= 0.5).nonzero())
        refs, preds = set(), set()
        for i, j in sorted(pairs, key=iou.__getitem__, reverse=True):
            if i not in refs and j not in preds:
                refs.add(i)
                preds.add(j)
        matches += len(refs)
    return 2 * matches / total


def evaluate(pages, raw, selected):
    ap = detection_metrics(pages, raw)
    types = detection_metrics(pages, selected, score_threshold=0)
    counts = Counter()
    for page, pred in zip(pages, selected, strict=True):
        counts.update(page_counts(page, pred))
    return dict(mAP=ap['mAP'], handwritten_AP=ap['AP_by_type']['handwritten'],
                type_macro_F1=types['type_macro_F1'], ucu_detection_F1=detection_f1(pages, selected),
                matched_coverage=types['matched_coverage'],
                eligible=counts['eligible'], handwritten_coverage=counts['matched'] / counts['eligible'],
                missed=counts['eligible'] - counts['matched'], extra=counts['predicted'] - counts['matched'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', choices=['val', 'test'])
    parser.add_argument('--export-only', action='store_true')
    args = parser.parse_args()
    split = args.split
    val = split == 'val'
    image_root = split_root('train' if val else 'test')
    pages = subset(pages_with_split(), 'val') if val else load_pages('test')
    if len(pages) != (133 if val else 382) or len({Path(p['file_name']).stem for p in pages}) != len(pages):
        raise ValueError('Unexpected split size or repeated page IDs')
    split_hash = sha(SPLIT_FILE if val else image_root / 'metadata.jsonl')
    cache = ROOT / '.cache/final' / split
    cache.mkdir(parents=True, exist_ok=True)
    files, rows = [], []
    for name, checkpoint, size, cutoff in RUNS:
        saved = predictions(cache / f'raw_{name}.json', pages, image_root, checkpoint, size, split_hash)
        raw = saved['predictions']
        selected = filtered(raw, cutoff)
        export = dict(split='v2.2 validation' if val else 'v3.0 test', checkpoint=checkpoint,
                      revision=REVISION if val else SILVER_TEST_REVISION, weights_sha256=saved['weights_sha256'],
                      score_threshold=cutoff, nms_iou=NMS_IOU, order='vertical centre, then left edge',
                      pages=ordered_pages(pages, selected))
        path = cache / f'{split}_boxes_{size}_t{cutoff:.2f}.json'
        path.write_text(json.dumps(export, allow_nan=False))
        files.append(path)
        print(path.name, len(pages), 'pages')
        if not args.export_only:
            row = dict(detector=name, size=size, threshold=cutoff, pages=len(pages),
                       **evaluate(pages, raw, selected), device=saved.get('device', ''),
                       seconds_per_page=saved.get('seconds_per_page', ''))
            rows.append({k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()})
            print(rows[-1])
    archive = cache.parent / f'{split}_detector_boxes.zip'
    with ZipFile(archive, 'w', ZIP_DEFLATED) as bundle:
        for path in files:
            bundle.write(path, path.name)
    print(archive)
    if rows:
        report = ROOT / 'results/cv/final' / f'{split}.csv'
        report.parent.mkdir(parents=True, exist_ok=True)
        with report.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)


if __name__ == '__main__':
    main()
