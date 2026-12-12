"""Detector diagnostics on the 133 human validation pages: bootstrap metrics, failure taxonomy, threshold and padding sweeps.

Usage (from the repository root):
    uv run python scripts/detector_diagnostics.py                       # default detectors, TrOCR A and M
    uv run python scripts/detector_diagnostics.py --detector ema640=models/rf-hires/s640/best --no-cer

The first detector is the reference for paired bootstrap differences. Raw predictions and TrOCR outputs are cached
in the output directory, so reruns with more detectors only pay for the new ones.
"""
import argparse
import contextlib
import gc
import hashlib
import io
import json
import math
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

import numpy as np
import pandas as pd
import torch
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from cv import CLASSES, detection_metrics, device_for, match_boxes, pages_with_split, predict_pages, subset, suppress_duplicates
from detectors import load_variant
from htr import ROOT, SPLIT_FILE, clean_text, is_htr_line, split_root
from pipeline import NMS_IOU, THRESHOLD, page_errors, recognize, reference_lines

OUTPUT = ROOT / 'results/cv/diagnostics'
DETECTORS = {
    'small-refined': ROOT / 'models/rf-small-refined/best',
    'large-human': ROOT / 'models/rf-large/human/best',
    'large-human_finish': ROOT / 'models/rf-large/human_finish/best',
}
RECOGNIZERS = {'A': ROOT / 'models/trocr-uk-baseline', 'M': ROOT / 'models/trocr-uk-silver-human-M'}
DECODING = dict(num_beams=4, no_repeat_ngram_size=0, max_length=130)
THRESHOLDS = (.30, .35, .40, .45, .50, .55, .60)
PADS = (0., .05, .10)  # vertical padding as a fraction of box height, each side
RELIABLE = ('formula', 'table', 'annotation')
MISS_KINDS = ('wrong_class', 'merged', 'split', 'edge_iou_25_50', 'assignment', 'weak_overlap', 'no_overlap')
EXTRA_KINDS = ('merged', 'fragment', 'duplicate', 'edge_iou_25_50', 'ineligible_handwriting', 'other_class_region',
               'background')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pairwise(a, b):
    """IoU, intersection over area(a) and intersection over area(b) for xyxy boxes."""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    inter = np.maximum(0, np.minimum(a[:, None, 2:], b[None, :, 2:]) - np.maximum(a[:, None, :2], b[None, :, :2])).prod(2)
    area_a, area_b = (a[:, 2:] - a[:, :2]).prod(1)[:, None], (b[:, 2:] - b[:, :2]).prod(1)[None, :]
    return inter / np.maximum(area_a + area_b - inter, 1e-9), inter / np.maximum(area_a, 1e-9), inter / np.maximum(area_b, 1e-9)


def filtered(raw, threshold):
    """Pipeline filtering: class-wise NMS on all predictions, then the score threshold."""
    out = []
    for pred in suppress_duplicates(raw, NMS_IOU):
        keep = [i for i, s in enumerate(pred['scores']) if s >= threshold]
        out.append({k: [pred[k][i] for i in keep] for k in ('boxes', 'labels', 'scores')} | dict(file_name=pred['file_name']))
    return out


def raw_predictions(name, checkpoint, val, device, cache):
    path = cache / f'raw_{name}.json'
    weights = sha(Path(checkpoint) / 'model.safetensors')
    if path.exists():
        saved = json.loads(path.read_text())
        if saved['weights_sha256'] == weights and saved['split_sha256'] == sha(SPLIT_FILE):
            return saved['predictions']
    print(f'{name}: predicting {len(val)} validation pages', flush=True)
    processor, model = load_variant('rf-small', checkpoint, None, device)
    predictions = predict_pages(model, processor, val)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    path.write_text(json.dumps(dict(checkpoint=str(checkpoint), weights_sha256=weights, split_sha256=sha(SPLIT_FILE),
                                    size={k: v for k, v in dict(processor.size).items() if v is not None}, predictions=predictions)))
    return predictions


def page_counts(page, pred):
    """Per-page line counts at the pipeline filter (same definitions as train_silver_detector.fixed_filter)."""
    gt = [r['bbox'] for r in page['regions'] if is_htr_line(r) and clean_text(r['text'])]
    boxes = [b for b, label in zip(pred['boxes'], pred['labels']) if CLASSES[label] == 'handwritten']
    return dict(eligible=len(gt), predicted=len(boxes), matched=len(match_boxes(boxes, gt)),
                tight=len(match_boxes(boxes, gt, threshold=.75)))


def taxonomy(page, pred):
    """Classify every missed eligible line and every unmatched handwritten prediction on one page."""
    regions = page['regions']
    eligible = [i for i, r in enumerate(regions) if is_htr_line(r) and clean_text(r['text'])]
    hw_gt = [i for i, r in enumerate(regions) if r['type'] == 'handwritten']
    hw = [i for i, label in enumerate(pred['labels']) if CLASSES[label] == 'handwritten']
    other = [i for i, label in enumerate(pred['labels']) if CLASSES[label] != 'handwritten']
    gt_boxes = [regions[i]['bbox'] for i in eligible]
    hw_boxes = [pred['boxes'][i] for i in hw]
    matches = match_boxes(hw_boxes, gt_boxes)
    matched_gt, matched_pred = {g for _, g, _ in matches}, {p for p, _, _ in matches}
    misses, extras = [], []
    iou_hw, ioa_pred, ioa_gt = pairwise(hw_boxes, gt_boxes) if hw_boxes and gt_boxes else (np.zeros((len(hw), len(eligible))),) * 3
    # predictions spanning two or more handwritten regions of any eligibility
    if hw_boxes and hw_gt:
        _, _, cover_all = pairwise(hw_boxes, [regions[i]['bbox'] for i in hw_gt])
        spans = (cover_all >= .5).sum(1)
    else:
        spans = np.zeros(len(hw), int)
    for g in range(len(eligible)):
        if g in matched_gt:
            continue
        box = gt_boxes[g]
        kind = None
        if other:
            iou_other, _, _ = pairwise(box, [pred['boxes'][i] for i in other])
            if iou_other.max() >= .5:
                kind = 'wrong_class'
        column = iou_hw[:, g] if len(hw) else np.zeros(0)
        if kind is None and len(hw):
            covering = (ioa_gt[:, g] >= .5) & (spans >= 2)
            inside = ioa_pred[:, g] >= .5
            if covering.any():
                kind = 'merged'
            elif inside.sum() >= 2 or (inside.sum() == 1 and ioa_gt[inside, g].sum() < .5):
                kind = 'split'
            elif column.max() >= .5:
                kind = 'assignment'
            elif column.max() >= .25:
                kind = 'edge_iou_25_50'
        if kind is None:
            best = column.max() if len(column) else 0.
            if other:
                best = max(best, iou_other.max())
            kind = 'weak_overlap' if best >= .1 else 'no_overlap'
        misses.append(dict(kind=kind, box=box, height=box[3] - box[1]))
    all_gt = [r['bbox'] for r in regions]
    for p in range(len(hw)):
        if p in matched_pred:
            continue
        box = hw_boxes[p]
        kind = 'background'
        if all_gt:
            iou_all, ioa_p_all, _ = pairwise(box, all_gt)
            iou_all, ioa_p_all = iou_all[0], ioa_p_all[0]
        if spans[p] >= 2:
            kind = 'merged'
        elif len(eligible) and iou_hw[p].max() >= .5:
            kind = 'duplicate'
        elif len(eligible) and iou_hw[p].max() >= .25:
            kind = 'edge_iou_25_50'
        elif len(eligible) and ioa_pred[p].max() >= .5:
            kind = 'fragment'
        elif all_gt and iou_all.max() >= .5 or all_gt and ioa_p_all.max() >= .5:
            j = int(np.argmax(np.maximum(iou_all, ioa_p_all)))
            kind = 'ineligible_handwriting' if regions[j]['type'] == 'handwritten' else 'other_class_region'
        extras.append(dict(kind=kind, box=box, score=pred['scores'][hw[p]]))
    return misses, extras


def coco_ap(pages, predictions, draw, classes):
    """COCO AP over the pages in `draw` (indices may repeat: each draw gets its own image id)."""
    names = list(classes)
    images, annotations, detections = [], [], []
    for image_id, i in enumerate(draw):
        page, pred = pages[i], predictions[i]
        images.append(dict(id=image_id, width=page['image_width'], height=page['image_height']))
        for r in page['regions']:
            if r['type'] in names:
                x1, y1, x2, y2 = r['bbox']
                annotations.append(dict(id=len(annotations) + 1, image_id=image_id, category_id=names.index(r['type']) + 1,
                                        bbox=[x1, y1, x2 - x1, y2 - y1], area=(x2 - x1) * (y2 - y1), iscrowd=0))
        for box, label, score in zip(pred['boxes'], pred['labels'], pred['scores']):
            if CLASSES[label] in names:
                x1, y1, x2, y2 = box
                detections.append(dict(image_id=image_id, category_id=names.index(CLASSES[label]) + 1,
                                       bbox=[x1, y1, x2 - x1, y2 - y1], score=score))
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO()
        coco.dataset = dict(images=images, annotations=annotations,
                            categories=[dict(id=i + 1, name=n) for i, n in enumerate(names)])
        coco.createIndex()
        evaluator = COCOeval(coco, coco.loadRes(detections), 'bbox')
        evaluator.evaluate()
        evaluator.accumulate()
    precision = evaluator.eval['precision'][:, :, :, 0, -1]
    return {n: float(precision[:, :, k][precision[:, :, k] >= 0].mean()) if (precision[:, :, k] >= 0).any() else None
            for k, n in enumerate(names)}


def interval(values):
    low, high = np.percentile(values, [2.5, 97.5])
    return [float(low), float(high)]


def detection_report(val, raws, args):
    rng = np.random.default_rng(42)
    draws_ap = rng.integers(0, len(val), (args.boot_ap, len(val)))
    draws = rng.integers(0, len(val), (args.boot, len(val)))
    names = list(raws)
    reference = names[0]
    report, failure_rows, sweep_rows = {}, [], []
    boot_ap, counts_by = {}, {}
    for name, raw in raws.items():
        metrics = detection_metrics(val, raw)
        filt = filtered(raw, THRESHOLD)
        counts = pd.DataFrame([page_counts(p, f) for p, f in zip(val, filt)])
        counts_by[name] = counts
        print(f'{name}: bootstrapping handwritten AP ({args.boot_ap} draws)', flush=True)
        cached = args.output / f'boot_ap_{name}_{args.boot_ap}.npy'
        if cached.exists() and cached.stat().st_mtime >= (args.output / f'raw_{name}.json').stat().st_mtime:
            boot_ap[name] = np.load(cached)
        else:
            boot_ap[name] = np.array([coco_ap(val, raw, d, ['handwritten'])['handwritten'] for d in draws_ap])
            np.save(cached, boot_ap[name])
        totals = counts.sum()
        cov = counts[['matched', 'eligible']].to_numpy()[draws].sum(1)
        extra = (counts.predicted - counts.matched).to_numpy()[draws].sum(1)
        report[name] = dict(
            mAP=metrics['mAP'], AP_by_type=metrics['AP_by_type'],
            reliable_nonHW_AP=float(np.mean([metrics['AP_by_type'][c] for c in RELIABLE])),
            handwritten_AP=metrics['AP_by_type']['handwritten'], handwritten_AP_95=interval(boot_ap[name]),
            handwritten_coverage=float(totals.matched / totals.eligible), handwritten_coverage_95=interval(cov[:, 0] / cov[:, 1]),
            missed_lines=int(totals.eligible - totals.matched), unmatched_predictions=int(totals.predicted - totals.matched),
            unmatched_predictions_95=interval(extra), tight_matches=int(totals.tight))
        for page, f in zip(val, filt):
            misses, extras = taxonomy(page, f)
            for m in misses:
                failure_rows.append(dict(detector=name, page_id=Path(page['file_name']).stem, source=page['source'],
                                         error='missed', kind=m['kind'], box=m['box'], height=m['height']))
            for e in extras:
                failure_rows.append(dict(detector=name, page_id=Path(page['file_name']).stem, source=page['source'],
                                         error='extra', kind=e['kind'], box=e['box'], score=e['score']))
        for threshold in THRESHOLDS:
            c = pd.DataFrame([page_counts(p, f) for p, f in zip(val, filtered(raw, threshold))]).sum()
            sweep_rows.append(dict(detector=name, threshold=threshold, coverage=c.matched / c.eligible,
                                   missed=int(c.eligible - c.matched), extras=int(c.predicted - c.matched),
                                   tight=int(c.tight)))
    for name in names[1:]:
        base, other = counts_by[reference], counts_by[name]
        diff_cov = (other.matched.to_numpy()[draws].sum(1) / other.eligible.to_numpy()[draws].sum(1)
                    - base.matched.to_numpy()[draws].sum(1) / base.eligible.to_numpy()[draws].sum(1))
        diff_extra = ((other.predicted - other.matched).to_numpy()[draws].sum(1)
                      - (base.predicted - base.matched).to_numpy()[draws].sum(1))
        report[name]['vs_reference'] = dict(
            reference=reference, handwritten_AP_diff=report[name]['handwritten_AP'] - report[reference]['handwritten_AP'],
            handwritten_AP_diff_95=interval(boot_ap[name] - boot_ap[reference]),
            coverage_diff=report[name]['handwritten_coverage'] - report[reference]['handwritten_coverage'],
            coverage_diff_95=interval(diff_cov),
            unmatched_diff=report[name]['unmatched_predictions'] - report[reference]['unmatched_predictions'],
            unmatched_diff_95=interval(diff_extra))
    return report, pd.DataFrame(failure_rows), pd.DataFrame(sweep_rows)


def crops_for(page, boxes, pad):
    out = []
    with Image.open(split_root('train') / page['file_name']) as source:
        for x1, y1, x2, y2 in boxes:
            dy = (y2 - y1) * pad
            y1, y2 = max(0, y1 - dy), min(page['image_height'], y2 + dy)
            crop = source.crop((math.floor(x1), math.floor(y1), math.ceil(x2), math.ceil(y2))).convert('RGB')
            crop.thumbnail((1024, 1024))
            out.append(crop)
    return out


def transcriptions(name, raw, val, recognizer, pad, cache, model_cache, device):
    """TrOCR text for every handwritten box that survives NMS at the lowest swept threshold."""
    path = cache / f'trocr_{name}_{recognizer}_pad{pad:.2f}.json'
    if path.exists():
        return json.loads(path.read_text())
    if recognizer not in model_cache:
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel
        model_cache.clear()
        gc.collect()
        torch.cuda.empty_cache()
        model_cache[recognizer] = (VisionEncoderDecoderModel.from_pretrained(RECOGNIZERS[recognizer]).to(device),
                                   TrOCRProcessor.from_pretrained(RECOGNIZERS[recognizer]))
    model, processor = model_cache[recognizer]
    texts = {}
    for index, (page, pred) in enumerate(zip(val, filtered(raw, min(THRESHOLDS))), 1):
        boxes = [b for b, label in zip(pred['boxes'], pred['labels']) if CLASSES[label] == 'handwritten']
        result = recognize(model, processor, crops_for(page, boxes, pad), **DECODING) if boxes else []
        texts[page['file_name']] = [dict(box=b, text=t) for b, t in zip(boxes, result)]
        if index % 10 == 0 or index == len(val):
            print(f'TrOCR {recognizer} on {name} (pad {pad:.2f}): {index}/{len(val)} pages', flush=True)
    path.write_text(json.dumps(texts, ensure_ascii=False))
    gc.collect()
    torch.cuda.empty_cache()
    return texts


def page_cer_rows(val, raw, texts, threshold):
    rows = []
    for page, pred in zip(val, filtered(raw, threshold)):
        lookup = {tuple(t['box']): t['text'] for t in texts[page['file_name']]}
        hw = [(b, s) for b, label, s in zip(pred['boxes'], pred['labels'], pred['scores']) if CLASSES[label] == 'handwritten']
        hw.sort(key=lambda bs: ((bs[0][1] + bs[0][3]) / 2, bs[0][0]))
        hyp = ' '.join(t for t in (lookup[tuple(b)] for b, _ in hw) if t)
        ref = ' '.join(reference_lines(page))
        rows.append(dict(page_id=Path(page['file_name']).stem, source=page['source'], chars=len(ref),
                         char_errors=page_errors(ref, hyp)))
    return pd.DataFrame(rows)


def cer_report(val, raws, args, device):
    rng = np.random.default_rng(42)
    draws = rng.integers(0, len(val), (args.boot, len(val)))
    reference = next(iter(raws))
    rows, frames, model_cache = [], {}, {}
    for recognizer in args.recognizers:
        for name, raw in raws.items():
            pads = PADS if name == reference else (0.,)
            for pad in pads:
                texts = transcriptions(name, raw, val, recognizer, pad, args.output, model_cache, device)
                thresholds = sorted(THRESHOLDS, key=lambda t: t != THRESHOLD) if pad == 0 else (THRESHOLD,)
                for threshold in thresholds:
                    frame = page_cer_rows(val, raw, texts, threshold)
                    frames[(recognizer, name, pad, threshold)] = frame
                    e, c = frame.char_errors.to_numpy(), frame.chars.to_numpy()
                    sample = e[draws].sum(1) / c[draws].sum(1)
                    row = dict(recognizer=recognizer, detector=name, pad=pad, threshold=threshold,
                               page_CER=e.sum() / c.sum(), CER_95=interval(sample))
                    base = frames.get((recognizer, reference, 0., THRESHOLD))
                    if base is not None and (name, pad, threshold) != (reference, 0., THRESHOLD):
                        be, bc = base.char_errors.to_numpy(), base.chars.to_numpy()
                        row['diff_vs_reference'] = row['page_CER'] - be.sum() / bc.sum()
                        row['diff_95'] = interval(sample - be[draws].sum(1) / bc[draws].sum(1))
                    by_source = frame.groupby('source')[['char_errors', 'chars']].sum()
                    row['by_source'] = (by_source.char_errors / by_source.chars).round(4).to_dict()
                    rows.append(row)
                    frame.to_csv(args.output / f'page_cer_{recognizer}_{name}_pad{pad:.2f}_t{threshold:.2f}.csv', index=False)
    return rows


def md_table(frame):
    frame = frame.reset_index()
    header = ['/'.join(map(str, c)) if isinstance(c, tuple) else str(c) for c in frame.columns]
    rows = ['| ' + ' | '.join(header) + ' |', '|' + ' --- |' * len(header)]
    rows += ['| ' + ' | '.join(f'{v:.4f}' if isinstance(v, float) else str(v) for v in row) + ' |'
             for row in frame.itertuples(index=False)]
    return '\n'.join(rows)


def markdown(report, failures, sweep, cer):
    lines = ['# Detector diagnostics (133 human validation pages)', '',
             f'Pipeline filter: class-wise NMS {NMS_IOU}, score >= {THRESHOLD}. 95% intervals are page bootstraps; '
             f'differences are paired against `{next(iter(report))}`.', '', '## Detection', '',
             '| Detector | HW AP [95%] | ΔHW AP [95%] | Coverage [95%] | Missed | Extras [95%] | Tight@0.75 | '
             'formula/table/annotation AP | mAP |', '| --- | --- | --- | --- | ---: | --- | ---: | --- | ---: |']
    for name, r in report.items():
        d = r.get('vs_reference')
        delta = f'{d["handwritten_AP_diff"]:+.4f} [{d["handwritten_AP_diff_95"][0]:+.4f}, {d["handwritten_AP_diff_95"][1]:+.4f}]' if d else '—'
        ap = r['AP_by_type']
        lines.append(f'| {name} | {r["handwritten_AP"]:.4f} [{r["handwritten_AP_95"][0]:.3f}, {r["handwritten_AP_95"][1]:.3f}] | '
                     f'{delta} | {r["handwritten_coverage"]:.1%} [{r["handwritten_coverage_95"][0]:.1%}, '
                     f'{r["handwritten_coverage_95"][1]:.1%}] | {r["missed_lines"]} | {r["unmatched_predictions"]} '
                     f'[{r["unmatched_predictions_95"][0]:.0f}, {r["unmatched_predictions_95"][1]:.0f}] | {r["tight_matches"]} | '
                     f'{ap["formula"]:.3f} / {ap["table"]:.3f} / {ap["annotation"]:.3f} | {r["mAP"]:.4f} |')
    for error, kinds in (('missed', MISS_KINDS), ('extra', EXTRA_KINDS)):
        lines += ['', f'## {"Missed eligible lines" if error == "missed" else "Unmatched handwritten predictions"} '
                      f'at score {THRESHOLD}', '']
        part = failures[failures.error == error]
        table = part.groupby(['detector', 'source', 'kind']).size().unstack('kind', fill_value=0)
        table = table.reindex(columns=[k for k in kinds if k in table.columns])
        table['total'] = table.sum(1)
        totals = part.groupby(['detector', 'kind']).size().unstack('kind', fill_value=0)
        totals = totals.reindex(columns=table.columns[:-1], fill_value=0)
        totals['total'] = totals.sum(1)
        totals.index = pd.MultiIndex.from_tuples([(d, 'all') for d in totals.index], names=['detector', 'source'])
        lines.append(md_table(pd.concat([table, totals]).sort_index()))
    lines += ['', '## Threshold sweep (lines)', '',
              md_table(sweep.pivot(index='threshold', columns='detector', values=['missed', 'extras']))]
    if cer:
        lines += ['', '## Page CER', '', '| TrOCR | Detector | Pad | Threshold | Page CER [95%] | Δ vs reference [95%] |',
                  '| --- | --- | ---: | ---: | --- | --- |']
        for r in cer:
            delta = (f'{r["diff_vs_reference"]:+.4f} [{r["diff_95"][0]:+.4f}, {r["diff_95"][1]:+.4f}]'
                     if 'diff_vs_reference' in r else '—')
            lines.append(f'| {r["recognizer"]} | {r["detector"]} | {r["pad"]:.2f} | {r["threshold"]:.2f} | '
                         f'{r["page_CER"]:.4f} [{r["CER_95"][0]:.4f}, {r["CER_95"][1]:.4f}] | {delta} |')
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--detector', action='append', metavar='NAME=PATH',
                        help='detector checkpoint directory; repeatable; the first one is the paired reference')
    parser.add_argument('--recognizers', nargs='*', default=list(RECOGNIZERS), choices=list(RECOGNIZERS))
    parser.add_argument('--no-cer', action='store_true', help='skip TrOCR page CER')
    parser.add_argument('--boot', type=int, default=1000)
    parser.add_argument('--boot-ap', type=int, default=200, help='bootstrap draws for COCO handwritten AP (slow)')
    parser.add_argument('--device', default='gpu')
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    detectors = (dict(item.split('=', 1) for item in args.detector) if args.detector else
                 {k: str(v) for k, v in DETECTORS.items()})
    if args.detector and 'small-refined' not in detectors:
        detectors = {'small-refined': str(DETECTORS['small-refined'])} | detectors
    args.output.mkdir(parents=True, exist_ok=True)
    device = device_for(args.device)
    val = subset(pages_with_split(), 'val')
    if len(val) != 133:
        raise ValueError('Expected 133 human validation pages.')
    raws = {name: raw_predictions(name, path, val, device, args.output) for name, path in detectors.items()}
    for raw in raws.values():
        if [p['file_name'] for p in raw] != [p['file_name'] for p in val]:
            raise ValueError('Predictions do not follow the validation page order.')
    report, failures, sweep = detection_report(val, raws, args)
    failures.to_csv(args.output / 'failures.csv', index=False)
    sweep.to_csv(args.output / 'threshold_sweep.csv', index=False)
    cer = [] if args.no_cer else cer_report(val, raws, args, device)
    summary = dict(detectors=detectors, score_threshold=THRESHOLD, nms_iou=NMS_IOU, decoding=DECODING,
                   split_sha256=sha(SPLIT_FILE), detection=report, page_cer=cer)
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n')
    (args.output / 'report.md').write_text(markdown(report, failures, sweep, cer))
    print((args.output / 'report.md').read_text(), flush=True)


if __name__ == '__main__':
    main()
