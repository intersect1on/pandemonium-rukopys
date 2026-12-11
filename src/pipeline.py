"""Page -> detector -> line crops -> TrOCR -> text in reading order."""
import gc
import math
from contextlib import nullcontext
from pathlib import Path

import jiwer
import torch
from PIL import Image

from cv import CLASSES, predict_pages, suppress_duplicates
from detectors import load_variant
from htr import clean_text, is_htr_line, snapshot

THRESHOLD = 0.55
NMS_IOU = 0.5


def detect(pages, checkpoint, threshold=THRESHOLD, device='gpu', *, image_root=None):
    """Detected regions per page (score >= threshold), top to bottom. Returns {file_name: [region, ...]}."""
    processor, model = load_variant('rf-small', checkpoint=checkpoint, device=device)
    raw = predict_pages(model, processor, pages, image_root=image_root)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    found = {}
    for p in suppress_duplicates(raw, NMS_IOU):
        regions = [dict(box=box, type=CLASSES[label], score=score)
                   for box, label, score in zip(p['boxes'], p['labels'], p['scores']) if score >= threshold]
        found[p['file_name']] = sorted(regions, key=lambda r: ((r['box'][1] + r['box'][3]) / 2, r['box'][0]))
    return found


@torch.no_grad()
def recognize(model, processor, images, batch_size=16, **decoding):
    device = next(model.parameters()).device
    model.eval()
    out = []
    for i in range(0, len(images), batch_size):
        pixels = processor(images=images[i:i + batch_size], return_tensors='pt').pixel_values
        with torch.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else nullcontext():
            ids = model.generate(pixels.to(device), use_cache=True, **decoding)
        out += processor.batch_decode(ids, skip_special_tokens=True)
    return [' '.join(t.split()) for t in out]


def transcribe(page, regions, model, processor, *, image_root=None, **decoding):
    """Adds `text` to every handwritten region (None for other types). Crops come from the raw image."""
    handwritten = [r for r in regions if r['type'] == 'handwritten']
    crops = []
    image_root = Path(image_root) if image_root is not None else snapshot() / 'train'
    with Image.open(image_root / page['file_name']) as source:
        for r in handwritten:
            x1, y1, x2, y2 = r['box']
            crop = source.crop((math.floor(x1), math.floor(y1), math.ceil(x2), math.ceil(y2))).convert('RGB')
            crop.thumbnail((1024, 1024))
            crops.append(crop)
    texts = iter(recognize(model, processor, crops, **decoding) if crops else [])
    return [r | dict(text=next(texts) if r['type'] == 'handwritten' else None) for r in regions]


def transcribe_page_vlm(
    page,
    regions,
    *,
    htr_vlm=None,
    non_hw_vlm=None,
    trocr=None,
    image_root=None,
    batch_size=8,
    bf16=True,
    **trocr_decoding,
):
    """Route detected regions to HTR (VLM or TrOCR), non-HW VLM, and empty image/graph outputs.

    `htr_vlm` and `non_hw_vlm` are optional `(model, processor, model_key)` tuples (can be the
    same tuple for a unified 5-type VLM). `trocr` is an optional `(model, processor)` tuple.
    """
    from vlm import EMPTY_TYPES, NON_HW_TYPES, predict_pil_crops

    image_root = Path(image_root) if image_root is not None else snapshot() / 'train'
    crops = {}
    with Image.open(image_root / page['file_name']) as source:
        for idx, r in enumerate(regions):
            if r['type'] in EMPTY_TYPES:
                continue
            x1, y1, x2, y2 = r['box']
            crops[idx] = source.crop((math.floor(x1), math.floor(y1), math.ceil(x2), math.ceil(y2))).convert('RGB')

    texts = {}
    hw_indices = [i for i, r in enumerate(regions) if r['type'] == 'handwritten']
    non_hw_indices = [i for i, r in enumerate(regions) if r['type'] in NON_HW_TYPES]

    if hw_indices:
        if htr_vlm is not None:
            m, p, k = htr_vlm
            preds = predict_pil_crops(m, p, k, [crops[i] for i in hw_indices], ['handwritten'] * len(hw_indices),
                                      batch_size=batch_size, bf16=bf16)
            texts.update(zip(hw_indices, preds))
        elif trocr is not None:
            m, p = trocr
            t_crops = []
            for i in hw_indices:
                c = crops[i].copy()
                c.thumbnail((1024, 1024))
                t_crops.append(c)
            preds = recognize(m, p, t_crops, **trocr_decoding)
            texts.update(zip(hw_indices, preds))

    if non_hw_indices and non_hw_vlm is not None:
        m, p, k = non_hw_vlm
        preds = predict_pil_crops(m, p, k, [crops[i] for i in non_hw_indices],
                                  [regions[i]['type'] for i in non_hw_indices], batch_size=batch_size, bf16=bf16)
        texts.update(zip(non_hw_indices, preds))

    out = []
    for i, r in enumerate(regions):
        if r['type'] in EMPTY_TYPES:
            out.append(r | dict(text=''))
        else:
            out.append(r | dict(text=texts.get(i)))
    return out


def reference_lines(page):
    """Eligible ground-truth lines in the same top-to-bottom order as the detections."""
    lines = [(r['bbox'], clean_text(r['text'])) for r in page['regions'] if is_htr_line(r)]
    lines = [(box, text) for box, text in lines if text]
    return [text for box, text in sorted(lines, key=lambda l: ((l[0][1] + l[0][3]) / 2, l[0][0]))]


def page_errors(reference, hypothesis):
    """Character edit operations: missed lines are deletions, extra predictions are insertions."""
    if not reference or not hypothesis:
        return len(reference) + len(hypothesis)
    m = jiwer.process_characters(reference, hypothesis)
    return m.substitutions + m.deletions + m.insertions
