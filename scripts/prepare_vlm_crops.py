"""Select screened extra silver pages for rare non-HW classes and export VLM crop manifests.

    # One-time (committed to Git as public page IDs only):
    uv run python scripts/prepare_vlm_crops.py select-extra-silver

    # Export crops + CSV manifests under data/vlm_crops/ (run on Vast.ai after sync --vlm-train):
    uv run python scripts/prepare_vlm_crops.py export
"""
import argparse
import csv
import json
import math
import random
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
from PIL import Image, ImageStat

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))

from cv import pages_with_split  # noqa: E402
from htr import SPLIT_FILE, clean_text, is_htr_line, load_pages, split_root  # noqa: E402
from prepare_silver_pool import PageScreen, approved_pages, fingerprint  # noqa: E402
from vlm import EXTRA_SILVER_MANIFEST, NON_HW_TYPES, VLM_CROP_DIR, clean_region_text  # noqa: E402

POOL_MANIFEST = ROOT / 'data/splits/silver_pool.csv'
SEED = 42
EXTRA_PRINTED_QUOTAS = dict(university=50, school=120, archive=80)
CYRILLIC = re.compile(r'[А-Яа-яІіЇїЄєҐґ]')


def has_clean_type(page, region_type):
    for r in page['regions']:
        if r['type'] == region_type and r.get('legibility') == 'legible':
            if clean_region_text(r.get('text', ''), region_type):
                return True
    return False


def screen_extra_page(screen, page):
    """Screen a candidate silver page for valid geometry, EXIF orientation, and zero near-dups."""
    name = page['file_name']
    if name in screen.blocked:
        return False
    boxes = [tuple(r['bbox']) for r in page['regions']]
    width, height = page['image_width'], page['image_height']
    if not boxes or len(set(boxes)) != len(boxes):
        return False
    if not all(0 <= x < r <= width and 0 <= y < b <= height for x, y, r, b in boxes):
        return False
    path = screen.image_root / name
    if not path.is_file():
        return False
    sig = fingerprint(path)
    if any((sig ^ h).bit_count() <= 5 for h in screen.hashes):
        return False
    with Image.open(path) as im:
        if im.size != (width, height) or im.getexif().get(274, 1) not in (0, 1):
            return False
    screen.blocked.add(name)
    screen.hashes.append(sig)
    return True


def select_extra_silver(manifest_out=EXTRA_SILVER_MANIFEST):
    """Build deterministic manifest of clean extra silver pages boosting rare table & printed crops."""
    silver = load_pages('silver')
    pool = approved_pages(silver, POOL_MANIFEST)
    screen = PageScreen()
    for page in pool:
        screen.reserve(page)

    pool_names = {p['file_name'] for p in pool}
    candidates = [p for p in silver if p['file_name'] not in pool_names]
    random.Random(SEED).shuffle(candidates)

    selected = []
    # 1. Take ALL clean extra silver pages containing at least one legible table.
    table_counts = Counter()
    for page in candidates:
        if has_clean_type(page, 'table') and screen_extra_page(screen, page):
            selected.append((Path(page['file_name']).stem, page['source'], 'table'))
            table_counts[page['source']] += 1

    # 2. Take balanced clean extra silver pages containing legible printed text.
    printed_counts = Counter()
    for page in candidates:
        src = page['source']
        if printed_counts[src] >= EXTRA_PRINTED_QUOTAS.get(src, 0):
            continue
        if has_clean_type(page, 'printed') and screen_extra_page(screen, page):
            selected.append((Path(page['file_name']).stem, src, 'printed'))
            printed_counts[src] += 1

    selected.sort(key=lambda row: (row[2], row[1], row[0]))
    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    with manifest_out.open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['page_id', 'source', 'reason'])
        writer.writerows(selected)
    print(f'Wrote {len(selected)} extra silver pages to {manifest_out}', flush=True)
    print(f'  table pages by source:   {dict(table_counts)}', flush=True)
    print(f'  printed pages by source: {dict(printed_counts)}', flush=True)


def load_extra_silver_pages(silver, manifest=EXTRA_SILVER_MANIFEST):
    if not manifest.is_file():
        return []
    by_id = {Path(p['file_name']).stem: p for p in silver}
    rows = list(csv.DictReader(manifest.open(encoding='utf-8', newline='')))
    pages = []
    for row in rows:
        page = by_id.get(row['page_id'])
        if page is None or page['source'] != row['source']:
            raise ValueError(f"Extra silver page missing or mismatched: {row['page_id']}")
        pages.append((page, row['reason']))
    return pages


def crop_box(image, bbox):
    x1, y1, x2, y2 = bbox
    w, h = image.size
    box = (max(0, math.floor(x1)), max(0, math.floor(y1)), min(w, math.ceil(x2)), min(h, math.ceil(y2)))
    if box[2] <= box[0] or box[3] <= box[1]:
        return None
    return image.crop(box).convert('RGB')


def save_crop(crop, path):
    if path.is_file():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    # Keep crisp resolution on disk (max 1600px side); VLM loader handles per-type pixel budgets.
    if max(crop.size) > 1600:
        crop = crop.copy()
        crop.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
    crop.save(path, format='JPEG', quality=95)


def export_non_hw_split(pages, image_root, out_dir, subdir, *, allowed_types=NON_HW_TYPES, origin=None, filter_blank=False):
    rows = []
    crop_dir = out_dir / subdir
    for page in pages:
        page_id = Path(page['file_name']).stem
        regions = []
        for idx, r in enumerate(page['regions']):
            rtype = r['type']
            if rtype not in allowed_types or r.get('legibility') != 'legible':
                continue
            target = clean_region_text(r.get('text', ''), rtype)
            if not target:
                continue
            x1, y1, x2, y2 = r['bbox']
            if (x2 - x1) < 4 or (y2 - y1) < 4:
                continue
            regions.append((idx, r, target))
        if not regions:
            continue
        with Image.open(image_root / page['file_name']) as im:
            for idx, r, target in regions:
                crop = crop_box(im, r['bbox'])
                if crop is None:
                    continue
                if filter_blank and ImageStat.Stat(crop.convert('L')).stddev[0] < 8:
                    continue
                rel = f'{subdir}/{page_id}_{idx:03d}.jpg'
                save_crop(crop, out_dir / rel)
                row = dict(
                    page_id=page_id,
                    region=idx,
                    source=page['source'],
                    region_type=r['type'],
                    language=r.get('language', ''),
                    crop_path=rel,
                    target=target,
                    width=crop.width,
                    height=crop.height,
                )
                if origin is not None:
                    row['silver_origin'] = origin
                rows.append(row)
    return pd.DataFrame(rows)


def export_htr_human(pages, image_root, out_dir, subdir, *, exact_val_compat=False):
    """Export human handwritten lines. `exact_val_compat=True` matches `src/htr.py` & TrOCR val 1-to-1."""
    rows = []
    for page in pages:
        page_id = Path(page['file_name']).stem
        regions = []
        for idx, r in enumerate(page['regions']):
            if not is_htr_line(r):
                continue
            target = clean_text(r['text']) if exact_val_compat else clean_region_text(r['text'], 'handwritten')
            if not target:
                continue
            regions.append((idx, r, target))
        if not regions:
            continue
        with Image.open(image_root / page['file_name']) as im:
            for idx, r, target in regions:
                crop = crop_box(im, r['bbox'])
                if crop is None:
                    continue
                rel = f'{subdir}/{page_id}_{idx:03d}.jpg'
                save_crop(crop, out_dir / rel)
                rows.append(dict(
                    page_id=page_id,
                    region=idx,
                    source=page['source'],
                    region_type='handwritten',
                    language='uk',
                    crop_path=rel,
                    target=target,
                    width=crop.width,
                    height=crop.height,
                ))
    return pd.DataFrame(rows)


def export_htr_silver_pool(pool_pages, image_root, out_dir, subdir):
    """Export reviewed silver pool handwritten lines with the same geometry filter as `prepare_silver_pool.py`
    plus our fixed strikeout cleaner (fixing the 2% `{...}` space-after-strikeout bug)."""
    rows = []
    for page in pool_pages:
        page_id = Path(page['file_name']).stem
        regions = []
        for idx, r in enumerate(page['regions']):
            if not is_htr_line(r):
                continue
            target = clean_region_text(r['text'], 'handwritten')
            x1, y1, x2, y2 = r['bbox']
            w, h = x2 - x1, y2 - y1
            if not target or not CYRILLIC.search(target):
                continue
            if not (4 <= len(target) <= 140 and h >= 10 and 2 <= w / h <= 80):
                continue
            regions.append((idx, r, target))
        if not regions:
            continue
        with Image.open(image_root / page['file_name']) as im:
            for idx, r, target in regions:
                crop = crop_box(im, r['bbox'])
                if crop is None:
                    continue
                if ImageStat.Stat(crop.convert('L')).stddev[0] < 12:
                    continue
                rel = f'{subdir}/{page_id}_{idx:03d}.jpg'
                save_crop(crop, out_dir / rel)
                rows.append(dict(
                    page_id=page_id,
                    region=idx,
                    source=page['source'],
                    region_type='handwritten',
                    language='uk',
                    crop_path=rel,
                    target=target,
                    width=crop.width,
                    height=crop.height,
                    silver_origin='pool',
                ))
    return pd.DataFrame(rows)


def export_all(out_dir=VLM_CROP_DIR, *, include_extra=True):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    human = pages_with_split()
    train_pages = [p for p in human if p['split'] == 'train']
    val_pages = [p for p in human if p['split'] == 'val']
    human_root = split_root('train')

    silver = load_pages('silver')
    silver_root = split_root('silver')
    pool_pages = approved_pages(silver, POOL_MANIFEST)

    print('Exporting human non-HW train/val crops...', flush=True)
    nh_train_h = export_non_hw_split(train_pages, human_root, out_dir, 'non_hw_human')
    nh_val_h = export_non_hw_split(val_pages, human_root, out_dir, 'non_hw_human')
    nh_train_h.to_csv(out_dir / 'non_hw_train_human.csv', index=False)
    nh_val_h.to_csv(out_dir / 'non_hw_val_human.csv', index=False)

    print('Exporting silver non-HW crops...', flush=True)
    nh_silver_parts = [export_non_hw_split(pool_pages, silver_root, out_dir, 'non_hw_silver', origin='pool', filter_blank=True)]
    if include_extra and EXTRA_SILVER_MANIFEST.is_file():
        extra_entries = load_extra_silver_pages(silver, EXTRA_SILVER_MANIFEST)
        table_pages = [p for p, reason in extra_entries if reason == 'table']
        printed_pages = [p for p, reason in extra_entries if reason == 'printed']
        if table_pages:
            nh_silver_parts.append(export_non_hw_split(
                table_pages, silver_root, out_dir, 'non_hw_silver',
                allowed_types=('table',), origin='extra', filter_blank=True,
            ))
        if printed_pages:
            nh_silver_parts.append(export_non_hw_split(
                printed_pages, silver_root, out_dir, 'non_hw_silver',
                allowed_types=('printed',), origin='extra', filter_blank=True,
            ))
    nh_silver = pd.concat(nh_silver_parts, ignore_index=True)
    nh_silver.to_csv(out_dir / 'non_hw_train_silver.csv', index=False)

    print('Exporting human + silver-pool HTR crops...', flush=True)
    htr_train_h = export_htr_human(train_pages, human_root, out_dir, 'htr_human', exact_val_compat=False)
    htr_val_h = export_htr_human(val_pages, human_root, out_dir, 'htr_human', exact_val_compat=True)
    htr_silver = export_htr_silver_pool(pool_pages, silver_root, out_dir, 'htr_silver')
    htr_train_h.to_csv(out_dir / 'htr_train_human.csv', index=False)
    htr_val_h.to_csv(out_dir / 'htr_val_human.csv', index=False)
    htr_silver.to_csv(out_dir / 'htr_train_silver.csv', index=False)

    summary = dict(
        non_hw_train_human=nh_train_h.groupby('region_type').size().to_dict(),
        non_hw_val_human=nh_val_h.groupby('region_type').size().to_dict(),
        non_hw_train_silver_all=nh_silver.groupby('region_type').size().to_dict(),
        non_hw_train_silver_by_origin={
            origin: g.groupby('region_type').size().to_dict()
            for origin, g in nh_silver.groupby('silver_origin')
        },
        htr_train_human=int(len(htr_train_h)),
        htr_val_human=int(len(htr_val_h)),
        htr_train_silver=int(len(htr_silver)),
    )
    (out_dir / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('select-extra-silver', 'export'))
    parser.add_argument('--output', type=Path, default=VLM_CROP_DIR)
    parser.add_argument('--pool-only', action='store_true', help='Skip extra silver table/printed pages on export')
    args = parser.parse_args()
    if args.action == 'select-extra-silver':
        select_extra_silver()
    else:
        export_all(args.output, include_extra=not args.pool_only)
