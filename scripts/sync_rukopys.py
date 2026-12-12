"""Fetch the pinned RUKOPYS splits while reusing cached images."""
import argparse
import json
import os
import shlex
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('HF_XET_CACHE', str(ROOT / '.cache/huggingface/xet'))

from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from huggingface_hub.constants import HF_HUB_CACHE
from huggingface_hub.hf_api import RepoFile

sys.path.insert(0, str(ROOT / 'src'))
from htr import DATASET_ID, REVISION, SILVER_TEST_REVISION
from prepare_silver_pool import approved_pages

CACHE_NAME = 'datasets--' + DATASET_ID.replace('/', '--')
LOCAL_CACHE = ROOT / 'data/rukopys'


def token_from_env():
    token = os.environ.get('HF_TOKEN')
    env_file = ROOT / '.env'
    if token or not env_file.is_file():
        return token
    for line in env_file.read_text().splitlines():
        key, separator, value = line.strip().removeprefix('export ').partition('=')
        if separator and key.strip() == 'HF_TOKEN':
            return next(iter(shlex.split(value, comments=True)), None)
    return None


def split_complete(snapshot, split, expected, selected=None):
    metadata = snapshot / split / 'metadata.jsonl'
    if not metadata.is_file():
        return False
    pages = [json.loads(line) for line in metadata.open(encoding='utf-8')]
    names = {p['file_name'] for p in pages}
    names = names if selected is None else names & selected
    return len(names) == expected and all((snapshot / split / name).is_file() for name in names)


def sync_split(api, cache, download_cache, revision, split, expected, selected=None):
    snapshot = cache / 'snapshots' / revision
    if split_complete(snapshot, split, expected, selected):
        print(f'{split}: {expected:,} pages already present at {revision[:8]}', flush=True)
        return

    metadata = f'{split}/metadata.jsonl'
    image_paths = {f'{split}/{name}' for name in selected} if selected is not None else None
    if cache != LOCAL_CACHE:
        snapshot_download(DATASET_ID, repo_type='dataset', revision=revision, token=api.token,
                          allow_patterns=[metadata, *(sorted(image_paths) if image_paths is not None else
                                                     [f'{split}/images/*'])], max_workers=12)
        if not split_complete(snapshot, split, expected, selected):
            raise ValueError(f'{split}: pinned snapshot is incomplete')
        print(f'{split}: {expected:,} pages ready at {revision[:8]}', flush=True)
        return

    available = api.list_repo_tree(DATASET_ID, path_in_repo=split, recursive=True,
                                   repo_type='dataset', revision=revision)
    files = [f for f in available if isinstance(f, RepoFile)
             and (f.path == metadata or (f.path in image_paths if image_paths is not None else
                                         f.path.startswith(f'{split}/images/')))]
    if len(files) != expected + 1:
        raise ValueError(f'{split}: expected {expected} images and metadata, got {len(files)} files')

    missing = []
    for file in files:
        blob = cache / 'blobs' / (file.lfs.sha256 if file.lfs else file.blob_id)
        path = snapshot / file.path
        if path.is_file() and path.stat().st_size == file.size:
            continue
        if blob.is_file() and blob.stat().st_size == file.size:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.unlink(missing_ok=True)
            path.symlink_to(os.path.relpath(blob, path.parent))
        else:
            missing.append((file, path, blob))

    size = sum(f.size for f, _, _ in missing)
    print(f'{split}: downloading {len(missing):,} files ({size / 2**20:,.1f} MiB)', flush=True)

    def fetch(entry):
        file, path, blob = entry
        downloaded = Path(hf_hub_download(DATASET_ID, file.path, repo_type='dataset', revision=revision,
                                         cache_dir=download_cache, token=api.token))
        if downloaded.stat().st_size != file.size:
            raise ValueError(f'Unexpected file size: {file.path}')
        if blob.is_symlink() and not blob.exists():
            blob.unlink(missing_ok=True)
        try:
            os.link(downloaded.resolve(), blob)
        except FileExistsError:
            if blob.stat().st_size != file.size:
                raise ValueError(f'Unexpected cached file size: {file.path}')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.unlink(missing_ok=True)
        path.symlink_to(os.path.relpath(blob, path.parent))

    with ThreadPoolExecutor(max_workers=8) as workers:
        for index, _ in enumerate(workers.map(fetch, missing), 1):
            if index % 100 == 0:
                print(f'{split}: downloaded {index:,}/{len(missing):,} files', flush=True)
    if not split_complete(snapshot, split, expected, selected):
        raise ValueError(f'{split}: pinned snapshot is incomplete')
    print(f'{split}: {expected:,} pages ready at {revision[:8]}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--detector-train', action='store_true',
                        help='Fetch human train/val and reviewed silver images only')
    parser.add_argument('--human-only', action='store_true',
                        help='Fetch the 1,330 human train/val pages only (high-resolution detector runs)')
    parser.add_argument('--vlm-train', action='store_true',
                        help='Fetch human train/val, reviewed silver pool, and screened extra silver non-HW pages')
    args = parser.parse_args()
    api = HfApi(token=token_from_env())
    with TemporaryDirectory(dir=ROOT / 'data') as temporary:
        cache = LOCAL_CACHE if LOCAL_CACHE.is_dir() else Path(HF_HUB_CACHE) / CACHE_NAME
        sync_split(api, cache, temporary, REVISION, 'train', 1330)
        if args.human_only:
            pass
        elif args.detector_train or args.vlm_train:
            metadata = cache / 'snapshots' / SILVER_TEST_REVISION / 'silver/metadata.jsonl'
            if not metadata.is_file():
                metadata = Path(hf_hub_download(DATASET_ID, 'silver/metadata.jsonl', repo_type='dataset',
                                                revision=SILVER_TEST_REVISION, token=api.token))
            all_silver = [json.loads(line) for line in metadata.read_text().splitlines()]
            pages = approved_pages(all_silver, ROOT / 'data/splits/silver_pool.csv')
            selected = {page['file_name'] for page in pages}
            if args.vlm_train:
                extra_manifest = ROOT / 'data/splits/vlm_extra_silver.csv'
                if extra_manifest.is_file():
                    import csv
                    by_id = {Path(p['file_name']).stem: p['file_name'] for p in all_silver}
                    for row in csv.DictReader(extra_manifest.open(encoding='utf-8', newline='')):
                        if row['page_id'] in by_id:
                            selected.add(by_id[row['page_id']])
            sync_split(api, cache, temporary, SILVER_TEST_REVISION, 'silver', len(selected), selected)
        else:
            sync_split(api, cache, temporary, SILVER_TEST_REVISION, 'silver', 8930)
            sync_split(api, cache, temporary, SILVER_TEST_REVISION, 'test', 382)
