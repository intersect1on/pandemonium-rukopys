"""Recompute handwritten test page CER and paired differences from the three saved CSVs."""
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein

RESULTS = Path(__file__).resolve().parents[1] / 'results/final'
SYSTEMS = {
    '640 + TrOCR A': 'test_pages_640_trocr_a.csv',
    '1536 + TrOCR M': 'test_pages_trocr_m.csv',
    '1536 + Qwen': 'test_pages.csv',
}


def read_pages(path):
    pages = pd.read_csv(path, keep_default_na=False).set_index('page_id')
    if len(pages) != 382 or not pages.index.is_unique or '' in pages.index:
        raise ValueError(f'Expected 382 test pages in {path}')
    errors = [Levenshtein.distance(r.reference, r.hypothesis) for r in pages.itertuples()]
    if not (pages.chars == pages.reference.str.len()).all() or not (pages.char_errors == errors).all():
        raise ValueError(f'Inconsistent edit counts in {path}')
    return pages


def compare(folder=RESULTS):
    runs = {name: read_pages(folder / file) for name, file in SYSTEMS.items()}
    final = runs['1536 + Qwen']
    chars = final.chars.to_numpy()
    errors = {}
    print('System | Page CER | Archive | Dictation | School | University')
    for name, pages in runs.items():
        pages = pages.reindex(final.index)
        keys = ['source', 'reference']
        if not pages[keys].equals(final[keys]):
            raise ValueError(f'Page IDs, sources or references differ for {name}')
        errors[name] = pages.char_errors.to_numpy()
        totals = pages.groupby('source')[['char_errors', 'chars']].sum()
        rates = (totals.char_errors / totals.chars).loc[['archive', 'dictation', 'school', 'university']]
        print(name, f'{errors[name].sum() / chars.sum():.2%}', *(f'{r:.2%}' for r in rates), sep=' | ')

    draws = np.random.default_rng(42).integers(len(final), size=(2000, len(final)))
    baseline, mixed, qwen = SYSTEMS
    print('Difference | 95% paired interval | Better / worse / tied')
    for left, right in [(qwen, baseline), (mixed, baseline), (qwen, mixed)]:
        delta = errors[left] - errors[right]
        samples = delta[draws].sum(1) / chars[draws].sum(1)
        lo, hi = np.percentile(samples * 100, [2.5, 97.5])
        print(f'{left} minus {right}: {100 * delta.sum() / chars.sum():+.2f} pp | '
              f'[{lo:+.2f}, {hi:+.2f}] | {(delta < 0).sum()} / {(delta > 0).sum()} / {(delta == 0).sum()}')


if __name__ == '__main__':
    compare()
