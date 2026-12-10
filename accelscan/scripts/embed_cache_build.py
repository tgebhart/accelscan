"""Local cache of SPECTER2 (base) abstract embeddings for S2ORC papers, 2010-2025.

Source: the lab-wide embedding set on S3
(`data/semanticscholar/2026-02-10/processed/embeddings/specter2_base/`, 37.9M papers,
`corpusid, emb[768]`; same encoder as accelscan's own `embeddings/specter2-base`). Keeps the
S2ORC full-text papers in the analysis window (ids from the premium cache built by
`premium_build_cache.py`), so users and non-users alike have a vector.

Writes to OUT (default output/embeddings/):
    s2orc_specter2_base.f16.npy   float16 [n, 768], row-aligned with ids.parquet
    ids.parquet                   corpusid, row
    mean.npy                      float64 [768] corpus mean (for centering)

    python -m accelscan.scripts.embed_cache_build --max-files 2 --out output/embeddings_smoke   # smoke
    python -m accelscan.scripts.embed_cache_build                                               # full
"""
import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

from accelscan.config import BUCKET
from accelscan.s3 import list_keys, make_s3_client, storage_options

SRC_PREFIX = 'data/semanticscholar/2026-02-10/processed/embeddings/specter2_base/'
PREMIUM = 'output/analysis/citations_premium/premium.parquet'
YEAR_MIN, YEAR_MAX = 2010, 2025
DIM = 768


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='output/embeddings')
    ap.add_argument('--max-files', type=int, help='smoke: read only the first N source files')
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()
    t0 = time.time()

    keep = (pl.read_parquet(PREMIUM, columns=['corpusid', 'year'])
            .filter(pl.col('year').is_between(YEAR_MIN, YEAR_MAX)).select('corpusid'))
    print(f'{keep.height:,} S2ORC papers {YEAR_MIN}-{YEAR_MAX}', flush=True)
    keys = [k for k in list_keys(SRC_PREFIX, client=make_s3_client()) if k.endswith('.parquet')]
    keys = sorted(keys)[:args.max_files] if args.max_files else sorted(keys)
    so = storage_options()

    def one(key: str) -> tuple[np.ndarray, np.ndarray]:
        df = (pl.read_parquet(f's3://{BUCKET}/{key}', storage_options=so)
              .join(keep, on='corpusid', how='semi'))
        return df['corpusid'].to_numpy(), df['emb'].to_numpy().astype(np.float16)

    ids, embs = [], []
    with ThreadPoolExecutor(args.workers) as ex:
        for i, (cid, e) in enumerate(ex.map(one, keys)):
            ids.append(cid); embs.append(e)
            if i % 20 == 0 or i == len(keys) - 1:
                print(f'  {i + 1}/{len(keys)} files, {sum(len(x) for x in ids):,} kept '
                      f'({time.time() - t0:.0f}s)', flush=True)

    ids = np.concatenate(ids); X = np.concatenate(embs)
    order = np.argsort(ids, kind='stable')
    ids, X = ids[order], X[order]
    assert len(np.unique(ids)) == len(ids), 'duplicate corpusids in the source set'
    mean = X.astype(np.float64).mean(0) if len(X) else np.zeros(DIM)

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    np.save(out / 's2orc_specter2_base.f16.npy', X)
    np.save(out / 'mean.npy', mean)
    pl.DataFrame({'corpusid': ids, 'row': np.arange(len(ids), dtype=np.int64)}).write_parquet(out / 'ids.parquet')
    print(f'wrote {out}/: {len(ids):,} x {X.shape[1] if X.ndim == 2 else DIM} float16 '
          f'({X.nbytes / 1e9:.1f} GB), {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
