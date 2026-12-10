"""Field-definition check (supplement): corpusid -> every s2-fos-model field.

The paper assigns each S2ORC paper the FIRST s2fieldsofstudy entry (always an
s2-fos-model label). This builds the alternative -- all model-derived fields per
full-text paper, deduped in S2 order -- for the multi-membership versions of the
field figures (3, 8, 14) made by multifield_make_nbs.py.

    python -m accelscan.scripts.multifield_build_cache   # ~1 min, local papers parts
"""
import glob, sys, time
from pathlib import Path
import polars as pl
from accelscan.paths import analytic_base, get_corpus, s3_uri
from accelscan.registry import load_registry
from accelscan.s3 import storage_options

OUT = sys.argv[1] if len(sys.argv) > 1 else 'output/analysis/multifield/mf.parquet'
c = get_corpus('s2orc'); reg = load_registry(); so = storage_options()
base = s3_uri(analytic_base(c, reg.version, 'p1', 'qwen3-14b'))
keys = pl.read_parquet(f'{base}/denominator.parquet', storage_options=so, columns=['corpusid'])
print(f'{keys.height:,} full-text papers', flush=True)
parts, t0 = [], time.time()
for i, f in enumerate(sorted(glob.glob('data/semanticscholar/2026-07-28/processed/papers/parts/*.parquet'))):
    p = (pl.scan_parquet(f).select('corpusid', 's2fieldsofstudy')
         .join(keys.lazy(), on='corpusid', how='semi')
         .with_columns(fields=pl.col('s2fieldsofstudy').list.eval(
             pl.element().filter(pl.element().struct.field('source') == 's2-fos-model')
             .struct.field('category')).list.unique(maintain_order=True))
         .select('corpusid', 'fields').collect())
    parts.append(p)
    if i % 10 == 0:
        print(i, f'{time.time()-t0:.0f}s', flush=True)
mf = pl.concat(parts).unique('corpusid')
Path(OUT).parent.mkdir(parents=True, exist_ok=True)
mf.write_parquet(OUT)
k = mf['fields'].list.len()
print(f'{mf.height:,} rows; fields per paper:', mf.group_by(k.alias('k')).len().sort('k').rows())
