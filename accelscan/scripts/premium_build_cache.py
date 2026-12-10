"""Citation premium for reported accelerator use (supplement to the capacity results).

Builds one row per S2ORC full-text paper -- users and non-users alike -- with the
forward-citation outcomes, field, year, the use flags, the team/reference controls,
and a venue string, for notebooks/citations_premium.ipynb.

citations.parquet only covers accelerator papers, so the outcomes come straight from
the full outcomes table (config.OUTCOMES_PATH, every paper in the citation graph).

Writes config.PREMIUM_PATH on S3 (the copy every notebook reads, so a rebuild replaces
it for all users), or a local path given as the first argument.

    python -m accelscan.scripts.premium_build_cache   # a few minutes, local parts
"""
import glob, io, sys, time
from pathlib import Path
import polars as pl
from accelscan.config import OUTCOMES_PATH, PREMIUM_PATH
from accelscan.paths import analytic_base, get_corpus, s3_uri
from accelscan.registry import load_registry
from accelscan.s3 import make_s3_client, storage_options

OUT = sys.argv[1] if len(sys.argv) > 1 else PREMIUM_PATH
c = get_corpus('s2orc'); reg = load_registry(); so = storage_options()
base = s3_uri(analytic_base(c, reg.version, 'p1', 'qwen3-14b'))
t0 = time.time()

den = pl.read_parquet(f'{base}/denominator.parquet', storage_options=so,
                      columns=['corpusid', 'year', 'field'])
flags = pl.read_parquet(f'{base}/paper_flags.parquet', storage_options=so,
                        columns=['corpusid', 'accel_any', 'accel_used'])
den = (den.join(flags, on='corpusid', how='left')
       .with_columns(pl.col('accel_any').fill_null(False), pl.col('accel_used').fill_null(False)))
print(f'{den.height:,} full-text papers ({time.time()-t0:.0f}s)', flush=True)

oc = (pl.scan_parquet(OUTCOMES_PATH, storage_options=so).select('record_id', 'i_1', 'i_3', 'i_5')
      .with_columns(corpusid=pl.col('record_id').cast(pl.Int64, strict=False)).drop('record_id')
      .join(den.lazy().select('corpusid'), on='corpusid', how='semi').collect())
print(f'outcomes matched: {oc.height:,} ({time.time()-t0:.0f}s)', flush=True)

parts = []
for i, f in enumerate(sorted(glob.glob('data/semanticscholar/2026-07-28/processed/papers/parts/*.parquet'))):
    parts.append(
        pl.scan_parquet(f)
        .select('corpusid', 'referencecount', 'authors', 'journal', 'conference', 'publicationtypes')
        .join(den.lazy().select('corpusid'), on='corpusid', how='semi')
        .with_columns(
            n_authors=pl.col('authors').list.len(),
            # venue = journal name, else conference name; normalized, '' -> null
            venue=pl.coalesce(
                pl.col('journal').struct.field('name').str.strip_chars().str.to_lowercase().replace('', None),
                pl.col('conference').struct.field('name').str.strip_chars().str.to_lowercase().replace('', None)),
            is_review=pl.col('publicationtypes').list.contains('Review').fill_null(False))
        .select('corpusid', 'referencecount', 'n_authors', 'venue', 'is_review')
        .collect())
    if i % 10 == 0:
        print(f'papers part {i} ({time.time()-t0:.0f}s)', flush=True)
meta = pl.concat(parts).unique('corpusid')

out = (den.join(oc, on='corpusid', how='left').join(meta, on='corpusid', how='left')
       .rename({'i_5': 'citations_5y'}))
if OUT.startswith('s3://'):
    bucket, key = OUT.removeprefix('s3://').split('/', 1)
    buf = io.BytesIO(); out.write_parquet(buf)
    make_s3_client().put_object(Bucket=bucket, Key=key, Body=buf.getvalue())
else:
    Path(OUT).parent.mkdir(parents=True, exist_ok=True)
    out.write_parquet(OUT)
print(f'wrote {OUT}: {out.height:,} rows ({time.time()-t0:.0f}s)')
print(out.select(pl.col('i_3').is_not_null().mean().alias('has_i3'),
                 pl.col('venue').is_not_null().mean().alias('has_venue'),
                 pl.col('accel_used').sum().alias('n_used'),
                 pl.col('is_review').mean().alias('review_share')))
