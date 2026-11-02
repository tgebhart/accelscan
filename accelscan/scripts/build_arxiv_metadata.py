"""arXiv OAI metadata snapshot (JSONL) -> `arxiv_metadata.parquet`.

Supplies everything stage 1 cannot derive from an id: `primary_category` and the
`field` label for the field-level analyses, plus title and abstract for the
embedding/topic pipeline. Year is *not* taken from here -- it comes free from the
arXiv id (`arxiv_source.year_month_from_id`) -- but the snapshot's v1 submission
date is carried so the two can be cross-checked.

Two accepted input shapes, same record fields either way, so `parse_record` below is
the only parser regardless of source:

- **parquet** (preferred) -- `librarian-bots/arxiv-metadata-snapshot` on Hugging Face,
  a public mirror of the Kaggle snapshot: 3,113,330 rows in 10 shards, ~2.9 GB, plain
  anonymous HTTPS with range resume, and refreshed more often than the Kaggle bundle
  (checked 2026-07-27). Columnar, so only the eight needed columns are read and there
  is no unzip and no 5.4 GB JSON parse.
- **JSONL** -- the Kaggle `Cornell-University/arxiv` bundle. Its API needs no CLI and
  no credentials: `curl -L https://www.kaggle.com/api/v1/datasets/download/\
Cornell-University/arxiv` returns a 1.8 GB zip (verified, supports byte ranges).

Both are metadata only: Kaggle's "full text PDFs" refers to a separate, stale GCS
mirror with no LaTeX source, which is why the pipeline reads the requester-pays
`src/` tars.

    python -m accelscan.scripts.build_arxiv_metadata --upload   # fetches, then builds

Streams the file in batches (a 2.7M-row frame with abstracts is several GB, so the
batches are concatenated once at the end rather than held per-record as Python
dicts).
"""

import argparse
import gzip
import io
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from email.utils import parsedate_to_datetime
from pathlib import Path

import orjson
import polars as pl

from accelscan.arxiv_meta import field_of, load_category_map, primary_category_of
from accelscan.arxiv_source import paper_id_from_arxiv_id, year_month_from_id
from accelscan.config import BUCKET
from accelscan.paths import arxiv_metadata_key

BATCH = 200_000
META_DIR = 'output/arxiv_meta'      # gitignored; delete once the parquet is on S3
HF_REPO = 'librarian-bots/arxiv-metadata-snapshot'
HF_API = f'https://huggingface.co/api/datasets/{HF_REPO}'


def _get_json(url: str):
    with urllib.request.urlopen(url, timeout=60) as r:
        return orjson.loads(r.read())


def snapshot_files() -> tuple[str, list[tuple[str, int]]]:
    """(revision sha, [(repo path, bytes)]) of the snapshot's current parquet shards.

    Listed rather than assumed: the mirror re-shards as it grows (10 shards in
    2026-08, 11 by 2026-10), and a hardcoded count 404s on the first refresh after.
    """
    sha = _get_json(HF_API)['sha']
    tree = _get_json(f'{HF_API}/tree/{sha}/data')
    files = sorted((f['path'], (f.get('lfs') or {}).get('size', f['size']))
                   for f in tree if f['path'].endswith('.parquet'))
    if not files:
        raise RuntimeError(f'no parquet shards under data/ at {HF_REPO}@{sha}')
    return sha, files


def fetch_shard(path: str, want: int, sha: str, dest: Path) -> str:
    """Download one shard at revision `sha`, resuming a partial file. -> status line.

    A short file is silent data loss -- parquet only fails at the footer -- so the
    local file is only accepted when it matches the listed length exactly. `dest` is
    per-revision (see `download`), so a partial file is only ever resumed against
    the same remote bytes it started from.
    """
    name = Path(path).name
    url, out = f'https://huggingface.co/datasets/{HF_REPO}/resolve/{sha}/{path}', dest / name
    have = out.stat().st_size if out.exists() else 0
    if have == want and want:
        return f'{name}: already complete ({want / 1e6:.0f} MB)'
    headers = {'Range': f'bytes={have}-'} if have else {}
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=300) as r, \
            open(out, 'ab' if have else 'wb') as fh:
        while chunk := r.read(1 << 20):
            fh.write(chunk)
    got = out.stat().st_size
    if got != want:
        raise RuntimeError(f'{name}: got {got} bytes, expected {want}; rerun to resume')
    return f'{name}: {"resumed" if have else "fetched"} -> {got / 1e6:.0f} MB'


def download(dest: str = META_DIR) -> Path:
    """Fetch the current snapshot into `dest/<revision>/`. -> that directory.

    One directory per revision: the mirror is refreshed in place, so resuming a
    previous revision's file against the new one would splice two different files
    into a corrupt shard. One stream measured ~450 KB/s, so shards download in
    parallel.
    """
    sha, files = snapshot_files()
    d = Path(dest) / sha[:12]
    d.mkdir(parents=True, exist_ok=True)
    print(f'{HF_REPO}@{sha[:12]}: {len(files)} shards -> {d}', file=sys.stderr)
    with ThreadPoolExecutor(max_workers=len(files)) as ex:
        futures = {ex.submit(fetch_shard, p, n, sha, d): p for p, n in files}
        for fut in as_completed(futures):
            print(f'  {fut.result()}', file=sys.stderr)
    return d

SCHEMA = {
    'paper_id': pl.Utf8, 'arxiv_id': pl.Utf8, 'primary_category': pl.Utf8,
    'categories': pl.List(pl.Utf8), 'field': pl.Utf8, 'title': pl.Utf8,
    'abstract': pl.Utf8, 'submitted': pl.Date, 'year': pl.Int32, 'month': pl.Int32,
    'snapshot_year': pl.Int32, 'n_versions': pl.Int32, 'license': pl.Utf8,
    'doi': pl.Utf8, 'journal_ref': pl.Utf8,
}


def _v1_date(versions) -> object:
    """Date of version 1, from an RFC-2822 string ('Mon, 2 Apr 2007 19:18:42 GMT')."""
    if not versions:
        return None
    created = (versions[0] or {}).get('created')
    if not created:
        return None
    try:
        return parsedate_to_datetime(created).date()
    except Exception:
        return None


def parse_record(rec: dict, mapping: dict[str, str]) -> dict | None:
    arxiv_id = (rec.get('id') or '').strip()
    if not arxiv_id:
        return None
    cats = (rec.get('categories') or '').split()
    primary = primary_category_of(cats)
    year, month = year_month_from_id(arxiv_id)
    submitted = _v1_date(rec.get('versions'))
    return {
        'paper_id': paper_id_from_arxiv_id(arxiv_id),
        'arxiv_id': arxiv_id,
        'primary_category': primary,
        'categories': cats,
        'field': field_of(primary, mapping) if primary else None,
        'title': ' '.join((rec.get('title') or '').split()) or None,
        'abstract': ' '.join((rec.get('abstract') or '').split()) or None,
        'submitted': submitted,
        'year': year,
        'month': month,
        'snapshot_year': submitted.year if submitted else None,
        'n_versions': len(rec.get('versions') or []),
        'license': rec.get('license'),
        'doi': rec.get('doi'),
        'journal_ref': rec.get('journal-ref'),
    }


# The eight fields parse_record reads. Named explicitly so the parquet path pulls
# only these columns -- `authors_parsed` and `comments` are large and unused.
COLUMNS = ['id', 'categories', 'title', 'abstract', 'versions', 'license', 'doi',
           'journal-ref']


def iter_records(path: str):
    """Records as dicts from parquet shards or JSONL(.gz). None = unparseable line.

    Parquet is read shard by shard so peak memory is one shard, not the whole 3.1M-row
    table with abstracts. A directory or a glob expands to its `*.parquet` members.
    """
    p = Path(path)
    if p.is_dir():
        files = sorted(p.glob('*.parquet'))
    elif any(c in path for c in '*?['):
        files = sorted(Path().glob(path))
    else:
        files = [p]
    if files and str(files[0]).endswith('.parquet'):
        for f in files:
            print(f'  reading {f.name}', file=sys.stderr)
            for row in pl.read_parquet(f, columns=COLUMNS).iter_rows(named=True):
                yield row
        return
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rb') as fh:
        for line in fh:
            try:
                yield orjson.loads(line)
            except Exception:
                yield None


def build(path: str, limit: int | None = None) -> pl.DataFrame:
    mapping = load_category_map()
    frames, rows, n, bad, unmapped = [], [], 0, 0, {}
    for rec in iter_records(path):
        if rec is None:
            bad += 1
            continue
        parsed = parse_record(rec, mapping)
        if parsed is None:
            bad += 1
            continue
        if parsed['primary_category'] and parsed['field'] is None:
            # a gap in registry/arxiv_categories.yaml: count, do not paper over
            arch = parsed['primary_category'].split('.')[0]
            unmapped[arch] = unmapped.get(arch, 0) + 1
        rows.append(parsed)
        n += 1
        if len(rows) >= BATCH:
            frames.append(pl.DataFrame(rows, schema=SCHEMA, orient='row'))
            rows = []
            print(f'  {n:,} records', file=sys.stderr)
        if limit and n >= limit:
            break
    if rows:
        frames.append(pl.DataFrame(rows, schema=SCHEMA, orient='row'))
    df = pl.concat(frames) if frames else pl.DataFrame(schema=SCHEMA)

    print(f'{df.height:,} records ({bad:,} unparseable)', file=sys.stderr)
    if unmapped:
        print(f'UNMAPPED ARCHIVES (add to registry/arxiv_categories.yaml): '
              f'{dict(sorted(unmapped.items(), key=lambda kv: -kv[1]))}', file=sys.stderr)
    return df


def report(df: pl.DataFrame) -> None:
    """Coverage and the id-vs-snapshot year agreement check."""
    print(f'  field coverage      : {100 * df["field"].is_not_null().mean():.2f}%',
          file=sys.stderr)
    print(f'  abstract coverage   : {100 * df["abstract"].is_not_null().mean():.2f}%',
          file=sys.stderr)
    both = df.filter(pl.col('year').is_not_null() & pl.col('snapshot_year').is_not_null())
    if both.height:
        agree = (both['year'] == both['snapshot_year']).mean()
        print(f'  id year == v1 year  : {100 * agree:.2f}%  '
              f'(<99% means year_month_from_id is wrong somewhere)', file=sys.stderr)
    with pl.Config(tbl_rows=12):
        print(df.group_by('field').len().sort('len', descending=True), file=sys.stderr)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', default=META_DIR,
                    help=f'parquet dir/glob or JSONL(.gz) (default: download the current '
                         f'snapshot into {META_DIR}/<revision>/)')
    ap.add_argument('--limit', type=int, help='dev: first N records')
    ap.add_argument('--local-out', help='write here instead of S3')
    ap.add_argument('--upload', action='store_true', help='write to MSI S3')
    ap.add_argument('--no-download', action='store_true',
                    help='use whatever is already in --input')
    args = ap.parse_args()

    if not args.no_download and args.input == META_DIR:
        args.input = str(download(args.input))
    df = build(args.input, args.limit)
    report(df)

    if args.local_out:
        out = Path(args.local_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.write_parquet(out)
        print(f'wrote {out}', file=sys.stderr)
    if args.upload:
        from accelscan.s3 import make_s3_client
        buf = io.BytesIO()
        df.write_parquet(buf)
        key = arxiv_metadata_key()
        make_s3_client().put_object(Bucket=BUCKET, Key=key, Body=buf.getvalue())
        print(f'wrote s3://{BUCKET}/{key} ({df.height:,} rows)', file=sys.stderr)
    if not args.local_out and not args.upload:
        print('nothing written: pass --local-out and/or --upload', file=sys.stderr)


if __name__ == '__main__':
    main()
