"""Stage 4a: paper-level analytic table (denominators + numerators + citations).

Three products, all keyed on corpusid:

`denominator` — one row per S2ORC full-text paper (the population): year,
primary/all fields, is_candidate. This is the denominator for every prevalence
share, so it must cover papers with NO accelerator mention.

`paper_flags` — accelerator numerators per paper: any ok mention, used-in-this-
work, model-specific vs generic-only, manufacturer set, newest/oldest model
vintage. Built from mentions + registry canonicalization.

`citations` — forward-citation outcomes for accelerator papers, read from the
outcomes table built by `accelscan.semanticscholar.fast_outcomes` (`i_k` =
cumulative citations k years after publication, so `i_5` is the 5-year window).
Papers published after CITATION_CUTOFF have incomplete windows and are flagged
rather than dropped. Disruption (CD index) was dropped deliberately: it needs
2-hop set intersections over a 5.7e9-edge graph, and no analysis here used it.

Big tables are handled part-by-part (the papers table is far too large to
materialize whole — see `accelscan.meta.read_by_part`).

Corpus-aware: `--corpus arxiv` reads the arXiv inventory/mentions and takes year +
field from the arXiv metadata snapshot. arXiv produces no `citations` table.

  python -m accelscan.denominator                     # all three -> S3
  python -m accelscan.denominator --skip-citations    # faster
  python -m accelscan.denominator --citations-only    # rebuild citations from S3 tables
  python -m accelscan.denominator --corpus arxiv      # no citations table
"""

import argparse
import io
import sys

import polars as pl

from accelscan.config import BUCKET, OUTCOMES_PATH
from accelscan.meta import paper_fields
from accelscan.paths import (ARXIV, S2ORC, Corpus, analytic_base, get_corpus,
                            inventory_glob)

# Forward citations: i_k = cumulative citations k years post-publication.
# Rebuildable in-repo via accelscan.semanticscholar.fast_outcomes (see
# config.OUTCOMES_PATH / ACCELSCAN_OUTCOMES_PATH).
CITATION_WINDOW = 5
CITATION_CUTOFF = 2020        # focal papers <= this year have a complete 5-yr window
USED = 'used-in-this-work'


def build_denominator(so: dict, client, c: Corpus = S2ORC) -> pl.DataFrame:
    """Full-text population with year + field. One row per paper."""
    # `inventory/parts/` is NOT namespaced by registry version, so a re-scan
    # overwrites parts in place and the prefix can hold two schemas at once: parts
    # written before `paper_id` was added alongside parts written after. polars
    # rejects that by default ("extra column in file outside of expected schema"),
    # so read lazily with the projection pushed down -- the selected columns exist
    # in both shapes, and `extra_columns='ignore'` tolerates the difference.
    inv = pl.scan_parquet(
        inventory_glob(c), storage_options=so, extra_columns='ignore',
        missing_columns='insert').select(
            c.key, 'has_body', 'is_candidate', 'body_chars').collect()
    inv = inv.unique(c.key)
    print(f'{c.name} inventory: {inv.height:,} full-text papers', file=sys.stderr)

    meta = paper_fields(c, inv.select(c.key), so, client)
    return inv.join(meta, on=c.key, how='left')


def paper_flags_from_mentions(m: pl.DataFrame, reg, key: str) -> pl.DataFrame:
    """One row per paper with >=1 accelerator mention, from a raw mentions
    frame (`status`, `model_normalized`, `manufacturer`, `accelerator_subtype`,
    `usage_context`, `device_count`, plus the key column).

    Filters to `status == 'ok'` AND `accelerator_subtype != 'not-an-
    accelerator'` -- that second condition is the extraction schema's own
    off-ramp for registry false positives (K80 the antibody, or a software
    model name like "Claude 3.7 Sonnet" that a bare-model-name-shaped alias
    can still surface as a candidate) and previously wasn't applied here.
    Measured on arXiv: 17,905 papers (6.2% of those with >=1 `ok` mention) had
    `accel_any` true for no other reason, 5,174 for `accel_used`. A paper left
    with zero rows after this filter gets no row in the output -- callers
    that left-join this table must already treat a missing row as all-False
    (the existing convention, e.g. `.fill_null(False)` in every notebook).
    """
    from accelscan.normalize import canonicalize_column

    m = m.filter((pl.col('status') == 'ok')
                & (pl.col('accelerator_subtype') != 'not-an-accelerator'))
    m = canonicalize_column(m, reg)
    rel = {mid: int(mm.release[:4]) for mid, mm in reg.models.items() if mm.release}
    m = m.with_columns(
        release_year=pl.col('canonical_model').replace_strict(rel, default=None,
                                                             return_dtype=pl.Int32),
        is_model=(pl.col('canonical_kind') == 'model'),
        is_used=(pl.col('usage_context') == USED))

    return m.group_by(key).agg(
        accel_any=pl.lit(True),
        accel_used=pl.col('is_used').any(),
        model_specific=pl.col('is_model').any(),
        model_specific_used=(pl.col('is_model') & pl.col('is_used')).any(),
        n_mentions=pl.len(),
        n_models=pl.col('canonical_model').filter(pl.col('is_model')).n_unique(),
        manufacturers=pl.col('manufacturer').filter(pl.col('manufacturer').is_in(
            ['nvidia', 'amd', 'intel', 'google', 'apple', 'huawei', 'graphcore',
             'cerebras', 'amazon'])).unique(),
        subtypes=pl.col('accelerator_subtype').unique(),
        newest_model_year=pl.col('release_year').filter(pl.col('is_used')).max(),
        oldest_model_year=pl.col('release_year').filter(pl.col('is_used')).min(),
        max_device_count=pl.col('device_count').filter(pl.col('is_used')).max(),
        usage_contexts=pl.col('usage_context').unique(),
    ).with_columns(generic_only=~pl.col('model_specific'))


def build_paper_flags(so: dict, model_tag: str, prompt_version: str,
                      c: Corpus = S2ORC) -> pl.DataFrame:
    """Accelerator numerators per paper (from mentions + canonicalization)."""
    from accelscan.registry import load_registry
    from accelscan.s3 import mentions_glob
    reg = load_registry()

    m = (pl.scan_parquet(mentions_glob(model_tag, prompt_version, corpus=c),
                        storage_options=so)
         .select(c.key, 'status', 'model_normalized', 'manufacturer',
                 'accelerator_subtype', 'usage_context', 'device_count')
         .collect())
    return paper_flags_from_mentions(m, reg, c.key)


def build_citations(so: dict, client, focal: pl.DataFrame) -> pl.DataFrame:
    """Forward-citation outcomes for `focal` (corpusid, year).

    Uses the lab's precomputed outcomes table rather than re-deriving windows
    from the 361-part edge list: `i_k` is cumulative citations k years post
    publication (i_5 = the 5-year window used in the paper) and `cd_k` is the
    Left-joined, so papers absent from the outcomes build (mostly the newest
    ones) stay present with nulls and are flagged.
    """
    focal = focal.filter(pl.col('year').is_not_null()).select('corpusid', 'year')
    keep = ['i_1', 'i_2', 'i_3', 'i_5']
    oc = (pl.scan_parquet(OUTCOMES_PATH, storage_options=so)
          .select(['record_id'] + keep)
          .with_columns(corpusid=pl.col('record_id').cast(pl.Int64, strict=False))
          .drop('record_id')
          .join(focal.lazy().select('corpusid'), on='corpusid', how='semi')
          .collect())
    print(f'outcomes matched: {oc.height:,} of {focal.height:,} focal papers '
          f'({100*oc.height/max(focal.height,1):.1f}%)', file=sys.stderr)
    return (focal.join(oc, on='corpusid', how='left')
            .rename({'i_5': 'citations_5y'})
            .with_columns(
                window_complete=pl.col('year') <= CITATION_CUTOFF,
                has_outcomes=pl.col('citations_5y').is_not_null()))


def _put(client, df: pl.DataFrame, key: str) -> None:
    buf = io.BytesIO(); df.write_parquet(buf)
    client.put_object(Bucket=BUCKET, Key=key, Body=buf.getvalue())
    print(f'wrote s3://{BUCKET}/{key} ({df.height:,} rows)', file=sys.stderr)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-tag', default='qwen3-14b')
    ap.add_argument('--prompt-version', default='p1')
    ap.add_argument('--skip-citations', action='store_true')
    ap.add_argument('--citations-only', action='store_true',
                    help='rebuild only citations.parquet, taking the focal set from '
                         'the denominator/paper_flags tables already on S3')
    ap.add_argument('--local-out')
    ap.add_argument('--corpus', default='s2orc', choices=['s2orc', 'arxiv'])
    args = ap.parse_args()
    c = get_corpus(args.corpus)

    from accelscan.registry import load_registry
    from accelscan.s3 import make_s3_client, storage_options
    so, client = storage_options(), make_s3_client()
    rv = load_registry().version
    base = analytic_base(c, rv, args.prompt_version, args.model_tag)

    if args.citations_only:
        den = pl.read_parquet(f's3://{BUCKET}/{base}/denominator.parquet',
                              storage_options=so, columns=[c.key, 'year'])
        flags = pl.read_parquet(f's3://{BUCKET}/{base}/paper_flags.parquet',
                                storage_options=so, columns=[c.key])
        outputs = {}
    else:
        den = build_denominator(so, client, c)
        flags = build_paper_flags(so, args.model_tag, args.prompt_version, c)
        outputs = {'denominator': den, 'paper_flags': flags}
    print(f'denominator {den.height:,} | flagged accelerator papers {flags.height:,}',
          file=sys.stderr)

    # Citations come from a Semantic-Scholar-keyed outcomes table, and the arXiv
    # corpus deliberately carries no S2 identifiers -- so there is no arXiv
    # citation table and the arXiv notebooks drop those analyses entirely.
    if args.skip_citations or c is ARXIV:
        print(f'skipping citations for {c.name}', file=sys.stderr)
    else:
        focal = (den.join(flags.select(c.key), on=c.key, how='semi')
                 .select(c.key, 'year'))
        outputs['citations'] = build_citations(so, client, focal)

    if args.local_out:
        from pathlib import Path
        d = Path(args.local_out); d.mkdir(parents=True, exist_ok=True)
        for name, df in outputs.items():
            df.write_parquet(d / f'{name}.parquet')
            print(f'wrote {d}/{name}.parquet ({df.height:,})', file=sys.stderr)
    else:
        for name, df in outputs.items():
            _put(client, df, f'{base}/{name}.parquet')


if __name__ == '__main__':
    main()
