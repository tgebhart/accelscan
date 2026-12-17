"""Stage 3.5: reported compute capacity per paper.

Joins per-device registry specs (scraped, never hardcoded — see
scripts/build_registry.py) to canonicalized used-in-this-work mentions and
sums device_count x spec:

    F_i^(p) = sum_g  c_ig * flops_p(g)      p in {fp32, fp64, fp16_tensor}
    M_i     = sum_g  c_ig * vram(g)
    W_i     = sum_g  c_ig * tdp(g)

**Interpretation (must accompany every figure): an index of reported NAMEPLATE
PEAK capacity, not utilized FLOPs.** FLOPS is a rate, so it bounds no amount of
work; summed models need not have been used at the same time, and summed VRAM
need not be one memory pool.

Population: used-in-this-work mentions resolved to a specific registry MODEL
(architecture and generic entries carry no spec, so their counts would inflate
`total_devices` without adding capacity), excluding mentions the extractor
labels `not-an-accelerator` -- the same population as paper_flags'
`model_specific_used`. `total_devices` is then the sum over exactly the models
that make up capacity, so capacity = total_devices x per-device average holds.

Device-count handling: `device_count` is winsorized (extraction junk reaches
13e6) at a per-year p99.9 cap and a hard cap; nulls become 1 under the primary
`floor1` policy (a floor), or drop the mention under `explicit` (robustness).
A paper with ANY used model lacking a spec on an axis gets null for that axis
plus a `spec_missing_*` flag (a partial sum would understate it) -- never
zero-filled. Under `explicit`, a paper is kept only if every used model has an
explicitly stated count somewhere in the paper.

  python -m accelscan.compute                     # -> S3 paper-capacity table
  python -m accelscan.compute --local-out output/compute_smoke --limit 50000
"""

import argparse
import io
import sys

import polars as pl

from accelscan.config import BUCKET
from accelscan.paths import S2ORC, Corpus, capacity_key, get_corpus
from accelscan.normalize import canonicalize_column
from accelscan.registry import CompiledRegistry, load_registry

HARD_DEVICE_CAP = 65_536      # beyond any real single-paper deployment
WINSOR_QUANTILE = 0.999
STATED_MEMORY_TOL = 0.05     # stated memory must be within 5% of a listed size (11 GB vs '12GB' is not)
USED = 'used-in-this-work'
AXES = {'fp32': 'fp32_gflops', 'fp64': 'fp64_gflops', 'tensor': 'fp16_tensor_gflops'}


def spec_frame(reg: CompiledRegistry) -> pl.DataFrame:
    """Registry -> per-model spec table (the ONLY source of spec numbers)."""
    rows = [{
        'canonical_model': m.id,
        'display': m.display,
        'manufacturer': m.manufacturer,
        'segment': m.segment,
        'architecture': m.architecture,
        'release_year': int(m.release[:4]) if m.release else None,
        'fp32_gflops': m.fp32_gflops,
        'fp64_gflops': m.fp64_gflops,
        'fp16_tensor_gflops': m.fp16_tensor_gflops,
        'vram_gb': m.vram_gb,
        # memory sizes a paper may name for this model (one, unless the source lists several)
        'vram_variants_gb': m.vram_variants_gb or ([m.vram_gb] if m.vram_gb is not None else None),
        'tdp_w': m.tdp_w,
    } for m in reg.models.values() if m.kind == 'model']
    return pl.DataFrame(rows, schema={
        'canonical_model': pl.Utf8, 'display': pl.Utf8, 'manufacturer': pl.Utf8,
        'segment': pl.Utf8, 'architecture': pl.Utf8, 'release_year': pl.Int32,
        'fp32_gflops': pl.Float64, 'fp64_gflops': pl.Float64,
        'fp16_tensor_gflops': pl.Float64, 'vram_gb': pl.Float64,
        'vram_variants_gb': pl.List(pl.Float64), 'tdp_w': pl.Float64})


def winsorize_counts(mentions: pl.DataFrame, year_col: str = 'year',
                     policy: str = 'floor1') -> pl.DataFrame:
    """Add `n_dev`: device_count winsorized within year, per count policy.

    Floored at 1 as well as capped. A mention that reports a device as used in
    this work implies at least one device, but the extractor rounds fractional
    hardware reports to 0 — "one-half Nvidia Tesla K80", "0.04 GPU days",
    "a server without GPUs" (74 used-mentions in the v0.4.0 extraction). Without
    the floor those become `n_dev = 0`, and every capacity axis for the paper
    comes out as an exact 0 rather than a missing value: a nonsense point that
    survives into log-scale figures and the Gini input, because it is not null
    and `spec_missing_*` is False (the spec was found; the count was junk).
    """
    if policy == 'explicit':
        mentions = mentions.filter(pl.col('device_count_basis') == 'explicit')
    caps = (mentions.filter(pl.col('device_count').is_not_null())
            .group_by(year_col)
            .agg(cap=pl.col('device_count').quantile(WINSOR_QUANTILE))
            .with_columns(cap=pl.col('cap').clip(1, HARD_DEVICE_CAP)))
    out = mentions.join(caps, on=year_col, how='left').with_columns(
        n_dev=pl.when(pl.col('device_count').is_null())
        .then(pl.lit(1.0) if policy == 'floor1' else None)
        .otherwise(pl.min_horizontal(
            pl.col('device_count').cast(pl.Float64),
            pl.col('cap').fill_null(HARD_DEVICE_CAP),
            pl.lit(float(HARD_DEVICE_CAP))).clip(lower_bound=1.0)))
    return out.drop('cap')


def resolve_stated_memory(d: pl.DataFrame) -> pl.Series:
    """The registry memory variant a mention's stated `memory_gb` names, else null.

    The extractor's `memory_gb` is meant to be per-device memory ("V100 32GB"), but it
    also picks up MiB written as GB (RTX A6000 '49140'), machine RAM ("RTX 3080, 64 GB
    memory"), totals across GPUs, and the memory a workload used ("about 3GB of GPU
    memory"). It is trusted only when it names one of the model's listed sizes,
    within STATED_MEMORY_TOL, read as GB or as MiB/MB; the registry size it matches is
    returned (so 49140 MiB -> 48). `d` needs `memory_gb` and `vram_variants_gb`."""
    x = (d.select('memory_gb', 'vram_variants_gb').with_row_index('_r')
         .filter(pl.col('memory_gb').is_not_null() & (pl.col('memory_gb') > 0))
         .explode('vram_variants_gb', empty_as_null=False).rename({'vram_variants_gb': 'variant'})
         .filter(pl.col('variant').is_not_null())
         .with_columns(cand=pl.concat_list(pl.col('memory_gb').cast(pl.Float64),
                                           pl.col('memory_gb') / 1024, pl.col('memory_gb') / 1000))
         .explode('cand', empty_as_null=False)
         .with_columns(err=(pl.col('cand') - pl.col('variant')).abs() / pl.col('variant'))
         .filter(pl.col('err') <= STATED_MEMORY_TOL)
         .sort('_r', 'err').unique('_r', keep='first'))
    return (pl.DataFrame({'_r': pl.int_range(d.height, eager=True, dtype=pl.UInt32)})
            .join(x.select('_r', 'variant'), on='_r', how='left')['variant'])


def paper_models(mentions: pl.DataFrame, specs: pl.DataFrame,
                 key: str = 'corpusid') -> pl.DataFrame:
    """Mention-level (already canonicalized, usage-filtered, winsorized)
    -> one row per (paper, model) with its device count and per-device specs:
    the rows `paper_capacity` sums."""
    d = mentions.join(specs, on='canonical_model', how='left')
    d = d.with_columns(memory_gb=resolve_stated_memory(d))
    # dedup: one row per (paper, model) using the max reported device count,
    # so a model repeated across passages is not double-counted
    d = (d.group_by(key, 'canonical_model')
         .agg(pl.col('n_dev').max(),
              pl.col('memory_gb').max().alias('stated_memory_gb'),
              *[pl.col(c).first() for c in
                ['fp32_gflops', 'fp64_gflops', 'fp16_tensor_gflops', 'vram_gb',
                 'tdp_w', 'release_year', 'manufacturer', 'segment', 'display']]))

    # stated per-device memory resolves variants (A100 40 vs 80 GB) when present
    return d.with_columns(vram_eff=pl.coalesce('stated_memory_gb', 'vram_gb'))


def paper_capacity(mentions: pl.DataFrame, specs: pl.DataFrame,
                   key: str = 'corpusid') -> pl.DataFrame:
    """Mention-level (already canonicalized, usage-filtered, winsorized)
    -> one row per paper with capacity sums and spec-coverage flags."""
    d = paper_models(mentions, specs, key)

    # an axis is missing if ANY used model lacks its spec: a partial sum would
    # understate capacity and break capacity = total_devices x per-device mean
    exprs = []
    for axis, col in AXES.items():
        exprs += [
            (pl.col('n_dev') * pl.col(col)).sum().alias(f'reported_{axis}_gflops'),
            pl.col(col).is_null().any().alias(f'spec_missing_{axis}'),
        ]
    agg = d.group_by(key).agg(
        *exprs,
        reported_vram_gb=(pl.col('n_dev') * pl.col('vram_eff')).sum(),
        reported_tdp_w=(pl.col('n_dev') * pl.col('tdp_w')).sum(),
        spec_missing_vram=pl.col('vram_eff').is_null().any(),
        spec_missing_tdp=pl.col('tdp_w').is_null().any(),
        max_devices=pl.col('n_dev').max(),
        total_devices=pl.col('n_dev').sum(),
        n_models=pl.col('canonical_model').n_unique(),
        newest_release_year=pl.col('release_year').max(),
        oldest_release_year=pl.col('release_year').min(),
        any_datacenter=(pl.col('segment') == 'datacenter').any(),
        any_consumer=(pl.col('segment') == 'consumer').any(),
        tensor_capable=pl.col('fp16_tensor_gflops').is_not_null().any(),
    )
    # null out an axis when no used model on that axis had a spec
    for axis in AXES:
        agg = agg.with_columns(
            pl.when(pl.col(f'spec_missing_{axis}')).then(None)
            .otherwise(pl.col(f'reported_{axis}_gflops')).alias(f'reported_{axis}_gflops'))
    # vram and tdp need the same treatment as the FLOPS axes: polars sums a
    # column of nulls to 0, so without this an all-null spec publishes an exact
    # 0 GB / 0 W as if it were measured. (tdp is unused by any notebook today;
    # the power sidebar in the plan would have inherited the bug.)
    return agg.with_columns(
        pl.when(pl.col('spec_missing_vram')).then(None)
        .otherwise(pl.col('reported_vram_gb')).alias('reported_vram_gb'),
        pl.when(pl.col('spec_missing_tdp')).then(None)
        .otherwise(pl.col('reported_tdp_w')).alias('reported_tdp_w'))


def restrict_to_models(m: pl.DataFrame, key: str, policy: str = 'floor1') -> pl.DataFrame:
    """Canonicalized used mentions -> the capacity population (see module doc):
    specific registry models only, `not-an-accelerator` dropped, and under
    `explicit` only papers whose every model has an explicit count."""
    m = m.filter((pl.col('canonical_kind') == 'model')
                 & (pl.col('accelerator_subtype').fill_null('') != 'not-an-accelerator'))
    if policy == 'explicit':
        ok = (m.group_by(key, 'canonical_model')
              .agg(e=(pl.col('device_count_basis') == 'explicit').any())
              .group_by(key).agg(pl.col('e').all()).filter('e'))
        m = m.join(ok.select(key), on=key, how='semi')
    return m


def load_used_mentions(model_tag: str, prompt_version: str, count_policy: str,
                       limit: int | None = None,
                       mentions_version: str | None = None,
                       corpus: Corpus = S2ORC) -> tuple[pl.DataFrame, pl.DataFrame, str]:
    """The capacity population at mention level: used-in-this-work mentions,
    canonicalized, restricted to registry models, with publication year and
    winsorized `n_dev`. Returns (mentions, paper years, mentions glob)."""
    from accelscan.meta import paper_years
    from accelscan.s3 import make_s3_client, mentions_glob, storage_options
    reg = load_registry()
    so = storage_options()

    # mentions are namespaced by the registry version at EXTRACTION time,
    # which may lag the current registry (spec/model additions don't require
    # re-running the LLM) — discover it rather than assuming reg.version
    glob = mentions_glob(model_tag, prompt_version, mentions_version, corpus=corpus)
    m = (pl.scan_parquet(glob, storage_options=so)
         .filter((pl.col('status') == 'ok') & (pl.col('usage_context') == USED))
         .select(corpus.key, 'model_normalized', 'device_count',
                 'device_count_basis', 'memory_gb', 'accelerator_subtype')
         .collect())
    if limit:
        m = m.head(limit)
    m = restrict_to_models(canonicalize_column(m, reg), corpus.key, count_policy)

    years = paper_years(corpus, m.select(corpus.key).unique(), so, make_s3_client())
    m = m.join(years, on=corpus.key, how='left')
    m = winsorize_counts(m, policy=count_policy)
    return m.filter(pl.col('n_dev').is_not_null()), years, glob


def build(model_tag: str, prompt_version: str, count_policy: str,
          limit: int | None = None,
          mentions_version: str | None = None,
          corpus: Corpus = S2ORC) -> pl.DataFrame:
    reg = load_registry()
    m, years, glob = load_used_mentions(model_tag, prompt_version, count_policy,
                                        limit, mentions_version, corpus)
    cap = paper_capacity(m, spec_frame(reg), key=corpus.key)
    ext_v = glob.split('/mentions/')[1].split('/')[0]
    return cap.join(years, on=corpus.key, how='left').with_columns(
        count_policy=pl.lit(count_policy),
        spec_registry_version=pl.lit(reg.version),      # specs used here
        mentions_registry_version=pl.lit(ext_v))        # extraction-time


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-tag', default='qwen3-14b')
    ap.add_argument('--prompt-version', default='p1')
    ap.add_argument('--count-policy', default='floor1', choices=['floor1', 'explicit'])
    ap.add_argument('--limit', type=int, help='dev: cap mention rows')
    ap.add_argument('--mentions-version', help='registry version of the mentions to read '
                    '(default: highest available on S3)')
    ap.add_argument('--local-out', help='dev: write parquet locally instead of S3')
    ap.add_argument('--corpus', default='s2orc', choices=['s2orc', 'arxiv'])
    args = ap.parse_args()
    c = get_corpus(args.corpus)

    cap = build(args.model_tag, args.prompt_version, args.count_policy,
                args.limit, args.mentions_version, c)
    n = cap.height
    print(f'{n:,} papers with reported capacity', file=sys.stderr)
    for axis in AXES:
        have = cap.filter(~pl.col(f'spec_missing_{axis}')).height
        print(f'  {axis}: {have:,} papers with spec ({100*have/max(n,1):.1f}%)', file=sys.stderr)

    if args.local_out:
        from pathlib import Path
        out = Path(args.local_out); out.mkdir(parents=True, exist_ok=True)
        cap.write_parquet(out / f'paper_capacity_{args.count_policy}.parquet')
        print(f'wrote {out}/paper_capacity_{args.count_policy}.parquet', file=sys.stderr)
    else:
        from accelscan.registry import load_registry as _lr
        from accelscan.s3 import make_s3_client
        rv = _lr().version
        key = capacity_key(c, rv, args.prompt_version, args.model_tag,
                           args.count_policy)
        buf = io.BytesIO(); cap.write_parquet(buf)
        make_s3_client().put_object(Bucket=BUCKET, Key=key, Body=buf.getvalue())
        print(f'wrote s3://{BUCKET}/{key}', file=sys.stderr)


if __name__ == '__main__':
    main()
