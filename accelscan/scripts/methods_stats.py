"""Section-3 (Methods) statistics for the paper, read from live pipeline output.

Every number in main.tex's Methods section that is not registry composition
(registry_stats.py) or a matching-convention exemplar (matching_table.py) is
computed here: stage-1 candidate/passage counts, stage-2 LLM status mix,
stage-3 normalization/unresolved-bucket shares, usage-context mix, stage-3.5
capacity/spec-coverage/device-count statistics, and stage-4a field-label
coverage. One script per corpus-independent statistic set, so the paper's
prose is never hand-typed against a notebook cell that can drift.

Pipeline counts (stages 1-3) cover every scanned paper; the analysis population
(corpus sizes, field coverage, the capacity table) is restricted to the paper's
YEAR_MIN-YEAR_MAX window. Running both corpora also writes the capacity table
to paper/tables/estimating_compute_capacity.tex.

    python -m accelscan.scripts.methods_stats                    # both corpora + table
    python -m accelscan.scripts.methods_stats --corpus s2orc
"""

import argparse
import sys
from pathlib import Path

import polars as pl

from accelscan.compute import AXES, restrict_to_models
from accelscan.config import BUCKET, PAPERS_PREFIX
from accelscan.normalize import canonicalize_column, classify_unresolved, is_reject
from accelscan.paths import analytic_base, candidates_glob, \
    capacity_key, get_corpus, inventory_glob
from accelscan.registry import load_registry
from accelscan.s3 import mentions_glob, storage_options

USED = 'used-in-this-work'
YEAR_MIN, YEAR_MAX = 2010, 2025   # the paper's study window, as in growth_stats.py
TABLE_PATH = Path('paper/tables/estimating_compute_capacity.tex')


def pct(n: int, d: int) -> float:
    return round(100 * n / d, 1) if d else float('nan')


def stage1(c, candidates_version, so) -> dict:
    inv = (pl.scan_parquet(inventory_glob(c), storage_options=so)
           .select('is_candidate', 'passages_truncated').collect())
    cand = (pl.scan_parquet(candidates_glob(c, candidates_version), storage_options=so)
            .select('model_specific').collect())
    return {
        'n_papers_inventory': inv.height,
        'n_candidate_papers': inv.filter(pl.col('is_candidate')).height,
        'n_candidate_passages': cand.height,
        'n_model_specific_passages': cand.filter(pl.col('model_specific')).height,
        'n_capped_papers': inv.filter(pl.col('passages_truncated')).height,
    }


def stage2(mentions: pl.DataFrame) -> dict:
    n = mentions.height
    status = mentions['status'].value_counts().sort('status')
    counts = dict(zip(status['status'].to_list(), status['count'].to_list()))
    # `ok` writes one row per extracted MENTION, every other status one row per
    # passage, so status shares are reported over passages, not rows
    pp = mentions.group_by('status').agg(pl.col('passage_id').n_unique())
    passages = dict(zip(pp['status'].to_list(), pp['passage_id'].to_list()))
    return {
        'n_rows': n,
        'n_passages': mentions['passage_id'].n_unique(),
        'n_passages_ok': passages.get('ok', 0),
        'n_ok': counts.get('ok', 0),
        'n_no_mention': counts.get('no_mention', 0),
        'n_truncated': counts.get('truncated', 0),
        'n_json_error': counts.get('json_error', 0),
    }


def usage_context(ok: pl.DataFrame) -> dict:
    n = ok.height
    vc = ok['usage_context'].value_counts()
    counts = dict(zip(vc['usage_context'].to_list(), vc['count'].to_list()))
    return {'n_confirmed': n, **{k: counts.get(k, 0) for k in
            ('used-in-this-work', 'comparison-or-related-work',
             'object-of-study', 'speculative-future')}}


def used_named_canon(ok: pl.DataFrame, reg) -> pl.DataFrame:
    """Used-in-this-work mentions naming a (non-rejected) model, canonicalized.
    Shared by normalization() and device_count_stats(); the latter narrows it
    with compute.restrict_to_models so it reads off the same population as the
    capacity table rather than re-deriving it and silently drifting apart."""
    used = ok.filter(pl.col('usage_context') == USED)
    named = used.filter(pl.col('model_normalized').is_not_null()
                        & ~pl.col('model_normalized').map_elements(
                            is_reject, return_dtype=pl.Boolean))
    return canonicalize_column(named, reg)


def normalization(canon: pl.DataFrame) -> dict:
    named = canon
    resolved = canon.filter(pl.col('canonical_model').is_not_null())
    unresolved = canon.filter(pl.col('canonical_model').is_null())
    buckets = (unresolved
              .with_columns(bucket=pl.col('model_normalized')
                            .map_elements(classify_unresolved, return_dtype=pl.Utf8))
              ['bucket'].value_counts().sort('count', descending=True))
    return {
        'n_named': named.height,
        'n_resolved': resolved.height,
        'pct_resolved': pct(resolved.height, named.height),
        'unresolved_buckets': dict(zip(buckets['bucket'].to_list(),
                                       buckets['count'].to_list())),
        'pct_xilinx': pct(buckets.filter(pl.col('bucket') == 'fpga-xilinx')['count']
                          .sum() if 'fpga-xilinx' in buckets['bucket'].to_list() else 0,
                          named.height),
        'pct_unknown': pct(buckets.filter(pl.col('bucket') == 'unknown')['count']
                           .sum() if 'unknown' in buckets['bucket'].to_list() else 0,
                          named.height),
    }


def capacity_stats(cap: pl.DataFrame) -> dict:
    n = cap.height
    out = {'n_papers': n}
    for axis in AXES:
        have = cap.filter(~pl.col(f'spec_missing_{axis}')).height
        out[f'pct_{axis}'] = pct(have, n)
    have_vram = cap.filter(~pl.col('spec_missing_vram')).height
    out['pct_vram'] = pct(have_vram, n)
    return out


def device_count_stats(resolved: pl.DataFrame, cap: pl.DataFrame) -> dict:
    """Device-count/memory stated shares are restricted to the SAME population
    as the capacity table: used-in-this-work mentions that resolve to a
    registry entry (`resolved` = used_named_canon() filtered to
    canonical_model is not null). This makes every row in the capacity-stats
    table apples-to-apples -- deliberately narrower than the raw
    'of confirmed mentions' framing in the prose, which spans all usage
    contexts and doesn't require resolution."""
    n = resolved.height
    stated = resolved.filter(pl.col('device_count').is_not_null())
    explicit = stated.filter(pl.col('device_count_basis') == 'explicit')
    stated_mem = resolved.filter(pl.col('memory_gb').is_not_null())
    q = cap['total_devices'].drop_nulls()
    return {
        'n_mentions': n,
        'pct_device_count_stated': pct(stated.height, n),
        'n_explicit': explicit.height,
        'pct_explicit': pct(explicit.height, n),
        'pct_memory_stated': pct(stated_mem.height, n),
        'median_total_devices': q.median(),
        'p90_total_devices': q.quantile(0.9),
        'p99_total_devices': q.quantile(0.99),
    }


def population(denom: pl.DataFrame) -> dict:
    """Corpus size and field-label coverage. `denom` is the whole denominator
    table (every scanned full-text paper); coverage is over the in-window part.
    arXiv's field resolves at 100% by construction (its own taxonomy)."""
    win = denom.filter(pl.col('year').is_between(YEAR_MIN, YEAR_MAX))
    return {
        'n_papers_total': denom.height,
        'n_papers_window': win.height,
        'field_label_coverage': pct(win.filter(pl.col('field').is_not_null()).height,
                                    win.height),
    }


def run(corpus_name: str, prompt_version: str, model_tag: str) -> dict:
    c = get_corpus(corpus_name)
    reg = load_registry()
    so = storage_options()

    mentions = pl.scan_parquet(mentions_glob(model_tag, prompt_version, corpus=c),
                               storage_options=so).collect()
    ok = mentions.filter(pl.col('status') == 'ok')
    used = ok.filter(pl.col('usage_context') == USED)
    extraction_version = mentions['registry_version'][0] if mentions.height else reg.version

    denom = pl.read_parquet(
        f's3://{BUCKET}/{analytic_base(c, reg.version, prompt_version, model_tag)}'
        f'/denominator.parquet', storage_options=so, columns=[c.key, 'year', 'field'])
    in_window = denom.filter(pl.col('year').is_between(YEAR_MIN, YEAR_MAX)).select(c.key)
    key = f's3://{BUCKET}/{capacity_key(c, reg.version, prompt_version, model_tag, "floor1")}'
    cap = (pl.read_parquet(key, storage_options=so)
           .filter(pl.col('year').is_between(YEAR_MIN, YEAR_MAX)))
    canon = used_named_canon(ok, reg)
    resolved = (restrict_to_models(canon.filter(pl.col('canonical_model').is_not_null()), c.key)
                .join(in_window, on=c.key, how='semi'))

    return {
        'corpus': corpus_name, 'registry_version': reg.version,
        'mentions_extraction_version': extraction_version,
        'stage1': stage1(c, extraction_version, so),
        'stage2': stage2(mentions),
        'usage_context': usage_context(ok),
        'normalization': normalization(canon),
        'capacity': capacity_stats(cap),
        'device_counts': device_count_stats(resolved, cap),
        'population': population(denom),
    }


def report(st: dict) -> str:
    lines = [f'=== {st["corpus"]} (registry v{st["registry_version"]}, '
            f'mentions extracted under v{st["mentions_extraction_version"]}) ===']
    s1 = st['stage1']
    lines.append(f'  stage1: {s1["n_candidate_passages"]:,} candidate passages from '
                f'{s1["n_candidate_papers"]:,} papers ({s1["n_papers_inventory"]:,} in '
                f'inventory); {s1["n_model_specific_passages"]:,} model-specific; '
                f'{s1["n_capped_papers"]:,} papers hit the passage cap')
    s2 = st['stage2']
    P = s2['n_passages']
    lines.append(f'  stage2: {P:,} passages -> {s2["n_rows"]:,} rows; '
                f'passages with >=1 mention={s2["n_passages_ok"]:,} ({pct(s2["n_passages_ok"], P)}%) '
                f'yielding {s2["n_ok"]:,} mention rows; no_mention={s2["n_no_mention"]:,} '
                f'({pct(s2["n_no_mention"], P)}%) '
                f'truncated={s2["n_truncated"]} json_error={s2["n_json_error"]} (one row per passage)')
    uc = st['usage_context']
    lines.append(f'  usage_context (of {uc["n_confirmed"]:,} confirmed): '
                f'used={uc["used-in-this-work"]:,} ({pct(uc["used-in-this-work"], uc["n_confirmed"])}%) '
                f'comparison={uc["comparison-or-related-work"]:,} '
                f'({pct(uc["comparison-or-related-work"], uc["n_confirmed"])}%) '
                f'object={uc["object-of-study"]:,} ({pct(uc["object-of-study"], uc["n_confirmed"])}%) '
                f'speculative={uc["speculative-future"]:,} ({pct(uc["speculative-future"], uc["n_confirmed"])}%)')
    nz = st['normalization']
    lines.append(f'  normalization: {nz["pct_resolved"]}% resolved of {nz["n_named"]:,} named '
                f'used-in-this-work mentions; xilinx-fpga={nz["pct_xilinx"]}% unknown={nz["pct_unknown"]}%')
    lines.append(f'    unresolved buckets: {nz["unresolved_buckets"]}')
    pop = st['population']
    lines.append(f'  population: {pop["n_papers_total"]:,} full-text papers, '
                f'{pop["n_papers_window"]:,} in {YEAR_MIN}-{YEAR_MAX}; field label '
                f'coverage {pop["field_label_coverage"]}% (in window)')
    lines.append(f'  --- {YEAR_MIN}-{YEAR_MAX} only from here ---')
    cp = st['capacity']
    lines.append(f'  capacity: {cp["n_papers"]:,} papers; coverage ' +
                ' '.join(f'{k.replace("pct_", "")}={v}%' for k, v in cp.items() if k.startswith('pct_')))
    dc = st['device_counts']
    lines.append(f'  device counts (of {dc["n_mentions"]:,} used-in-this-work, resolved mentions): '
                f'{dc["pct_device_count_stated"]}% stated '
                f'({dc["n_explicit"]:,} = {dc["pct_explicit"]}% explicit); '
                f'memory stated {dc["pct_memory_stated"]}%; '
                f'total_devices median={dc["median_total_devices"]} p90={dc["p90_total_devices"]} '
                f'p99={dc["p99_total_devices"]}')
    return '\n'.join(lines)


def capacity_table(s2: dict, ax: dict) -> str:
    """tab:capacity-stats, S2ORC and arXiv columns."""
    def row(label, f):
        return f'{label} & {f(s2)} & {f(ax)} \\\\'
    pc = lambda sec, k: (lambda st: f'{st[sec][k]:.1f}\\%')
    n = lambda sec, k: (lambda st: f'{st[sec][k]:,}')
    q = lambda k: (lambda st: f'{st["device_counts"][k]:g}')
    return '\n'.join([
        r'% GENERATED by accelscan/scripts/methods_stats.py -- do not hand-edit.',
        r'% \input{tables/estimating_compute_capacity} from paper/main.tex.',
        r'\begin{table}[t]',
        r'\centering\small',
        rf'\caption{{Reported compute-capacity statistics per corpus, {YEAR_MIN}--{YEAR_MAX}. '
        r'Paper rows cover papers reporting use of at least one accelerator resolved to a '
        r'specific registry model; mention rows cover the used-in-this-work, model-resolved '
        r"mentions in those papers. $C_i$ sums device counts over a paper's models under the "
        r'primary (floor) count policy.}',
        r'\label{tab:capacity-stats}',
        r'\begin{tabular}{l r r}',
        r'\hline',
        r' & S2ORC & arXiv \\',
        r'\hline',
        row('Papers using a registry-resolved model', n('capacity', 'n_papers')),
        row(r'\quad FP32 specification available', pc('capacity', 'pct_fp32')),
        row(r'\quad FP64 specification available', pc('capacity', 'pct_fp64')),
        row(r'\quad FP16 tensor specification available', pc('capacity', 'pct_tensor')),
        row(r'\quad Memory (VRAM) specification available', pc('capacity', 'pct_vram')),
        r'\hline',
        row('Used, model-resolved mentions', n('device_counts', 'n_mentions')),
        row(r'\quad Device count stated (explicit or inferred)',
            pc('device_counts', 'pct_device_count_stated')),
        row(r'\quad Device count explicit', pc('device_counts', 'pct_explicit')),
        row(r'\quad Per-device memory stated', pc('device_counts', 'pct_memory_stated')),
        r'\hline',
        row(r'Devices per paper ($C_i$), median', q('median_total_devices')),
        row(r'Devices per paper ($C_i$), 90th percentile', q('p90_total_devices')),
        row(r'Devices per paper ($C_i$), 99th percentile', q('p99_total_devices')),
        r'\hline',
        r'\end{tabular}',
        r'\end{table}',
        '',
    ])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--corpus', choices=['s2orc', 'arxiv'])
    ap.add_argument('--prompt-version', default='p1')
    ap.add_argument('--model-tag', default='qwen3-14b')
    args = ap.parse_args()

    corpora = [args.corpus] if args.corpus else ['s2orc', 'arxiv']
    stats = {}
    for name in corpora:
        stats[name] = run(name, args.prompt_version, args.model_tag)
        print(report(stats[name]), file=sys.stderr)
        print(file=sys.stderr)
    if len(stats) == 2:
        TABLE_PATH.write_text(capacity_table(stats['s2orc'], stats['arxiv']))
        print(f'wrote {TABLE_PATH}', file=sys.stderr)


if __name__ == '__main__':
    main()
