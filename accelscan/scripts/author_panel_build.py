"""Author panel for accelerator papers: S2ORC papers with any accelerator mention,
their ids, extracted hardware, and Semantic Scholar authorships.

Built only from data already held (S2AG release papers/authors parts, the analytic
tables, the capacity table, the extraction mentions). There are no per-paper
affiliations in S2AG at usable coverage, so the panel carries DOI and MAG for a later
OpenAlex join (see the README this writes).

Outputs (output/author_panel/<VERSION>/, uploaded to s3://<bucket>/accelscan/shared/author_panel/<VERSION>/):
(v2: registry 0.4.4 specs; `stated_memory_gb` is the registry size the paper's stated memory names.)
    papers.parquet           one row per paper
    paper_devices.parquet    one row per (paper, registry model) in the capacity population
    authorships.parquet      one row per (paper, byline position)
    authors.parquet          one row per S2 author id in authorships
    README.md

    python -m accelscan.scripts.author_panel_build --limit 2000 --no-upload   # smoke
    python -m accelscan.scripts.author_panel_build
"""
import argparse
import datetime as dt
import io
from pathlib import Path

import polars as pl

from accelscan import compute as cp
from accelscan.config import AUTHORS_PREFIX, BUCKET, OUT_PREFIX, PAPERS_PREFIX, S2_RELEASE_ID
from accelscan.paths import analytic_base, capacity_key, get_corpus, s3_uri
from accelscan.registry import load_registry
from accelscan.s3 import make_s3_client, storage_options

VERSION = 'v2'
MODEL_TAG, PROMPT_VERSION, COUNT_POLICY = 'qwen3-14b', 'p1', 'floor1'
OUT = Path(f'output/author_panel/{VERSION}')
S3_PREFIX = f'{OUT_PREFIX}/shared/author_panel/{VERSION}'
KEY = 'corpusid'


def semi_join_parts(prefix: str, keep: pl.DataFrame, key: str, cols=None) -> pl.DataFrame:
    """Rows of the `prefix` part files whose `key` is in `keep`, filtered one file at a time:
    a single lazy scan over all parts peaks above 100 GB (the login-node cap), per-file ~6 GB."""
    files = sorted(Path(prefix).glob('*.parquet'))
    assert files, f'no parquet parts under {prefix}'
    lf = lambda f: pl.scan_parquet(f).select(cols) if cols else pl.scan_parquet(f)
    return pl.concat([lf(f).join(keep.lazy(), on=key, how='semi').collect() for f in files])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, help='smoke: first N accelerator papers only')
    ap.add_argument('--no-upload', action='store_true')
    args = ap.parse_args()

    c = get_corpus('s2orc'); reg = load_registry(); so = storage_options()
    base = s3_uri(analytic_base(c, reg.version, PROMPT_VERSION, MODEL_TAG))

    # --- population: any accelerator mention -------------------------------
    flags = pl.read_parquet(f'{base}/paper_flags.parquet', storage_options=so).filter('accel_any')
    if args.limit:
        flags = flags.sort(KEY).head(args.limit)
    ids = flags.select(KEY)
    print(f'{ids.height:,} papers with any accelerator mention', flush=True)

    den = pl.read_parquet(f'{base}/denominator.parquet', storage_options=so,
                          columns=[KEY, 'field', 'n_fields']).join(ids, on=KEY, how='semi')
    cit = (pl.read_parquet(f'{base}/citations.parquet', storage_options=so)
           .drop('year').join(ids, on=KEY, how='semi'))
    cap = (pl.read_parquet(s3_uri(capacity_key(c, reg.version, PROMPT_VERSION, MODEL_TAG,
                                               COUNT_POLICY)), storage_options=so)
           .join(ids, on=KEY, how='semi'))
    cap_meta = cap.select('count_policy', 'spec_registry_version', 'mentions_registry_version').row(0, named=True) \
        if cap.height else {}
    cap = cap.drop('year', 'count_policy', 'spec_registry_version', 'mentions_registry_version')

    # --- paper metadata and ids ---------------------------------------------
    nonempty = lambda e: e.str.strip_chars().replace('', None)
    meta = semi_join_parts(PAPERS_PREFIX, ids, KEY,
                           [KEY, 'title', 'doi', 'magid', 'year', 'publicationdate',
                            'publicationtypes', 'authors', 'journal', 'conference',
                            's2fieldsofstudy', 'referencecount', 'citationcount',
                            'influentialcitationcount'])
    print(f'papers metadata: {meta.height:,}', flush=True)
    papers = (meta
              .with_columns(
                  doi_norm=nonempty(pl.col('doi').str.strip_chars().str.to_lowercase()
                                    .str.replace(r'^(https?://(dx\.)?doi\.org/|doi:)', '')),
                  journal_name=nonempty(pl.col('journal').struct.field('name')),
                  journal_volume=nonempty(pl.col('journal').struct.field('volume')),
                  journal_pages=nonempty(pl.col('journal').struct.field('pages')),
                  conference_name=nonempty(pl.col('conference').struct.field('name')),
                  s2_fields=pl.col('s2fieldsofstudy').list.eval(
                      pl.element().struct.field('category')).list.unique(maintain_order=True),
                  n_authors=pl.col('authors').list.len().fill_null(0).cast(pl.UInt16))
              .with_columns(venue=pl.coalesce('journal_name', 'conference_name'))
              .rename({'referencecount': 's2_referencecount', 'citationcount': 's2_citationcount',
                       'influentialcitationcount': 's2_influentialcitationcount'})
              .drop('journal', 'conference', 's2fieldsofstudy'))

    # --- byline: one row per position, null-id slots kept --------------------
    authorships = (papers.select(KEY, 'authors', 'n_authors').filter(pl.col('n_authors') > 0)
                   .explode('authors', empty_as_null=True)
                   .rename({'authors': 's2_authorid'})
                   .with_columns(author_pos=pl.int_range(pl.len()).over(KEY).cast(pl.UInt16))
                   .select(KEY, 'author_pos', 'n_authors', 's2_authorid'))
    assert authorships.height == int(papers['n_authors'].sum())
    # every accelerator paper stays, with null metadata if S2AG's papers table lacks it
    papers = (ids.join(papers.drop('authors'), on=KEY, how='left')
              .with_columns(pl.col('n_authors').fill_null(0)))

    aids = authorships.select('s2_authorid').drop_nulls().unique()
    authors = (semi_join_parts(AUTHORS_PREFIX, aids.rename({'s2_authorid': 'authorid'}),
                               'authorid')
               .rename({'authorid': 's2_authorid', 'affiliations': 's2_affiliations',
                        'papercount': 's2_papercount', 'citationcount': 's2_citationcount',
                        'hindex': 's2_hindex'})
               .unique('s2_authorid'))
    print(f'authorships: {authorships.height:,}; distinct author ids: {aids.height:,}; '
          f'found in authors table: {authors.height:,}', flush=True)

    # --- paper-level table ----------------------------------------------------
    papers = (papers
              .join(den, on=KEY, how='left')
              .join(flags, on=KEY, how='left')
              .join(cit, on=KEY, how='left')
              .join(cap, on=KEY, how='left'))
    first = [KEY, 'doi', 'doi_norm', 'magid', 'title', 'year', 'publicationdate', 'venue',
             'journal_name', 'journal_volume', 'journal_pages', 'conference_name',
             'publicationtypes', 'field', 'n_fields', 's2_fields', 'n_authors']
    papers = papers.select(first + [x for x in papers.columns if x not in first]).sort(KEY)

    # --- per-(paper, model) hardware -----------------------------------------
    m, _, _ = cp.load_used_mentions(MODEL_TAG, PROMPT_VERSION, COUNT_POLICY, corpus=c)
    m = m.join(ids, on=KEY, how='semi')
    devices = (cp.paper_models(m, cp.spec_frame(reg), key=KEY)
               .rename({'vram_eff': 'memory_gb_per_device', 'vram_gb': 'registry_vram_gb',
                        'fp32_gflops': 'fp32_gflops_per_device',
                        'fp64_gflops': 'fp64_gflops_per_device',
                        'fp16_tensor_gflops': 'fp16_tensor_gflops_per_device',
                        'tdp_w': 'tdp_w_per_device'})
               .select(KEY, 'canonical_model', 'display', 'manufacturer', 'segment',
                       'release_year', 'n_dev', 'stated_memory_gb', 'registry_vram_gb',
                       'memory_gb_per_device', 'fp32_gflops_per_device',
                       'fp64_gflops_per_device', 'fp16_tensor_gflops_per_device',
                       'tdp_w_per_device')
               .sort(KEY, 'canonical_model'))

    # --- checks -----------------------------------------------------------------
    assert papers[KEY].is_unique().all() and papers.height == ids.height
    assert not authorships.select(KEY, 'author_pos').is_duplicated().any()
    assert not devices.select(KEY, 'canonical_model').is_duplicated().any()
    assert authors['s2_authorid'].is_unique().all()
    chk = (devices.group_by(KEY)
           .agg(dev=pl.col('n_dev').sum(),
                fp32=(pl.col('n_dev') * pl.col('fp32_gflops_per_device')).sum(),
                vram=(pl.col('n_dev') * pl.col('memory_gb_per_device')).sum())
           .join(papers.select(KEY, 'total_devices', 'reported_fp32_gflops', 'reported_vram_gb'),
                 on=KEY, how='full', coalesce=True))
    close = lambda a, b: ((pl.col(a) - pl.col(b)).abs() <= 1e-6 * pl.col(b).abs().clip(1))
    n_dev_papers = devices[KEY].n_unique()
    n_cap_papers = papers.filter(pl.col('total_devices').is_not_null()).height
    bad_dev = chk.filter((pl.col('dev').is_not_null() | pl.col('total_devices').is_not_null())
                         & ~close('dev', 'total_devices').fill_null(False)).height
    bad_fp32 = chk.filter(pl.col('reported_fp32_gflops').is_not_null()
                          & ~close('fp32', 'reported_fp32_gflops')).height
    bad_vram = chk.filter(pl.col('reported_vram_gb').is_not_null()
                          & ~close('vram', 'reported_vram_gb')).height
    print(f'device papers {n_dev_papers:,} vs capacity papers {n_cap_papers:,}; '
          f'mismatches: devices {bad_dev:,}, fp32 {bad_fp32:,}, vram {bad_vram:,}', flush=True)
    assert n_dev_papers == n_cap_papers and bad_dev == bad_fp32 == bad_vram == 0, \
        'paper_devices does not reproduce the capacity table'

    # --- coverage -----------------------------------------------------------------
    cov = papers.select(
        papers=pl.len(),
        used=pl.col('accel_used').sum(),
        with_capacity=pl.col('total_devices').is_not_null().sum(),
        doi=pl.col('doi_norm').is_not_null().mean(),
        mag=pl.col('magid').is_not_null().mean(),
        doi_or_mag=(pl.col('doi_norm').is_not_null() | pl.col('magid').is_not_null()).mean(),
        venue=pl.col('venue').is_not_null().mean(),
        field=pl.col('field').is_not_null().mean()).row(0, named=True)
    acov = authorships.select(
        authorships=pl.len(),
        with_authorid=pl.col('s2_authorid').is_not_null().mean()).row(0, named=True)
    au = authors.select(orcid=pl.col('orcid').is_not_null().mean(),
                        s2_affiliations=(pl.col('s2_affiliations').list.len().fill_null(0) > 0).mean()).row(0, named=True)
    au['in_authors_table'] = authors.height / max(aids.height, 1)
    print(cov, acov, au, sep='\n', flush=True)

    # --- write ------------------------------------------------------------------------
    OUT.mkdir(parents=True, exist_ok=True)
    tables = {'papers': papers, 'paper_devices': devices, 'authorships': authorships,
              'authors': authors}
    for name, df in tables.items():
        df.write_parquet(OUT / f'{name}.parquet')
    readme = README.format(
        date=dt.date.today().isoformat(), release=S2_RELEASE_ID, reg=reg.version,
        cap_reg=cap_meta.get('spec_registry_version'), men_reg=cap_meta.get('mentions_registry_version'),
        prompt=PROMPT_VERSION, model=MODEL_TAG, policy=COUNT_POLICY,
        n_papers=cov['papers'], n_used=cov['used'], n_cap=cov['with_capacity'],
        n_dev_rows=devices.height, n_auth=acov['authorships'], n_authors=authors.height,
        doi=100 * cov['doi'], mag=100 * cov['mag'], doi_or_mag=100 * cov['doi_or_mag'],
        venue=100 * cov['venue'], field=100 * cov['field'],
        with_aid=100 * acov['with_authorid'], in_tab=100 * au['in_authors_table'],
        orcid=100 * au['orcid'], s2aff=100 * au['s2_affiliations'],
        limit_note=f'\n**SMOKE BUILD: first {args.limit:,} papers only.**\n' if args.limit else '',
        cols='\n'.join(f'- `{n}.parquet`: ' + ', '.join(f'`{k}` ({v})' for k, v in df.schema.items())
                       for n, df in tables.items()))
    (OUT / 'README.md').write_text(readme)
    print(f'wrote {OUT}/', flush=True)

    if not args.no_upload:
        s3 = make_s3_client()
        for f in sorted(OUT.iterdir()):
            s3.put_object(Bucket=BUCKET, Key=f'{S3_PREFIX}/{f.name}', Body=f.read_bytes())
            print(f'uploaded s3://{BUCKET}/{S3_PREFIX}/{f.name}', flush=True)


README = """# Accelerator author panel ({release} S2 release)

Papers in S2ORC (Semantic Scholar full text) with any mention of a hardware accelerator,
the hardware their authors report using, and their Semantic Scholar authorships.
Built {date} by `accelscan/scripts/author_panel_build.py`.
{limit_note}
## Files and keys

| File | Rows | Key |
|---|---|---|
| `papers.parquet` | {n_papers:,} | `corpusid` |
| `paper_devices.parquet` | {n_dev_rows:,} | `corpusid`, `canonical_model` |
| `authorships.parquet` | {n_auth:,} | `corpusid`, `author_pos` |
| `authors.parquet` | {n_authors:,} | `s2_authorid` |

`corpusid` is the Semantic Scholar corpus id. Join `authorships` to `papers` on `corpusid` and to
`authors` on `s2_authorid`; `paper_devices` to `papers` on `corpusid`.

## What is in each file

**papers**: one row per paper ({n_used:,} of {n_papers:,} report *using* an accelerator,
`accel_used`; the rest mention one without reporting use).
- Ids: `doi` (as given by S2), `doi_norm` (lowercased, `https://doi.org/` stripped; use this to
  join), `magid` (Microsoft Academic Graph id). Coverage: DOI {doi:.1f}%, MAG {mag:.1f}%, either {doi_or_mag:.1f}%.
- Bibliographic: `title`, `year`, `publicationdate`, `venue` (journal name, else conference
  name; {venue:.1f}% non-null), journal/conference fields, `publicationtypes`, `field` (the paper's
  first S2 field of study, as used in the paper; {field:.1f}% non-null), `s2_fields` (all),
  `n_authors` (byline length), S2 reference/citation counts.
- Citation outcomes: `i_1`, `i_2`, `i_3`, `citations_5y` = citing papers within 1/2/3/5 years of
  publication (from the S2 citation graph); `window_complete`, `has_outcomes`.
- Extraction flags (from `paper_flags`): `accel_any`, `accel_used`, `model_specific`,
  `model_specific_used`, `n_mentions`, `n_models`, `manufacturers`, `subtypes`,
  `usage_contexts`, `max_device_count`, `newest/oldest_model_year`, `generic_only`.
- Reported capacity (from the capacity table; non-null for the {n_cap:,} papers whose used
  hardware resolves to a specific registry model): `reported_fp32_gflops`,
  `reported_fp64_gflops`, `reported_tensor_gflops` (FP16 tensor), `reported_vram_gb`,
  `reported_tdp_w`, each with a `spec_missing_*` flag (null when any used model lacks that spec),
  `total_devices`, `max_devices`, `n_models`, `newest/oldest_release_year`, `any_datacenter`,
  `any_consumer`, `tensor_capable`.

**paper_devices**: one row per paper and registry model the paper reports using. `n_dev` is the
device count (largest count stated for that model in the paper; winsorized at the per-year
99.9th percentile; 1 when unstated). Per-device specs come from the hardware registry;
`stated_memory_gb` is the per-device memory stated in the paper, kept only when it names one
of the model's listed memory sizes within 5% (read as GB, or as MiB/MB, so "49140 MB" on an RTX
A6000 becomes 48); it is null otherwise (machine RAM, totals across GPUs, workload memory).
`memory_gb_per_device` uses `stated_memory_gb` when present (e.g. A100 40 vs 80 GB), else the
registry value (the largest listed size). Summing `n_dev x spec` over a paper's rows reproduces the paper's
`reported_*` columns exactly.

**authorships**: one row per byline slot, in byline order (`author_pos` from 0). `s2_authorid`
is null where S2 has no author id for that slot ({with_aid:.1f}% non-null).

**authors**: Semantic Scholar author profiles for the ids in `authorships` ({in_tab:.1f}% of ids
found): `name`, `orcid` ({orcid:.1f}% non-null), `dblp`, `s2_papercount`, `s2_citationcount`,
`s2_hindex`, `s2_affiliations`. These are *current* profile values, not values as of each paper,
and `s2_affiliations` is a sparse author-level list ({s2aff:.1f}% non-empty), not per-paper
affiliations.

## Adding affiliations from OpenAlex

S2 has no per-paper affiliations at usable coverage. To add them:
1. Match OpenAlex works to `papers` on `doi_norm` (OpenAlex `doi` with `https://doi.org/`
   removed, lowercased); for papers without a DOI, on `magid` = OpenAlex `ids.mag`.
2. Align OpenAlex `authorships` to `authorships.parquet` by byline position (`author_pos` =
   index in the OpenAlex list) when the two author counts agree, checking that normalized last
   names match; otherwise match on last name and first initial within the paper.
3. Take `authorships[].institutions[]` (`ror`, `country_code`, `type`) and
   `raw_affiliation_strings`.

## Caveats
- Capacity is reported nameplate peak capacity summed over the devices a paper names, not
  utilized compute. FLOPS are rates; summed memory need not be one pool.
- Hardware use, models and counts are extracted from full text by an LLM (`{model}`, prompt
  `{prompt}`) and resolved against a curated registry; extraction errors exist.
- S2 author ids can split one person or merge several.
- Coverage is the S2ORC full-text subset of Semantic Scholar, not all of the literature.

## Provenance
- Semantic Scholar Academic Graph release `{release}` (papers, authors), S2ORC full text.
- Registry `{reg}`; capacity table specs `{cap_reg}`, mentions `{men_reg}`, count policy `{policy}`.
- License: Semantic Scholar data is ODC-BY 1.0; cite Kinney et al. (2023), "The Semantic Scholar
  Open Data Platform", and Lo et al. (2020), "S2ORC".

## Column types
{cols}
"""


if __name__ == '__main__':
    main()
