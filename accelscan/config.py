"""Constants and env-var-backed secrets. No keys are hardcoded here.

Set AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY (and optionally
ACCELSCAN_S3_ENDPOINT) in the environment; see .env.example.
"""

import os

BUCKET = 'scirec-embeddings'
S2ORC_PREFIX = 's2orc_v2/'
OUT_PREFIX = 'accelscan'

# --- Semantic Scholar bulk release -----------------------------------------
# One release id drives the metadata prefixes, so a re-download cannot leave the
# analytic stages reading last release's tables. 2026-07-28 is the latest release
# the bulk API offers as of 2026-08-06; the previous tables (2026-02-10) are still
# on S3, so `S2_RELEASE_ID=2026-02-10` in the environment pins back to them --
# which is what to do until slurm/s2_download.txt has run for the new release,
# because these prefixes are read, not created, by the analytic stages.
S2_RELEASE_ID = os.environ.get('S2_RELEASE_ID', '2026-07-28')
S2_DATA_DIR = os.environ.get('S2_DATA_DIR', 'data/semanticscholar')
S2_API_BASE = 'https://api.semanticscholar.org/datasets/v1/release/'
S2_PROCESSED_PREFIX = f'data/semanticscholar/{S2_RELEASE_ID}/processed'
PAPERS_PREFIX = f'{S2_PROCESSED_PREFIX}/papers/parts/'
ABSTRACTS_PREFIX = f'{S2_PROCESSED_PREFIX}/abstracts/parts/'
AUTHORS_PREFIX = f'{S2_PROCESSED_PREFIX}/authors/parts/'
# Forward-citation outcomes (i_k), produced by
# accelscan.semanticscholar.fast_outcomes over the release's own citation edge list.
# This replaces the lab's 2026-02-10 table, which was built from a truncated edge
# list: for papers published 2010-2014, whose citation counts cannot since have
# grown, it held 53% of the citations the complete graph shows, and 43% of a sampled
# 288 were absent from it entirely.
# fast_outcomes writes it to local disk next to the edge list
# ({S2_DATA_DIR}/{S2_RELEASE_ID}/processed/citation_outcomes/); readers use the copy
# uploaded to S3, so a rebuild must be uploaded here. ACCELSCAN_OUTCOMES_PATH can
# point at a local copy instead (polars ignores storage_options for local paths).
OUTCOMES_PATH = os.environ.get(
    'ACCELSCAN_OUTCOMES_PATH',
    f's3://{BUCKET}/{OUT_PREFIX}/shared/citation_outcomes/{S2_RELEASE_ID}'
    '/semanticscholar_outcomes.parquet.gz')
# One row per S2ORC full-text paper (users and non-users): outcomes, field, venue,
# use flags, controls. Built by scripts/premium_build_cache.py; read by the
# citation-premium, citation, and embedding notebooks.
PREMIUM_PATH = f's3://{BUCKET}/{OUT_PREFIX}/shared/cache/premium.parquet'
# Derived embedding results (topic neighborhoods, centroids, topic labels, AI scores),
# written by scripts/neighborhoods_fit.py and notebooks/ai_share.ipynb. The embedding
# matrix they are computed from stays local (scripts/embed_cache_build.py).
EMBED_RESULTS = f's3://{BUCKET}/{OUT_PREFIX}/shared/embeddings/v1'


# Paragraphs matched per paper caps (stage 1). Papers whose only hits are
# generic terms (GPU/CUDA/...) carry less marginal information per passage.
MAX_PASSAGES_MODEL_SPECIFIC = 20
MAX_PASSAGES_GENERIC_ONLY = 5
PASSAGE_CHAR_CAP = 2500
GATE_WINDOW_CHARS = 250
# LaTeX authors write far longer paragraphs than GROBID emits, so an arXiv
# paragraph is re-split at sentence boundaries above this length. Must be <=
# PASSAGE_CHAR_CAP: at 3000 against a 2500 cap it *guaranteed* that a match in the
# tail of a split paragraph was truncated out of its own passage (0.56% of the
# 2026-07-31 run). scan._assemble_passage now also windows on the match, so this is
# belt and braces, but the ordering is asserted in tests/test_scan.py.
SPLIT_LONG_PARA_CHARS = PASSAGE_CHAR_CAP


def s2_api_key() -> str | None:
    """Semantic Scholar bulk-API key. Optional: the API serves dataset listings
    unauthenticated but rate-limits them hard, so a key is strongly advised for a
    full download. Never hardcode it -- put S2_API_KEY in .env."""
    return os.environ.get('S2_API_KEY')


def s3_config() -> dict:
    return {
        'aws_access_key_id': os.environ['AWS_ACCESS_KEY_ID'],
        'aws_secret_access_key': os.environ['AWS_SECRET_ACCESS_KEY'],
        'endpoint_url': os.environ.get('ACCELSCAN_S3_ENDPOINT', 'https://s3.msi.umn.edu'),
    }
