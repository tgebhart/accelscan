"""Helpers for the abstract-embedding analyses (S2ORC, SPECTER2 base).

- `load_cache` reads the local cache from `scripts/embed_cache_build.py`.
- `spherical_kmeans`: topic neighborhoods. Hand-rolled PyTorch so it runs on this node's GPU
  without a faiss/cuML environment: vectors are centered by the corpus mean and L2-normalized
  (SPECTER vectors share a large common component, so uncentered cosine mostly measures it),
  k-means++ seeding on a sample, then Lloyd iterations over all points by cosine similarity.
- `ai_venue_expr` / `ai_direction` / `youden_threshold`: the venue-anchored "AI vector".
- `label_topics`: c-TF-IDF keywords per neighborhood via BERTopic's manual mode.
"""
from pathlib import Path

import numpy as np
import polars as pl

from accelscan.config import PREMIUM_PATH

CACHE = Path('output/embeddings')

# Core AI/ML venues, matched against lowercased venue strings (journal name, else conference
# name). Patterns are deliberately specific; `ai_venue_expr` is checked against the matched
# strings in the notebook before use.
AI_VENUE_PATTERNS = [
    r'neural information processing systems', r'\bneurips\b', r'\bnips\b',
    r'international conference on machine learning', r'^icml\b',
    r'international conference on learning representations', r'^iclr\b',
    r'aaai conference on artificial intelligence', r'^aaai\b',
    r'international joint conference on artificial intelligence', r'^ijcai\b',
    r'artificial intelligence and statistics', r'^aistats\b',
    r'uncertainty in artificial intelligence', r'conference on robot learning',
    r'knowledge discovery and data mining', r'^kdd\b',
    r'computer vision and pattern recognition', r'^cvpr\b',
    r'international conference on computer vision', r'^iccv\b',
    r'european conference on computer vision', r'^eccv\b',
    r'winter conference on applications of computer vision', r'^wacv\b',
    r'british machine vision conference', r'^bmvc\b',
    r'annual meeting of the association for computational linguistics', r'^acl\b',
    r'empirical methods in natural language processing', r'^emnlp\b',
    r'north american chapter of the association for computational linguistics', r'^naacl\b',
    r'international conference on computational linguistics', r'^coling\b',
    r'transactions of the association for computational linguistics',
    r'^interspeech\b',
    r'journal of machine learning research', r'transactions on machine learning research',
    r'transactions on pattern analysis and machine intelligence',
    r'transactions on neural networks and learning systems',
    r'^neural networks$', r'^neurocomputing$', r'^pattern recognition$',
    r'^machine learning$', r'^artificial intelligence$',
]


def ai_venue_expr(col: str = 'venue') -> pl.Expr:
    """True where the (case-insensitive) venue string is a core AI venue; never 'arxiv'."""
    v = pl.col(col).str.to_lowercase().str.strip_chars()
    return (v.str.contains('|'.join(AI_VENUE_PATTERNS)).fill_null(False)
            & ~v.str.contains('arxiv').fill_null(False))


def load_cache(path: Path | str = CACHE) -> tuple[pl.DataFrame, np.ndarray, np.ndarray]:
    """(ids [corpusid, row], X float16 memmap [n, 768], corpus mean float64 [768])."""
    path = Path(path)
    ids = pl.read_parquet(path / 'ids.parquet')
    X = np.load(path / 's2orc_specter2_base.f16.npy', mmap_mode='r')
    mu = np.load(path / 'mean.npy')
    return ids, X, mu


def center_normalize(X: np.ndarray, mu: np.ndarray) -> np.ndarray:
    """Centered, L2-normalized float32 copy of X (rows)."""
    Z = np.asarray(X, dtype=np.float32) - mu.astype(np.float32)
    return Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)


def _to_device(X, mu, device, block: int = 500_000):
    """All of X, centered + normalized, as one fp16 tensor on `device`."""
    import torch
    n, d = X.shape
    out = torch.empty((n, d), dtype=torch.float16, device=device)
    m = torch.as_tensor(np.asarray(mu, dtype=np.float32), device=device)
    for a in range(0, n, block):
        x = torch.as_tensor(np.asarray(X[a:a + block], dtype=np.float32), device=device) - m
        out[a:a + block] = torch.nn.functional.normalize(x, dim=1).half()
    return out


def spherical_kmeans(X, k: int, *, mu=None, iters: int = 30, seed: int = 0,
                     device: str = 'cuda:0', init_sample: int = 500_000,
                     block: int = 500_000, tol: float = 1e-4, verbose: bool = True):
    """Cosine k-means. X: [n, d] array (float16 memmap ok); mu: centering vector (None = no
    centering). Returns (labels int32 [n], centroids float32 [k, d], inertia per iteration),
    where inertia = sum over points of (1 - cosine to its centroid)."""
    import torch
    g = torch.Generator(device='cpu').manual_seed(seed)
    n, d = X.shape
    mu = np.zeros(d) if mu is None else mu
    Xg = _to_device(X, mu, device)

    # k-means++ seeding on a sample (D^2 sampling with D = 1 - cosine)
    s = Xg[torch.randperm(n, generator=g)[:min(init_sample, n)].to(device)].float()
    C = torch.empty((k, d), device=device)
    C[0] = s[torch.randint(len(s), (1,), generator=g).item()]
    dmin = (1 - s @ C[0]).clamp_min(0)
    for j in range(1, k):
        p = (dmin ** 2).cpu()
        idx = torch.multinomial(p / p.sum(), 1, generator=g).item() if p.sum() > 0 \
            else torch.randint(len(s), (1,), generator=g).item()
        C[j] = s[idx]
        dmin = torch.minimum(dmin, (1 - s @ C[j]).clamp_min(0))
    del s

    labels = torch.full((n,), -1, dtype=torch.int64, device=device)
    history = []
    for it in range(iters):
        sums = torch.zeros((k, d), device=device)
        counts = torch.zeros(k, device=device)
        inertia, changed = 0.0, 0
        Ch = C.half()
        for a in range(0, n, block):
            xb = Xg[a:a + block]
            sim, lab = (xb @ Ch.T).float().max(dim=1)
            changed += int((lab != labels[a:a + block]).sum())
            labels[a:a + block] = lab
            inertia += float((1 - sim).sum())
            sums.index_add_(0, lab, xb.float())
            counts.index_add_(0, lab, torch.ones_like(sim))
        empty = (counts == 0).nonzero().flatten()
        if len(empty):   # reseed empty clusters with random points
            pick = torch.randint(n, (len(empty),), generator=g).to(device)
            sums[empty] = Xg[pick].float()
        C = torch.nn.functional.normalize(sums, dim=1)
        history.append(inertia)
        frac = changed / n
        if verbose:
            print(f'  k={k} iter {it}: inertia {inertia:,.0f}, changed {frac:.4%}, '
                  f'empty {len(empty)}', flush=True)
        if it > 0 and frac < tol:
            break
    out = labels.cpu().numpy().astype(np.int32), C.cpu().numpy(), history
    del Xg
    torch.cuda.empty_cache() if device.startswith('cuda') else None
    return out


def ai_direction(Z_anchor: np.ndarray, years_anchor: np.ndarray, Z_rest: np.ndarray) -> np.ndarray:
    """Unit 'AI vector': year-balanced mean of anchor vectors minus the mean of non-anchor
    vectors (inputs already centered + normalized)."""
    ys = np.unique(years_anchor)
    a = np.mean([Z_anchor[years_anchor == y].mean(0) for y in ys], axis=0)
    v = a - Z_rest.mean(0)
    return v / np.linalg.norm(v)


def youden_threshold(pos: np.ndarray, neg: np.ndarray) -> tuple[float, float]:
    """(threshold maximizing TPR - FPR, ROC AUC) for scores where higher = positive."""
    s = np.concatenate([pos, neg]); y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    o = np.argsort(-s); s, y = s[o], y[o]
    tpr = np.cumsum(y) / y.sum(); fpr = np.cumsum(1 - y) / (1 - y).sum()
    j = np.argmax(tpr - fpr)
    auc = float(np.trapezoid(np.r_[0, tpr], np.r_[0, fpr]))
    return float(s[j]), auc


def label_topics(labels: np.ndarray, docs: list[str], n_words: int = 10,
                 min_df: int = 3) -> pl.DataFrame:
    """c-TF-IDF keywords for given cluster labels (BERTopic manual mode: no UMAP/HDBSCAN)."""
    from bertopic import BERTopic
    from bertopic.cluster import BaseCluster
    from bertopic.dimensionality import BaseDimensionalityReduction
    from sklearn.feature_extraction.text import CountVectorizer
    tm = BERTopic(umap_model=BaseDimensionalityReduction(), hdbscan_model=BaseCluster(),
                  vectorizer_model=CountVectorizer(stop_words='english', ngram_range=(1, 2), min_df=min_df),
                  top_n_words=n_words, verbose=False)
    y = np.asarray(labels)
    # dummy embeddings: manual mode never uses them, and passing none makes BERTopic
    # load and run a sentence-transformer over every doc
    tm.fit(docs, embeddings=np.zeros((len(docs), 2), dtype=np.float32), y=y)
    # BERTopic renumbers topics by size after fitting; map its ids back to ours via the docs
    back = {}
    for t_new, t_ours in zip(tm.topics_, y):
        assert back.setdefault(int(t_new), int(t_ours)) == int(t_ours), 'non-bijective topic map'
    rows = [{'topic': back[t], 'keywords': ', '.join(w for w, _ in tm.get_topic(t)[:n_words])}
            for t in sorted(back)]
    return pl.DataFrame(rows).sort('topic')


def table4_sample(outcome: str = 'i_3', year_min: int = 2010, premium: str = PREMIUM_PATH) -> pl.DataFrame:
    """The Table 4 capacity sample (citations.ipynb filters) with its regressors, from the
    premium cache + the floor1 capacity table: papers with both FP32 and memory specs, positive
    capacity and devices, a field, and a closed citation window."""
    from accelscan.paths import capacity_key, get_corpus, s3_uri
    from accelscan.registry import load_registry
    from accelscan.s3 import storage_options
    k = int(outcome.split('_')[1])
    cap = pl.read_parquet(s3_uri(capacity_key(get_corpus('s2orc'), load_registry().version, 'p1',
                                              'qwen3-14b', 'floor1')), storage_options=storage_options(),
                          columns=['corpusid', 'reported_fp32_gflops', 'reported_vram_gb',
                                   'total_devices', 'spec_missing_fp32', 'spec_missing_vram'])
    d = (pl.read_parquet(premium, storage_options=storage_options())
         .join(cap, on='corpusid', how='inner')
         .filter(pl.col('year').is_between(year_min, 2025 - k) & pl.col(outcome).is_not_null()
                 & pl.col('field').is_not_null() & ~pl.col('spec_missing_fp32')
                 & ~pl.col('spec_missing_vram') & (pl.col('reported_fp32_gflops') > 0)
                 & (pl.col('reported_vram_gb') > 0) & (pl.col('total_devices') > 0)))
    return d.with_columns(
        y=(1 + pl.col(outcome)).log(),
        l2_fp32=pl.col('reported_fp32_gflops').log(2), l2_vram=pl.col('reported_vram_gb').log(2),
        l2_devices=pl.col('total_devices').log(2),
        year_f=pl.col('year').cast(pl.String),
        log_refs=(1 + pl.col('referencecount').fill_null(0)).log(),
        log_authors=(1 + pl.col('n_authors').fill_null(0)).log(),
    ).with_columns(l2_fp32_dev=pl.col('l2_fp32') - pl.col('l2_devices'),
                   l2_vram_dev=pl.col('l2_vram') - pl.col('l2_devices'))
