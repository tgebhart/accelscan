"""Embedding-analysis helpers: k-means recovers planted clusters, the AI direction points at
the anchors, and the venue matcher accepts AI venues while rejecting look-alikes."""
import numpy as np
import polars as pl

from accelscan import embedding_analysis as ea


def _planted(n_per=300, k=4, d=32, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(k, d)) * 3
    X = np.concatenate([c + rng.normal(size=(n_per, d)) for c in centers]).astype(np.float16)
    y = np.repeat(np.arange(k), n_per)
    return X, y


def _purity(labels, y):
    return sum(np.bincount(y[labels == c]).max() for c in np.unique(labels)) / len(y)


def test_spherical_kmeans_recovers_planted_clusters():
    X, y = _planted()
    # k-means is only locally optimal: keep the best of three seeds (multiple initializations)
    fits = [ea.spherical_kmeans(X, 4, device='cpu', seed=s, verbose=False) for s in range(3)]
    lab, C, hist = min(fits, key=lambda f: f[2][-1])
    assert lab.shape == (len(X),) and C.shape == (4, X.shape[1])
    assert _purity(lab, y) > 0.98
    assert np.allclose(np.linalg.norm(C, axis=1), 1, atol=1e-4)
    assert all(b <= a + 1e-6 for a, b in zip(hist, hist[1:])), 'inertia must not increase'


def test_spherical_kmeans_is_seed_deterministic():
    X, _ = _planted(seed=1)
    a = ea.spherical_kmeans(X, 4, device='cpu', seed=3, verbose=False)[0]
    b = ea.spherical_kmeans(X, 4, device='cpu', seed=3, verbose=False)[0]
    assert (a == b).all()


def test_ai_direction_and_threshold_separate_anchors():
    rng = np.random.default_rng(2)
    d = 16
    ai = rng.normal(size=(400, d)) + np.r_[3.0, np.zeros(d - 1)]
    rest = rng.normal(size=(2000, d))
    mu = np.vstack([ai, rest]).mean(0)
    Za, Zr = ea.center_normalize(ai, mu), ea.center_normalize(rest, mu)
    v = ea.ai_direction(Za, np.repeat([2015, 2020], 200), Zr)
    assert v[0] > 0.9
    thr, auc = ea.youden_threshold(Za @ v, Zr @ v)
    assert auc > 0.95 and (Za @ v).mean() > thr > (Zr @ v).mean()


def test_ai_venue_matcher():
    df = pl.DataFrame({'venue': [
        'Neural Information Processing Systems', 'Computer Vision and Pattern Recognition',
        'IEEE Transactions on Pattern Analysis and Machine Intelligence', 'Neurocomputing',
        'AAAI Conference on Artificial Intelligence', 'ArXiv', 'arXiv.org',
        'Journal of Computational Physics', 'Pattern Recognition Letters',
        'Artificial Intelligence in Medicine', 'Physical Review B', None]})
    got = df.with_columns(ai=ea.ai_venue_expr())['ai'].to_list()
    assert got == [True, True, True, True, True, False, False, False, False, False, False, False]


def test_label_topics_keeps_our_topic_ids():
    """BERTopic renumbers topics by size; keywords must come back under OUR ids."""
    docs = (['protein folding structure prediction'] * 5 + ['galaxy cluster dark matter'] * 20
            + ['graph neural network node'] * 10)
    labels = np.array([7] * 5 + [3] * 20 + [11] * 10)
    kw = dict(ea.label_topics(labels, docs, n_words=10, min_df=1).iter_rows())
    assert 'protein' in kw[7] and 'galaxy' in kw[3] and 'graph' in kw[11]
