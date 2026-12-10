"""Topic neighborhoods: GPU spherical k-means over all cached S2ORC embeddings (2010-2025),
plus c-TF-IDF labels for one k.

Reads the local embedding cache from `embed_cache_build.py`. For each k writes, to OUT
(default config.EMBED_RESULTS on S3, which the notebooks read; a rerun replaces it for
all users, so smoke runs pass a local --out):
    neighborhoods_k{k}.parquet     corpusid, nbhd
    centroids_k{k}.npy             float32 [k, 768] (centered, normalized space)
    kmeans_k{k}.json               inertia per iteration, seed, ARI vs a second seed (if run)
and for --label-k:
    topics_k{k}.parquet            nbhd, size, keywords, rep_titles (3 titles nearest the centroid)

Labels come from BERTopic's manual mode on up to --docs-per-topic sampled title+abstract docs
per neighborhood (abstracts: the 2026-02-10 S2 release, the one the embeddings were built from).

    python -m accelscan.scripts.neighborhoods_fit --limit 300000 --k 50 --label-k 50 --docs-per-topic 30 --out output/embeddings_smoke  # smoke
    python -m accelscan.scripts.neighborhoods_fit                                   # full: k=250,1000,4000; ARI + labels at k=1000
"""
import argparse
import io
import json
import time

import numpy as np
import polars as pl

from accelscan import embedding_analysis as ea
from accelscan.config import EMBED_RESULTS, PAPERS_PREFIX
from accelscan.meta import read_by_part
from accelscan.s3 import make_s3_client, storage_options, write_bytes, write_parquet

ABSTRACTS_0210 = 'data/semanticscholar/2026-02-10/processed/abstracts/parts/'


def label(ids: pl.DataFrame, X, mu, labels, C, k: int, per_topic: int, seed: int,
          abs_parts: int | None = None) -> pl.DataFrame:
    d = ids.with_columns(nbhd=pl.Series(labels))
    sizes = d.group_by('nbhd').agg(size=pl.len())
    samp = (d.with_columns(r=pl.int_range(pl.len()).shuffle(seed=seed).over('nbhd'))
            .filter(pl.col('r') < per_topic).drop('r'))
    titles = (pl.scan_parquet(f'{PAPERS_PREFIX}*.parquet').select('corpusid', 'title')
              .join(samp.lazy().select('corpusid'), on='corpusid', how='semi').collect())
    abstracts = read_by_part(ABSTRACTS_0210, ['corpusid', 'abstract'], so=storage_options(),
                             client=make_s3_client(), ids=samp.select('corpusid'),
                             text_col='abstract', n_parts=abs_parts, label='abstracts')
    samp = (samp.join(titles, on='corpusid', how='left').join(abstracts, on='corpusid', how='left')
            .filter(pl.col('title').is_not_null() | pl.col('abstract').is_not_null()))
    docs = (samp['title'].fill_null('') + '. ' + samp['abstract'].fill_null('')).to_list()
    kw = ea.label_topics(samp['nbhd'].to_numpy(), docs).rename({'topic': 'nbhd'})
    # representative titles: sampled members closest to their centroid
    Z = ea.center_normalize(X[samp['row'].to_numpy()], mu)
    sim = (Z * C[samp['nbhd'].to_numpy()]).sum(1)
    reps = (samp.with_columns(sim=pl.Series(sim)).filter(pl.col('title').is_not_null())
            .sort('sim', descending=True).group_by('nbhd', maintain_order=True)
            .agg(rep_titles=pl.col('title').head(3)))
    return (sizes.join(kw.with_columns(pl.col('nbhd').cast(sizes['nbhd'].dtype)), on='nbhd', how='left')
            .join(reps, on='nbhd', how='left').sort('nbhd'))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--k', type=int, nargs='+', default=[250, 1000, 4000])
    ap.add_argument('--label-k', type=int, default=1000)
    ap.add_argument('--ari-k', type=int, nargs='*', default=[1000], help='k values to refit with a second seed')
    ap.add_argument('--iters', type=int, default=30)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--docs-per-topic', type=int, default=150)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--limit', type=int, help='smoke: a random sample of N cached papers')
    ap.add_argument('--out', default=EMBED_RESULTS)
    ap.add_argument('--abs-parts', type=int, help='smoke: read only the first N abstract parts for labels')
    args = ap.parse_args()
    out = args.out.rstrip('/')

    ids, X, mu = ea.load_cache()
    if args.limit:   # smoke: a random sample (the lowest corpus ids are almost all old papers)
        idx = np.sort(np.random.default_rng(args.seed).choice(len(ids), args.limit, replace=False))
        ids, X = ids[idx].with_columns(row=pl.int_range(args.limit)), np.asarray(X[idx])
    print(f'{len(ids):,} papers', flush=True)
    for k in args.k:
        t0 = time.time()
        lab, C, hist = ea.spherical_kmeans(X, k, mu=mu, iters=args.iters, seed=args.seed, device=args.device)
        meta = {'k': k, 'seed': args.seed, 'iters_run': len(hist), 'inertia': hist,
                'seconds': round(time.time() - t0)}
        if k in args.ari_k:
            from sklearn.metrics import adjusted_rand_score
            lab2 = ea.spherical_kmeans(X, k, mu=mu, iters=args.iters, seed=args.seed + 1,
                                       device=args.device, verbose=False)[0]
            meta['ari_vs_seed_plus_1'] = float(adjusted_rand_score(lab, lab2))
        write_parquet(pl.DataFrame({'corpusid': ids['corpusid'], 'nbhd': lab}), f'{out}/neighborhoods_k{k}.parquet')
        buf = io.BytesIO(); np.save(buf, C)
        write_bytes(f'{out}/centroids_k{k}.npy', buf.getvalue())
        write_bytes(f'{out}/kmeans_k{k}.json', json.dumps(meta, indent=1).encode())
        sizes = np.bincount(lab, minlength=k)
        print(f'k={k}: {meta["seconds"]}s, {len(hist)} iters, sizes min/median/max '
              f'{sizes.min()}/{int(np.median(sizes))}/{sizes.max()}'
              + (f', ARI {meta["ari_vs_seed_plus_1"]:.3f}' if 'ari_vs_seed_plus_1' in meta else ''), flush=True)
        if k == args.label_k:
            topics = label(ids, X, mu, lab, C, k, args.docs_per_topic, args.seed, args.abs_parts)
            write_parquet(topics, f'{out}/topics_k{k}.parquet')
            print(f'wrote topics_k{k}.parquet', flush=True)


if __name__ == '__main__':
    main()
