"""Field-definition check (supplement): patched copies of trends / field_capacity /
citations that count each paper in EVERY s2-fos-model field, for figs 3, 8 and 14.

A paper counts once per field and once in "Other fields"; pooled lines are unchanged
(deduped), and Fig 14's citation panel stays first-field (same regressions as Fig 12).
Copies are truncated after the figure cell, so no paper table is rewritten; figures go
to output/analysis/multifield/<nb>/. Needs the cache from multifield_build_cache.py.

    python -m accelscan.scripts.multifield_make_nbs
    # then execute output/analysis/multifield/*_mf.ipynb with nbclient from the repo root
"""
import json, sys
SP = sys.argv[1] if len(sys.argv) > 1 else 'output/analysis/multifield'
MF = f"{SP}/mf.parquet"

def load(p): return json.load(open(p))
def src(c): return ''.join(c['source'])
def setsrc(c, s): c['source'] = s
def sub(s, a, b):
    assert s.count(a) == 1, (a, s.count(a)); return s.replace(a, b)
def code(s): return {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': s}
def save(nb, cells, name):
    for c in cells:
        if c['cell_type'] == 'code': c['outputs'] = []; c['execution_count'] = None
    nb['cells'] = cells; json.dump(nb, open(f'{SP}/{name}', 'w'), indent=1)

MF_LOAD = f"MF = pl.read_parquet('{MF}')  # corpusid -> s2-fos-model fields\n"
def explode(df, key='corpusid'):
    return (f"{df}.drop('field').join(MF.rename({{'corpusid': '{key}'}}), on='{key}', how='left')"
            f".explode('fields').rename({{'fields': 'field'}})")

# --- trends: fig 3 (cell 15) ---------------------------------------------------
nb = load('notebooks/trends.ipynb'); C = nb['cells']
setsrc(C[1], sub(src(C[1]), "setup_figures('trends')", "setup_figures('multifield/trends')"))
s = src(C[15])
s = sub(s, "fd = (papers.filter(pl.col('field').is_not_null())",
        MF_LOAD + "pm = " + explode('papers') + "\n"
        "fields_top_mf = (pm.filter(pl.col('field').is_not_null() & pl.col('accel_any')).group_by('field')"
        ".agg(n=pl.len()).sort('n', descending=True).head(TOP_FIELDS)['field'].to_list())\n"
        "print('multi-field top fields:', fields_top_mf)\n"
        "fd = (pm.filter(pl.col('field').is_not_null())")
s = sub(s, "      .group_by('seg', 'year').agg(n=pl.len(), used=pl.col('accel_used').mean())",
        "      .unique(['corpusid', 'seg'])\n      .group_by('seg', 'year').agg(n=pl.len(), used=pl.col('accel_used').mean())")
setsrc(C[15], s)
save(nb, C[:16], 'trends_mf.ipynb')

# --- field_capacity: fig 8 (cell 9) -------------------------------------------
nb = load('notebooks/combined/field_capacity.ipynb'); C = nb['cells']
setsrc(C[1], sub(src(C[1]), "setup_figures('combined/field_capacity')",
                 "setup_figures('multifield/field_capacity')"))
s = src(C[5])
s = sub(s, "    papers, top = load_papers(corpus, PROMPT_VERSION, MODEL_TAG)\n",
        "    papers, top = load_papers(corpus, PROMPT_VERSION, MODEL_TAG)\n"
        "    if corpus == 's2orc':\n        papers = " + explode('papers') + "\n")
s = sub(s, "           .with_columns(seg=", "           .with_columns(_pid=pl.col(c.key).cast(pl.String), seg=")
setsrc(C[5], MF_LOAD + s)
s = src(C[7])
s = sub(s, "    pooled = _spread(d, ['year'], min_n)", "    pooled = _spread(d.unique('_pid'), ['year'], min_n)")
s = sub(s, "        per = _spread(d, ['seg', 'year'])", "        per = _spread(d.unique(['_pid', 'seg']), ['seg', 'year'])")
setsrc(C[7], s)
save(nb, C[:10], 'field_capacity_mf.ipynb')

# --- citations: fig 14 (cell 29), panels 1-3 only ---------------------------------
nb = load('notebooks/citations.ipynb'); C = nb['cells']
i = next(i for i, c in enumerate(C) if "setup_figures(" in src(c))
setsrc(C[i], src(C[i]).replace("setup_figures('citations')", "setup_figures('multifield/citations')"))
assert 'multifield' in src(C[i]), src(C[i])
s = src(C[29])
s = sub(s, "pa = papers_all.filter(", MF_LOAD + "pa = " + explode('papers_all') + ".filter(")
# pool non-top fields into one label so a paper counts once in Other, then dedupe
s = sub(s, "growth = usage_growth_by_field(pa, top_fields)",
        "pa = (pa.with_columns(field=pl.when(pl.col('field').is_in(top_fields)).then(pl.col('field'))"
        ".otherwise(pl.lit('Other fields'))).unique(['corpusid', 'field']))\n"
        "growth = usage_growth_by_field(pa, top_fields)")
s = sub(s, "capf = top_seg(raw.filter(pl.col('field').is_not_null()))",
        "capf = top_seg(" + explode('raw') + ".filter(pl.col('field').is_not_null())).unique([KEY, 'field_top'])")
s = sub(s, "    all_med = v.filter(pl.col('year') == 2025)[col].median()",
        "    all_med = v.filter(pl.col('year') == 2025).unique(KEY)[col].median()")
setsrc(C[29], s)
save(nb, C[:30], 'citations_mf.ipynb')
print('ok')
