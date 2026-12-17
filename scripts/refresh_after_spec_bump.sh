#!/bin/bash
# Rebuild everything downstream of the registry after a SPEC-ONLY registry bump
# (spec values changed; model ids/aliases did not, so no scan or LLM rerun).
# Runs locally in two parallel waves; logs go to output/logs/spec_refresh/.
#
#   wave 1: analytic tables, capacity (both count policies), precision -- both corpora,
#           all independent, written to S3 under the new registry version
#   wave 2: paper tables (registry/methods/growth) and the spec-dependent notebooks,
#           which read wave 1's outputs. Figures land in output/analysis/<notebook>/
#           and still need copying into paper/figures/.
#
#   bash scripts/refresh_after_spec_bump.sh            # both waves
#   bash scripts/refresh_after_spec_bump.sh 2          # wave 2 only
set -uo pipefail   # run from the repo root
set -a; source .env; set +a
PY=${PY:-$HOME/.conda/envs/accelscan/bin/python}
LOG=output/logs/spec_refresh; mkdir -p "$LOG"
export PYTHONUNBUFFERED=TRUE

run() {   # run <name> <args...>: background job, log to $LOG/<name>.log
    local name=$1; shift
    ( "$PY" "$@" > "$LOG/$name.log" 2>&1 && echo "ok    $name" || echo "FAIL  $name (see $LOG/$name.log)" ) &
}

if [ "${1:-1}" = 1 ]; then
    echo "wave 1: $(date)"
    run denominator_s2orc   -m accelscan.denominator --corpus s2orc
    run denominator_arxiv   -m accelscan.denominator --corpus arxiv --skip-citations
    run compute_s2orc       -m accelscan.compute --corpus s2orc
    run compute_s2orc_expl  -m accelscan.compute --corpus s2orc --count-policy explicit
    run compute_arxiv       -m accelscan.compute --corpus arxiv
    run compute_arxiv_expl  -m accelscan.compute --corpus arxiv --count-policy explicit
    run precision_s2orc     -m accelscan.precision --corpus s2orc
    run precision_arxiv     -m accelscan.precision --corpus arxiv
    wait
fi

echo "wave 2: $(date)"
run registry_stats      -m accelscan.scripts.registry_stats
run methods_stats       -m accelscan.scripts.methods_stats
run growth_stats        -m accelscan.scripts.growth_stats
for nb in notebooks/capacity notebooks/arxiv/capacity notebooks/combined/capacity_frontier \
          notebooks/combined/field_capacity notebooks/citations notebooks/citations_topics \
          notebooks/ai_share_paper; do
    run "nb_$(echo "$nb" | tr / _)" -m accelscan.scripts.run_notebook "$nb.ipynb"
done
wait
echo "done: $(date)"
