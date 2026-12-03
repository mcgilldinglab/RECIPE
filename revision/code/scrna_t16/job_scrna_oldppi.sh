# T18 (8 Nov, user): Fig. 6d/e on the old PPI, bundled steps of run_scrna_oldppi.sh. STEP=p0: phase 0 with one pre-specified seed (P0_SEED, default 0) for C10 and SVEC;
# STEP=run COND=<C10|SVEC>: phases 1-3 for seeds 0 1 2 3 7 8 12 19 42 72; STEP=eval: seed-paired evaluation (as T16).
set -euo pipefail; cd /scratch/luyingsu/recipe; S=revision/server_b/code/scrna_t16/run_scrna_oldppi.sh
case $STEP in
p0)  for C in C10 SVEC; do bash $S phase0 $C ${P0_SEED:-0}; done ;;   # one pre-specified phase-0 seed (no selection)
run) for s in 0 1 2 3 7 8 12 19 42 72; do bash $S run $COND $s; done ;;
eval) bash $S eval 0 1 2 3 7 8 12 19 42 72 ;;
esac
