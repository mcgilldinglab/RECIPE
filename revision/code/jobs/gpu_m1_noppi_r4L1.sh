# 10 Dec: r4L1 version (phase 0 of the r4L1 run, current package = non-negative output). 8 Dec (PR #6 M1 ablation c: no PPI-neighbour base feature; copy of r4 run). Orig: rerun 293T + external with the revised single-cell code): same as gpu_confirm_new_splits.sh (10 new splits, 10 phase-2 seeds,
# condition module centring all) with the package worktree github_RECIPE_r4 (branch sc-v2-head-dev: head_mode gene, deviation_smoothing knn).
# Phase 0 is not affected by the change -> reuse the phase-0 checkpoint of the original confirmation run of the same split (identical code/data).
set -euo pipefail; SL=(3 4 6 10 13 14 17 18 19 20); S=${SL[$SLURM_ARRAY_TASK_ID]}
R=/scratch/luyingsu/recipe; G=$R/github_RECIPE_r4/RECIPE; O=$R/revision/server_b/results/confirm_new_splits_r4L1_noppi/s$S; test ! -e $O/single_cell_v2/single_cell_v2_summary.json
P0=$R/revision/server_b/results/confirm_new_splits_r4L1/s$S/phase0/phase0_bulk_self_learning_model.pth; test -s $P0
cd $G; git -C $R/github_RECIPE_r4 log -1 --format="package commit %h %s"; git -C $R/github_RECIPE_r4 diff --stat | tail -1
PYTHONPATH=$G/scripts:$G/src python -u scripts/run_module_d.py --assay scriboseq --scriboseq-model v2 --device cuda \
  --split-csv $R/revision/server_b/results/sc_unified_split/single_cell_split_rs$S.csv --seed $S --graph-seed $S --phase0-checkpoint $P0 \
  --phase2-seeds 15,0,8,12,24,48,7,6,123,42 --translatome-csv $R/revision/server_b/results/pkg_v2_parity/translatome_an2020.csv --condition-centring all \
  --head-mode gene --deviation-smoothing knn --base-features no_ppi \
  --sequence-npy $R/RECIPE/data/bulk/single_cell_transfer_sequence.npy --ppi-csv $R/RECIPE/data/networks/single_cell_transfer_ppi.csv --output-dir $O
