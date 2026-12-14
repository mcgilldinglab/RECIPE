# 12 Dec (user: k sensitivity of the current single-cell model): r4L1 run (gpu_confirm_new_splits_r4L1.sh) with phase-2 cell-graph k = K
# (k 3 = the r4L1 run itself). Phase 0 reused from r4L1 of the same split. Array i: k KL[i / 10], split SL[i % 10].
# Rule fixed BEFORE results: pick k with the highest median validation R^2 (all splits x seeds); ties (< 0.005) -> smaller k.
# Also reported (not used for selection): held-out r, 8 downstream tests, fold-change r, between-cell variance share.
set -euo pipefail; KL=(5 10 15 20 30 50); SL=(3 4 6 10 13 14 17 18 19 20)
K=${KL[$((SLURM_ARRAY_TASK_ID / 10))]}; S=${SL[$((SLURM_ARRAY_TASK_ID % 10))]}
R=/scratch/luyingsu/recipe; G=$R/github_RECIPE_r4/RECIPE; O=$R/revision/server_b/results/ksens_r4L1/k$K/s$S; test ! -e $O/single_cell_v2/single_cell_v2_summary.json
P0=$R/revision/server_b/results/confirm_new_splits_r4L1/s$S/phase0/phase0_bulk_self_learning_model.pth; test -s $P0
cd $G; git -C $R/github_RECIPE_r4 log -1 --format="package commit %h %s"; git -C $R/github_RECIPE_r4 diff --stat | tail -1; echo "k $K split $S"
PYTHONPATH=$G/scripts:$G/src python -u scripts/run_module_d.py --assay scriboseq --scriboseq-model v2 --device cuda \
  --split-csv $R/revision/server_b/results/sc_unified_split/single_cell_split_rs$S.csv --seed $S --graph-seed $S --phase0-checkpoint $P0 \
  --phase2-seeds 15,0,8,12,24,48,7,6,123,42 --translatome-csv $R/revision/server_b/results/pkg_v2_parity/translatome_an2020.csv --condition-centring all \
  --head-mode gene --deviation-smoothing knn --phase2-n-neighbors $K \
  --sequence-npy $R/RECIPE/data/bulk/single_cell_transfer_sequence.npy --ppi-csv $R/RECIPE/data/networks/single_cell_transfer_ppi.csv --output-dir $O
