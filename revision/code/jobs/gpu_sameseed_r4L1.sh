# 12 Dec (user: one seed for everything, try 0 5 15 12 8): r4L1 model with split seed = phase-0 seed = graph seed = phase-2 seed = S,
# phase 0 trained from scratch (as r4L1), k 3 and 5. Array i: k KL[i / 5], S SL[i % 5].
set -euo pipefail; KL=(3 5); SL=(0 5 15 12 8)
K=${KL[$((SLURM_ARRAY_TASK_ID / 5))]}; S=${SL[$((SLURM_ARRAY_TASK_ID % 5))]}
R=/scratch/luyingsu/recipe; G=$R/github_RECIPE_r4/RECIPE; O=$R/revision/server_b/results/sameseed_r4L1/k$K/s$S; test ! -e $O/single_cell_v2/single_cell_v2_summary.json
cd $G; git -C $R/github_RECIPE_r4 log -1 --format="package commit %h %s"; echo "k $K seed $S"
PYTHONPATH=$G/scripts:$G/src python -u scripts/run_module_d.py --assay scriboseq --scriboseq-model v2 --device cuda \
  --split-csv $R/revision/server_b/results/sc_unified_split/single_cell_split_rs$S.csv --seed $S --graph-seed $S \
  --phase2-seeds $S --translatome-csv $R/revision/server_b/results/pkg_v2_parity/translatome_an2020.csv --condition-centring all \
  --head-mode gene --deviation-smoothing knn --phase2-n-neighbors $K \
  --sequence-npy $R/RECIPE/data/bulk/single_cell_transfer_sequence.npy --ppi-csv $R/RECIPE/data/networks/single_cell_transfer_ppi.csv --output-dir $O
