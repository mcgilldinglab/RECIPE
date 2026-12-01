# T18 (30 Nov, user): S24 network comparison with the corrected pausing (RECIPE_PAUSE=original_mousekd) for all three arms so they stay comparable:
# array 0 = original network, 1 = strict STRING (9606ppi_matrix), 2 = STRING v2; seeds 8 12 0 1 48 (train_eval.py unchanged); new output folder.
set -euo pipefail; export RECIPE_PAUSE=original_mousekd RECIPE_PPI=published
F=/scratch/luyingsu/recipe/revision/server_b/code/fig3_ppi_swap/train_eval.py; O=/scratch/luyingsu/recipe/revision/server_b/results/fig3_ppi_swap_oldppi_orig
P=(/scratch/luyingsu/recipe/RECIPE/data/networks/human_ppi_unknown.csv /scratch/luyingsu/recipe/from_A_rebuttal_final/my_project/data/9606ppi_matrix.csv /scratch/luyingsu/recipe/revision/server_b/results/fig3_ppi_swap_oldppi_orig/human_string12_v2_dense.csv)
T=(ppi_orig ppi9606 ppi9606v2); i=$SLURM_ARRAY_TASK_ID
# STRING v2 is stored as npz; train_eval.py reads dense csv only -> write the same matrix as a dense 0/1 csv once (same node order)
if [ $i -eq 2 ] && [ ! -s ${P[2]} ]; then mkdir -p $O; python -c "import scipy.sparse as sp, numpy as np, pandas as pd; m=sp.load_npz('/scratch/luyingsu/recipe/from_A_rebuttal_final/my_project/data/ppi_small_20261023/human_string12_v2.npz').toarray().astype(np.int8); pd.DataFrame(m).to_csv('${P[2]}', index=False)"; fi
python -I $F --ppi ${P[$i]} --tag ${T[$i]} --seeds 8 12 0 1 48 --out $O
