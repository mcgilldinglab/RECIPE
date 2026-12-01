# T18 (27 Nov, user): Figure 2 Module B as the author's notebooks (2411代码整合预测已知标准化 final.ipynb c4 / 2411预测已知标准化ms 早停seed.ipynb c0-c1),
# notebook self loops (existing self loops kept), 10 seeds per species in parallel (array 0-9 human, 10-19 mouse).
# Differences from the notebooks: PPI = the unknown-protein PPI (human ppi_ebi_string_ppi3ensp_lr_IntAct_corummatrix4p_p.csv instead of
# 9606ppi_matrix.csv; mouse msppi_matrixppiebilr2BIOGRID_corum_uniport.csv = unchanged) and pausing RECIPE_PAUSE=original_mousekd
# (human published columns unchanged; mouse KD = C18-KD). Patience as moduleB_full_oldppi.py: 450 for human seed 12 (12new2), else 500.
set -euo pipefail
export RECIPE_PAUSE=original_mousekd OUT_NAME=moduleB_oldppi_nbsl_10seeds
S=(0 1 8 12 48 2 3 4 5 6); i=$SLURM_ARRAY_TASK_ID
SP=$([ $i -lt 10 ] && echo human || echo mouse); s=${S[$((i % 10))]}; echo "task $i: $SP seed $s"
B=/scratch/luyingsu/recipe/revision/server_b
cd $B/code/v2_pausefix; python -u moduleB_full_oldppi_nbsl.py $SP $s
cd $B/code/rebuttal; python -u oldppi_moduleB_predict_nbsl.py $SP $s $B/results/fig2_oldppi_nbsl_10seeds/$SP/seed$s
