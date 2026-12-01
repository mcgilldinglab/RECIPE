# T18 (29 Nov, user: 20 more mouse Fig. 3 seeds): Module A reference design (= notebook 2411代码整合预测未知早停 ms copy.ipynb loop), mouse,
# seeds 19-38 (array 0-19), old unknown PPI, RECIPE_PAUSE=original_mousekd (set in the scripts); then replicate predictions + limma.
# Same scripts as gpu_t18_mA_retrain_orig_arr.sh; new seed folders only (existing seeds are skipped by the training script).
set -euo pipefail; s=$((19 + SLURM_ARRAY_TASK_ID)); echo "mouse seed $s"
cd /scratch/luyingsu/recipe/revision/server_b/code/v2_reruns/abundance_missingness_20261020
python -u run_moduleA_retrain_orig.py --designs reference --species mouse --seeds $s --device cuda
cd /scratch/luyingsu/recipe/revision/server_b/code/rebuttal
python -u moduleA_retrain_orig_predict.py mouse $s /scratch/luyingsu/recipe/revision/server_b/results/fig3_retrain_orig/mouse/seed$s
