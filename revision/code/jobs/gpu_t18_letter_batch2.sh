# T18 (30 Nov, user: letter figures on the original network, batch 2). Array: 0 = S13a single-cell k (scold_s15 chain, s13a_knn_scold.py);
# 1 = S31/S32 mouse liver + mESC zero-shot and within-study retraining (b1_external_mouse.py, PPI_SET=big = original network, frozen/retrain
# protocol unchanged, checkpoints moduleA_retrain_orig mouse seeds 0 1 8 12 48); 2 = S34 LCL 60 donors (b4_battle.py, PPI_SET=big, checkpoints
# moduleA_retrain_orig human seeds 0 1 8 12 48, per-donor BAM pausing). Outputs: new folders (OUT_SUFFIX=_oldppi_orig_letterv9).
set -euo pipefail; B=/scratch/luyingsu/recipe/revision/server_b; i=$SLURM_ARRAY_TASK_ID
export RECIPE_PPI=published RECIPE_PAUSE=original_mousekd RIBO_DIR='processed_userpipe/{r}/nodedup' RIBO_TAG=userpipe_nodedup OUT_SUFFIX=_oldppi_orig_letterv9
if [ $i -eq 0 ]; then python -u $B/code/rebuttal/s13a_knn_scold.py $B/results/s13a_knn_scold_s15
elif [ $i -eq 1 ]; then export PPI_SET=big CKPT_FMT=$B/results/v2_reruns/pausefix/moduleA_retrain_orig/mouse/seed{s}/model.pth; cd $B/code/round2; python -u b1_external_mouse.py
else export PPI_SET=big PAUSE_SOURCE=bam CKPT_FMT=$B/results/v2_reruns/pausefix/moduleA_retrain_orig/human/seed{s}/model.pth; cd $B/code/round2; python -u b4_battle.py; fi
