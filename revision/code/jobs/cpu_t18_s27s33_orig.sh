# T18 (30 Nov, user: S27/S33 frozen models on the original network, as fast as possible): every zero-shot evaluation of the R5C1 overview
# (capture_all.sh steps + infer_cl2 + infer_deep), unchanged scripts run through capture_run_orig.py / run_with_orig_hook.py (orig_hook:
# original graphs + original-network checkpoints). Array 0-21: task % 11 = step, task < 11 -> ORIG_MODE=single (Figure 3 models: human published
# 15, mouse retrained 32), else ensemble (moduleA_retrain_orig seeds 0 1 8 12 48). Outputs results/r5c1_capture_oldppi_<mode>_20261130/<step>.
set -uo pipefail; i=$SLURM_ARRAY_TASK_ID; k=$((i % 11)); MODE=$([ $i -lt 11 ] && echo single || echo ensemble); export ORIG_MODE=$MODE RECIPE_PAUSE=recomputed RECIPE_PPI=published
R=/scratch/luyingsu/recipe/revision/server_b; C=$R/code/rebuttal/r5c1_overview; X=/scratch/luyingsu/recipe/external; O=$R/results/r5c1_capture_oldppi_${MODE}_20261130
mkdir -p $O; cd $C
case $k in
  0) python -u capture_run_orig.py $X/benchmark_baselines/bench_human.py $O/human human chothani hcc snca brainorg hesc_cardio hesc_ph celllines ;;
  1) python -u capture_run_orig.py $X/benchmark_baselines/bench_mouse_battle.py $O/gse94982 gse94982 gse94982 ;;
  2) python -u capture_run_orig.py $X/benchmark_baselines/bench_mouse_battle.py $O/eef2 eef2 eef2 ;;
  3) python -u capture_run_orig.py $X/benchmark_baselines/bench_mouse_battle.py $O/mesc mesc mesc ;;
  4) python -u capture_run_orig.py $X/benchmark_baselines/bench_mouse_battle.py $O/battle battle battle ;;
  5) python -u capture_run_orig.py $X/benchmark_baselines/bench_inhouse.py $O/labwt labwt labwt ;;
  6) python -u capture_run_orig.py $X/mouse_celllines_ribo_20261102/code/infer_mouse_panel.py $O/mouse_panel mouse_panel ;;
  7) python -u capture_run_orig.py $X/tissue_more_20261103/code/eval_tissue_more.py $O/tissue_more tissue_more all ;;
  8) python -u capture_run_orig.py $X/mouse_tissue_unpaired_20261105/code/eval_mouse_tissue_unpaired.py $O/mouse_unpaired mouse_unpaired ;;
  9) python -u run_with_orig_hook.py $C/infer_cl2.py $O/cl2 $R/results/r5c1_allcells_20261107 ;;
  10) python -u run_with_orig_hook.py $C/infer_deep.py $O/deep ;;
esac
