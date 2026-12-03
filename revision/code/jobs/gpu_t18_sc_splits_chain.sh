# 3 Dec (user): T18 chain with DIFFERENT gene splits, split seeds 0 5 12 1105 1. Within a run phase 0, stage-1 fine-tuning and stage 2 share
# the split (SPLIT_SEED -> b2_sc_stage2 train/test/val; split CSV for phase 0). Phase-0 seed = split seed; stage-2 seeds as T18.
set -euo pipefail; SL=(0 5 12 1105 1); S=${SL[$SLURM_ARRAY_TASK_ID]}; export SPLIT_SEED=$S; echo "split seed $S"
R=/scratch/luyingsu/recipe; SPLIT=$R/revision/server_b/results/sc_unified_split/single_cell_split_rs$S.csv
cd $R/RECIPE; md5sum data/pausing/human_nc2_pause.csv | grep -q ^904fd9e473013e467a296b80ddcb475d
if [ -e $SPLIT ]; then  # shipped split file: must equal the one the code builds
  T=$(mktemp -u ${SPLIT%.csv}.check_XXXX.csv); python -u $R/revision/server_b/code/round2/build_unified_sc_split.py $T; cmp $T $SPLIT; rm -f $T
else python -u $R/revision/server_b/code/round2/build_unified_sc_split.py $SPLIT; fi
P0=$R/revision/server_b/results/sc_split/phase0_split$S; test ! -e $P0
PYTHONPATH=$R/RECIPE/scripts:$R/RECIPE/src python -u scripts/run_module_d.py --assay scriboseq --steps phase0 --train-phase0 --seed $S --device cuda \
  --phase0-split-csv $SPLIT --phase0-pause-csv data/pausing/human_nc2_pause.csv \
  --ppi-csv data/networks/single_cell_transfer_ppi.csv --output-dir $P0
cd $R; export PAUSE=corrected DOWNSAMPLE=0 SEEDS="15 0 8 12 24 48 7 6 123 42"
python -u revision/server_b/code/round2/b2_fig6_chain_v4_usplit.py split_s$S $P0/phase0/phase0_bulk_self_learning_model.pth RECIPE/data/networks/single_cell_transfer_ppi.csv
