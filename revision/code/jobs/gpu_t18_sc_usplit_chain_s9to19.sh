# Rorqual copy (3 Dec): phase-0 seeds 9-19 without 15 (15 runs in job 28405048), array 0-9.
# T18 (2 Dec, user: rerun the single-cell chain with one split and no test-set selection): per phase-0 seed S (15 / 7 / 8 / 6, as the
# earlier seed search; Fig. 6 = 15, fixed in advance): phase 0 with the unified split (results/sc_unified_split, = stage-2 split), then
# chain v4 (stage-1 fine-tuning on the same split, stage 2 early-stopped on validation genes). Stage-2 seeds: 15 (Fig. 6), 0 8 12 24 48
# (Fig. 7f), 7 6 123 42 (stability). Same network, pausing and procedure as gpu_t18_sc_phase0chain_s15786.sh otherwise.
set -euo pipefail; SL=(9 10 11 12 13 14 16 17 18 19); S=${SL[$SLURM_ARRAY_TASK_ID]}; echo "phase-0 seed $S"
SPLIT=/scratch/luyingsu/recipe/revision/server_b/results/sc_unified_split/single_cell_unified_split_rs42.csv
cd /scratch/luyingsu/recipe/RECIPE; md5sum data/pausing/human_nc2_pause.csv | grep -q ^904fd9e473013e467a296b80ddcb475d
P0=/scratch/luyingsu/recipe/revision/server_b/results/sc_usplit/phase0_s$S; test ! -e $P0
PYTHONPATH=/scratch/luyingsu/recipe/RECIPE/scripts:/scratch/luyingsu/recipe/RECIPE/src python -u scripts/run_module_d.py --assay scriboseq --steps phase0 --train-phase0 --seed $S --device cuda \
  --phase0-split-csv $SPLIT --phase0-pause-csv data/pausing/human_nc2_pause.csv \
  --ppi-csv data/networks/single_cell_transfer_ppi.csv --output-dir $P0
cd /scratch/luyingsu/recipe; export PAUSE=corrected DOWNSAMPLE=0 SEEDS="15 0 8 12 24 48 7 6 123 42"
python -u revision/server_b/code/round2/b2_fig6_chain_v4_usplit.py scu_s$S $P0/phase0/phase0_bulk_self_learning_model.pth RECIPE/data/networks/single_cell_transfer_ppi.csv
