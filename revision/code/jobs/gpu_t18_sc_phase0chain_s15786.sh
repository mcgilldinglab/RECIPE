# T18 (29 Nov, user: try seeds 15 / 7 / 8 / 6 for the single-cell Fig. 6): one array task per phase-0 (self-learning) seed S, same procedure as
# gpu_t18_sc_phase0_oldppi.sh + gpu_t18_sc_chain_oldppi.sh (old single-cell PPI, true NC2 phase-0 pausing, chain v3 k = 3, corrected pausing);
# stage-2 seeds include 15 7 8 6 12 themselves. Outputs results/sc_oldppi_nckd/phase0_s$S, results/round2_b2/fig6_chain_v3/scold_s$S.
set -e; SL=(15 7 8 6); S=${SL[$SLURM_ARRAY_TASK_ID]}; echo "phase-0 seed $S"
cd /scratch/luyingsu/recipe/RECIPE; md5sum data/pausing/human_nc2_pause.csv | grep -q ^904fd9e473013e467a296b80ddcb475d
P0=/scratch/luyingsu/recipe/revision/server_b/results/sc_oldppi_nckd/phase0_s$S; test ! -e $P0
PYTHONPATH=/scratch/luyingsu/recipe/RECIPE/scripts:/scratch/luyingsu/recipe/RECIPE/src python -u scripts/run_module_d.py --assay scriboseq --steps phase0 --train-phase0 --seed $S --device cuda \
  --phase0-split-csv data/splits/single_cell_self_learning_seed12.csv --phase0-pause-csv data/pausing/human_nc2_pause.csv \
  --ppi-csv data/networks/single_cell_transfer_ppi.csv --output-dir $P0
cd /scratch/luyingsu/recipe; export PAUSE=corrected DOWNSAMPLE=0 SEEDS="15 7 8 6 12 123 0 1 42 3"
python -u revision/server_b/code/round2/b2_fig6_chain_v3.py scold_s$S $P0/phase0/phase0_bulk_self_learning_model.pth RECIPE/data/networks/single_cell_transfer_ppi.csv
