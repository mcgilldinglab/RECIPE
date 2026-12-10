#!/bin/bash
# 7 Dec: P42 brain Ribo-seq (GSE94982 SRR5262884/5) -> userpipe part A / B (no dedup) -> same-tissue phase 0 -> RIBOmap brain rerun + eval
set -euo pipefail
cd /lustre10/scratch/luyingsu/recipe/revision/server_b/code/external_ribo
export SPECIES=mouse ADAPTERS="-a AGATCGGAAGAGCACACGTCTGAACTCCAGTCA" UTRIM=0 DEDUP=none
A=$(sbatch --parsable -J gse94982_brain --array=1-2 --export=ALL userpipe_partA.sbatch)
B=$(sbatch --parsable -J gse94982_brain --array=1-2 --dependency=afterok:$A --export=ALL userpipe_partB.sbatch)
cd ../tissue
P=$(sbatch --parsable -J brain_phase0 --dependency=afterok:$B jobs/gpu_brain_phase0.sbatch)
P0=/lustre10/scratch/luyingsu/recipe/revision/server_b/results/tissue_ribomap/phase0_p42brain
S=$(sbatch --parsable -J brain_ribomap_p0 --dependency=afterok:$P --export=ALL,SPLIT_SEED=0,OUT_TAG=s0_p42brain,PHASE0_CKPT=$P0/phase0_best.pth,PAUSE_NPY=$P0/pause_p42_brain.npy jobs/gpu_brain_ribomap.sbatch)
echo "partA $A partB $B phase0 $P brain $S"
