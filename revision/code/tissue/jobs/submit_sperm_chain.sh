#!/bin/bash
# 7 Dec: external validation B. SRA -> fastq (sra2fastq) -> userpipe part A / B (mouse, TruSeq adapter, no dedup) -> RECIPE + eval (gpu_sperm.sbatch)
set -euo pipefail
T=/lustre10/scratch/luyingsu/recipe/revision/server_b/code/tissue
export SPECIES=mouse ADAPTERS="-a AGATCGGAAGAGCACACGTCTGAACTCCAGTCAC" UTRIM=0 CUTMODE=std DEDUP=none
cd $T/../external_ribo
C=$(sbatch --parsable -J sperm_wang2020 --array=1-6 $T/jobs/sra2fastq.sbatch)
A=$(sbatch --parsable -J sperm_wang2020 --array=1-6 --dependency=afterok:$C --export=ALL userpipe_partA.sbatch)
B=$(sbatch --parsable -J sperm_wang2020 --array=1-6 --dependency=afterok:$A --export=ALL userpipe_partB.sbatch)
cd $T/jobs; S=$(sbatch --parsable -J sperm_recipe --dependency=afterok:$B gpu_sperm.sbatch)
echo "sperm: sra2fastq $C partA $A partB $B recipe+eval $S"
