#!/bin/bash
# 7 Dec: HSPC consistency check. SRA -> read-1 fastq (READ1_ONLY) -> userpipe part A / B (mouse, small-RNA adapter, no dedup) -> RECIPE + eval (INPUT=userpipe)
set -euo pipefail
T=/lustre10/scratch/luyingsu/recipe/revision/server_b/code/tissue
export SPECIES=mouse ADAPTERS="-a TGGAATTCTCGGGTGCCAAGG" UTRIM=0 CUTMODE=std DEDUP=none READ1_ONLY=1
cd $T/../external_ribo
C=$(sbatch --parsable -J hspc_wang2025 --array=1-24%8 --export=ALL $T/jobs/sra2fastq.sbatch)
A=$(sbatch --parsable -J hspc_wang2025 --array=1-24%8 --dependency=afterok:$C --export=ALL userpipe_partA.sbatch)
B=$(sbatch --parsable -J hspc_wang2025 --array=1-24%8 --dependency=afterok:$A --export=ALL userpipe_partB.sbatch)
cd $T/jobs; S=$(sbatch --parsable -J hspc_userpipe --dependency=afterok:$B --export=ALL,INPUT=userpipe,OUT_TAG=cv5_userpipe gpu_hspc.sbatch)
echo "hspc userpipe: sra2fastq $C partA $A partB $B recipe+eval $S"
