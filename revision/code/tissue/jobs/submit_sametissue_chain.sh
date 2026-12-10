#!/bin/bash
# 7 Dec: usage submit_sametissue_chain.sh hela|embryo  -> userpipe part A / B (no dedup) -> per-fold same-tissue phase 0 -> single-cell rerun + eval
set -euo pipefail
DS=$1; T=/lustre10/scratch/luyingsu/recipe/revision/server_b/code/tissue
if [[ $DS == hela ]]; then PUB=hela_park2016; N=2; export SPECIES=human ADAPTERS="-a TGGAATTCTCGGGTGCCAAGG" UTRIM=0 CUTMODE=std; SC=gpu_hela_ribomap.sbatch
else PUB=riboite_embryo_xiong2022; N=12; export SPECIES=mouse ADAPTERS="" UTRIM=0 CUTMODE=ribolite; SC=gpu_embryo_riboitp.sbatch; fi
export DEDUP=none
cd $T/../external_ribo
C=$(sbatch --parsable -J $PUB --array=1-$N%6 $T/jobs/sra2fastq.sbatch)  # NCBI SRA -> fastq.gz (+ read-count check)
A=$(sbatch --parsable -J $PUB --array=1-$N%6 --dependency=afterok:$C --export=ALL userpipe_partA.sbatch)
B=$(sbatch --parsable -J $PUB --array=1-$N%6 --dependency=afterok:$A --export=ALL userpipe_partB.sbatch)
cd $T/jobs
# EXTRA_DEP must still be pending/running (Slurm rejects afterok on a purged job)
P=$(sbatch --parsable -J p0_$DS --dependency=afterok:$B${EXTRA_DEP:+:$EXTRA_DEP} --export=ALL,DS=$DS gpu_sametissue_phase0_cv.sbatch)
P0=/lustre10/scratch/luyingsu/recipe/revision/server_b/results/sametissue_phase0/$DS
S=$(sbatch --parsable -J sc_${DS}_p0 --dependency=afterok:$P --export=ALL,OUT_TAG=cv5_sametissue,PHASE0_FMT=$P0/fold{k}/phase0_best.pth,PAUSE_NPY=$P0/pause.npy $SC)
echo "$DS: sra2fastq $C partA $A partB $B phase0 $P sc $S"
