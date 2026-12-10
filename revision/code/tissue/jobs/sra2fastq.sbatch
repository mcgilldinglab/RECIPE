#!/bin/bash
#SBATCH --account=def-junding_cpu
#SBATCH --cpus-per-task=6
#SBATCH --mem=8G
#SBATCH --time=06:00:00
#SBATCH --output=/lustre10/scratch/luyingsu/recipe/revision/server_b/logs/sra2fastq_%x_%A_%a.out
# 7 Dec: public/<ds>/sra/<RUN>.sra (NCBI SRA) -> public/<ds>/raw/<RUN>.fastq.gz, replacing the incomplete ENA download.
# Job name = dataset; array index = line of meta/ena_runs.tsv (1-based after the header, as userpipe_part{A,B}).
# Checks: vdb-validate; read count == ENA read_count (col 8); prints quality-character spread (SRA-lite would give a single constant).
# Runs whose ENA fastq is already complete AND md5-correct are left untouched.
set -euo pipefail
module load StdEnv/2023 gcc/12.3 sra-toolkit/3.0.9
DS=$SLURM_JOB_NAME; P=/lustre10/scratch/luyingsu/recipe/public/$DS
read RUN NREADS MD5 < <(awk -F'\t' -v i=$((SLURM_ARRAY_TASK_ID + 1)) 'NR==i{print $1, $8, $11}' $P/meta/ena_runs.tsv)
FQ=$P/raw/$RUN.fastq.gz; echo "$DS $RUN expected reads $NREADS"
if [[ -f $FQ && $(md5sum < $FQ | cut -d' ' -f1) == $MD5 ]]; then echo "ENA fastq complete, md5 OK -> keep"; exit 0; fi
vdb-validate $P/sra/$RUN.sra
mkdir -p $P/raw; W=$SLURM_TMPDIR/$RUN; mkdir -p $W/tmp   # stream to pigz: an uncompressed 225 M x 150 nt run (~80 GB) would not fit the default local disk
if [[ ${READ1_ONLY:-0} == 1 ]]; then  # paired-end library, keep read 1 only (defline carries the read number)
  DUMP=(fasterq-dump --threads $SLURM_CPUS_PER_TASK --size-check off --split-spot --skip-technical --stdout --seq-defline '@$ac.$si.$ri' --qual-defline '+' -t $W/tmp $P/sra/$RUN.sra)
  FILT=(awk 'NR%4==1{k=($0 ~ /\.1$/)} k')
else
  DUMP=(fasterq-dump --threads $SLURM_CPUS_PER_TASK --size-check off --split-spot --skip-technical --stdout -t $W/tmp $P/sra/$RUN.sra); FILT=(cat)
fi
"${DUMP[@]}" | "${FILT[@]}" | tee >(awk 'END{print NR/4}' > $W/n) | pigz -p $SLURM_CPUS_PER_TASK > $FQ.part
wait $!; sleep 5; n=$(cat $W/n); echo "reads $n"
[[ $n == $NREADS ]] || { echo "READ COUNT MISMATCH $n vs $NREADS"; rm -f -- $FQ.part; exit 1; }
{ zcat $FQ.part | head -400000 | awk 'NR%4==0' | fold -w1 | sort | uniq -c | sort -rn | head -5 | tr '\n' ' '; echo "<- top quality chars"; } || true
mv -f $FQ.part $FQ; ls -l $FQ; echo DONE
