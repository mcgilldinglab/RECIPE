#!/bin/bash
# 7 Dec: ENA (ftp.sra.ebi.ac.uk) kept refusing / dropping connections -> fetch the same runs from NCBI SRA (AWS open-data mirror,
# https://sra-pub-run-odp.s3.amazonaws.com/sra/<RUN>/<RUN>) into public/<ds>/sra/<RUN>.sra (resumable, size-checked against the
# server's Content-Length). Conversion + read-count check vs ENA read_count: code/tissue/jobs/sra2fastq.sbatch (SLURM).
# Skips runs whose ENA fastq in public/<ds>/raw is already complete (size == ENA fastq_bytes). Usage: download_sra_runs.sh ds [ds ...]
P=/lustre10/scratch/luyingsu/recipe/public
get() { d=$1; r=$2; b=$3; f=$P/$d/sra/$r.sra; u=https://sra-pub-run-odp.s3.amazonaws.com/sra/$r/$r
  [[ $(stat -c %s $P/$d/raw/$r.fastq.gz 2>/dev/null) == $b ]] && { echo "SKIP $d $r (ENA fastq complete)"; return; }
  for t in $(seq 1 30); do
    n=$(curl -sI --max-time 30 $u | awk 'tolower($1)=="content-length:"{print $2+0}')
    [[ -n $n && $n -gt 0 && $(stat -c %s $f 2>/dev/null) == $n ]] && { echo "OK $d $r $n"; return; }
    h=$(stat -c %s $f 2>/dev/null || echo 0); [[ -n $n && $h -gt $n ]] && { echo "OVERSHOOT $r $h > $n: restart"; rm -f -- "$f"; }
    # no curl --retry: with -C - a retried transfer re-appends from the old offset (files grew past Content-Length); each loop pass re-resumes
    curl -sS -C - -o $f $u || { echo "retry $t $r at $(stat -c %s $f 2>/dev/null)"; sleep 30; }
  done; echo "FAILED $d $r"; }
export -f get; export P
for d in "$@"; do mkdir -p $P/$d/sra; awk -F'\t' -v d=$d 'NR>1{print d, $1, $10}' $P/$d/meta/ena_runs.tsv; done | awk -v o="$ONLY" 'o=="" || index(" "o" ", " "$2" ")' | xargs -P ${NPAR:-3} -n 3 bash -c 'get "$@"' _
echo "ALL DONE"
