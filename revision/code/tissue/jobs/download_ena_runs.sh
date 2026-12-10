#!/bin/bash
# download public/<ds>/meta/ena_runs.tsv runs (col 12 = fastq_ftp, col 11 = md5, col 10 = bytes) into public/<ds>/raw, md5-verified,
# 3 in parallel (login = DTN). Resumes partial files (curl -C -); alternates https / ftp (ENA port 443 refuses connections intermittently).
P=/lustre10/scratch/luyingsu/recipe/public
get() { d=$1; r=$2; u=$3; m=$4; b=$5; f=$P/$d/raw/$r.fastq.gz
  for t in $(seq 1 200); do
    if [[ $(stat -c %s $f 2>/dev/null) == $b ]]; then
      [[ $(md5sum < $f | cut -d' ' -f1) == $m ]] && { echo "OK $d $r"; return; }
      echo "md5 mismatch $r, restarting"; rm -f -- "$f"
    fi
    proto=$([[ $((t % 2)) == 1 ]] && echo https || echo ftp)
    curl -sS --retry 3 --retry-delay 20 -C - -o $f "$proto://$u" || { echo "retry $t $r ($proto) at $(stat -c %s $f 2>/dev/null)"; sleep 30; }
  done; echo "FAILED $d $r"; }
export -f get; export P
for d in "$@"; do awk -F'\t' -v d=$d 'NR>1{print d, $1, $12, $11, $10}' $P/$d/meta/ena_runs.tsv; done | awk -v o="$ONLY" 'o=="" || index(" "o" ", " "$2" ")' | xargs -P ${NPAR:-3} -n 5 bash -c 'get "$@"' _
echo "ALL DONE"
