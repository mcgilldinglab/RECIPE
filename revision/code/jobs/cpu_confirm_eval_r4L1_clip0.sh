# 9 Dec (user: protein cannot be negative): r4L1 evaluation on predictions truncated at 0 (label scale), as the package now outputs
# (Phase2Model nonnegative=True). Truncated copies in $SLURM_TMPDIR only; outputs results/confirm_new_splits_r4L1_clip0/eval/s<S>.
set -euo pipefail; SL=(3 4 6 10 13 14 17 18 19 20); S=${SL[$SLURM_ARRAY_TASK_ID]}; export SPLIT_SEED=$S
R=/scratch/luyingsu/recipe; SB=$R/revision/server_b; M0=$SB/results/confirm_new_splits_r4L1/s$S/single_cell_v2; E=$SB/results/confirm_new_splits_r4L1_clip0/eval/s$S
M=$SLURM_TMPDIR/s$S; mkdir -p $M; cd $SB
python - "$M0" "$M" <<'PY'
import sys, glob, os, pandas as pd, numpy as np
src, dst = sys.argv[1:3]; n = 0
for f in sorted(glob.glob(f"{src}/prediction_condition_seed*.csv")):
    d = pd.read_csv(f, index_col=0); n += int((d.values < 0).sum()); d.clip(lower=0).to_csv(f"{dst}/{os.path.basename(f)}", float_format="%.6g")
print("negative values truncated:", n, flush=True)
PY
python -u code/round2/fig6_redraw.py $E/fig6_stats conf_r4L1c0_s$S $(ls $M/prediction_condition_seed*.csv | sort -V)
for f in $(ls $M/prediction_condition_seed*.csv | sort -V); do sd=$(basename $f .csv | sed 's/prediction_condition_seed//')
  python -u code/rebuttal/fig6_fc_panels.py $E/fc_seed$sd $f; python -u code/rebuttal/fig6_top_panels.py $E/top_seed$sd $f; done
