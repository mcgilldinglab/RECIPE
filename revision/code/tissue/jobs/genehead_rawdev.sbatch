#!/bin/bash
#SBATCH --account=def-junding_cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --job-name=genehead_rawdev
#SBATCH --output=/lustre10/scratch/luyingsu/recipe/revision/server_b/logs/genehead_rawdev_%j.out
# 8 Dec: post-hoc gene-level-head variant (code/tissue/genehead_posthoc.py) of the 5 external runs in FigExt_validation_v2, then the unchanged evals
module load StdEnv/2023 python/3.11.5; source /lustre10/scratch/luyingsu/recipe/venv/bin/activate; cd /lustre10/scratch/luyingsu/recipe/revision/server_b
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK; set -x
G=results/genehead_rawdev; export DEV=raw
for r in tissue_ribomap/s0_p42brain tissue_ribomap_hela/cv5_sametissue tissue_riboitp_embryo/cv5_sametissue sperm_wang2020/cv5 hspc_wang2025/cv5; do
  python -u code/tissue/genehead_posthoc.py results/$r $G/$r
done
python -u code/tissue/brain_ribomap_eval.py $G/tissue_ribomap/s0_p42brain
python -u code/tissue/hela_ribomap_eval.py $G/tissue_ribomap_hela/cv5_sametissue
TRUTH=aviner2015 python -u code/tissue/hela_ribomap_eval.py $G/tissue_ribomap_hela/cv5_sametissue
python -u code/tissue/embryo_riboitp_eval.py $G/tissue_riboitp_embryo/cv5_sametissue
TRUTH=zhu2025 python -u code/tissue/embryo_riboitp_eval.py $G/tissue_riboitp_embryo/cv5_sametissue
python -u code/tissue/sperm_eval.py $G/sperm_wang2020/cv5
python -u code/tissue/hspc_eval.py $G/hspc_wang2025/cv5
echo DONE
