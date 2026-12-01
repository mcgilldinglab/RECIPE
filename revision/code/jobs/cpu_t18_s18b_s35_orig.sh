# T18 (30 Nov, v2): S18b on the original network (human: external pairs rebuilt relative to the original network, independent databases BioGRID/HuRI,
# HuRI Y2H, BioPlex; mouse: Skinnider CF-MS atlas via r2c9_mouse_newdb_orig.py) and S35 partner abundance. CPU.
set -euo pipefail; B=/scratch/luyingsu/recipe/revision/server_b; export RECIPE_PPI=published RECIPE_PAUSE=original_mousekd
test -d $B/results/v2_reruns/base/external_ppi_sets_20261023 || (cd $B/code/v2_reruns/external_ppi_sets_20261023 && python -u external_ppi_sets_orig.py)
SRC=$B/results/ppi_pair_encoding_oldppi_orig_refined_t0.97_d0.2/add python -u $B/code/rebuttal/r11_refined_db_support_orig.py
python -u $B/code/rebuttal/r2c9_mouse_newdb_orig.py $B/results/ppi_pair_encoding_oldppi_orig_refined_t0.97_d0.2/add
cd $B/code/v2_reruns; python -u partner_abundance_orig.py
