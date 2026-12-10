# shared settings for the scRNA-seq shared-split runs (4 Dec 2026)
SPLITS=(0 5 12 1105 1 8 24 42 2 7 9 11 16 15)   # same split seeds as the scRibo-seq runs
TSEEDS=(0 8 12 24 48)                            # phase 1/2/3 training seeds per split
R=/scratch/luyingsu/recipe; P=$R/from_A_scRNA_knn_20261030; E=$P/_external_mnt_md0_luying
B=$P/data/ms_scbulk_bundle_8353_phase123_20260331/ENSMUSP; B0=$P/data/ms_scbulk_bundle_8353_phase0
PPI=$R/revision/server_b/results/ppi_small/scrnaseq_ppi_string12_v2_dense.csv
TRUTH=$E/nanospins_protein_input_impute_to_ENSMUSP_20260329/sorted_by_training_bundle_order/protein_input_impute_by_ENSMUSP_full_order_with_NA.csv
MAP=$P/scproteomics/nanospins/d5lc01008j2.xlsx
C=$R/revision/server_b/code/scrna_split; O=$R/revision/server_b/results/scrna_split; DEV=cuda:0
