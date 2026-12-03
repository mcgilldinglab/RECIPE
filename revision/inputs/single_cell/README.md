# Inputs of the revised single-cell analyses (Figure 6, Figure 7e/f, Supplementary Fig. S6)

Files read by `revision/code/round2/` (`b2_sc_stage2.py`, `fig6_redraw.py`, `fig6_predp_scan.py`, `sc_percell_baselines.py`) that are not
part of the `RECIPE/` package data. The scripts read them from the analysis cluster's paths in the right-hand column.

| File here | md5 | Original path (under `/scratch/luyingsu/recipe/`) | Content |
|---|---|---|---|
| `pausing/pause_scorescdsallscribo293{Rich,Leu3h,Leu6h,Arg3h,Arg6h}_dedup3sball.csv` | see below | `from_A_round2/pause/` | ribosome-pausing counts per transcript for each single-cell Ribo-seq fraction (each cell gets the pausing of its fraction); the Rich file is identical to `RECIPE/data/pausing/fraction_rich_pause.csv` |
| `humanensp_enst_uniport.csv` | `949831ab4406d234e81b107a4efbde06` | `from_A_round2/proj/codex/` | ENSP / ENST / UniProt mapping (bulk proteomics table of Figure 6b/c) |
| `ENSP_GENE.csv` | `479426c92e83a68eaa4cc95ad6667cbb` | `from_A_rebuttal_final/my_project/data/` | transcript / gene-symbol mapping (Figure 6b/c proteins) |
| `2506代码整合figure6.ipynb` | `146e77e1c24b5665b3feb9cd5182770c` | `from_A_round2/proj/` | original Figure 6 notebook; cell 5 holds the S / G2M marker lists used for Supplementary Fig. S6a |

Pausing files: Rich `9fde2a8b116445cb2ac2abe1088aab31`, Leu3h `4c408b9d497aeca9190c9701158e120d`, Leu6h
`bddb62ba0fccbc2e230c864556942bb1`, Arg3h `fd35e4cd14ef5df3b1e3aaa54b2cbe0f`, Arg6h `7e9f26c03d1215aeb5e0da1fc430ca42`.

Inputs already in the package (identical files):

| Script path (`from_A_round2/proj/...`) | Package file |
|---|---|
| `data/sc11619genes422cell_normalized.csv` | `RECIPE/data/single_cell/expression_normalized.csv` |
| `data/sc11619genes422cell.csv` | `RECIPE/data/single_cell/expression_raw.csv` |
| `brforepridictmeta_dataall.csv` | `RECIPE/data/single_cell/metadata.csv` |

Not redistributed: bulk proteomics of Rich and amino-acid-deprived HEK293T cells (An et al., Nature 2020, Supplementary Table,
sheet "Fig.4d"; `public/sc_downstream/41586_2020_2446_MOESM9_ESM.xlsx`, md5 `67c43375e68b366500dd33016a999996`). Download it from the
article's supplementary information (doi:10.1038/s41586-020-2446-y):
https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-020-2446-y/MediaObjects/41586_2020_2446_MOESM9_ESM.xlsx

Gene splits: `RECIPE/data/splits/single_cell_split_rs{0,5,12,1105,1,42}.csv`.
