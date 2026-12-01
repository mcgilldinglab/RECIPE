# Software environment of the revision analyses

The revision analyses were run on a Linux HPC cluster (StdEnv/2023 software stack; NVIDIA H100 MIG 3g.40gb GPU slices for
training, CPU nodes for figures).

| File | Content |
|---|---|
| `requirements-revision-python311.txt` | `pip freeze` of the Python 3.11.5 virtual environment used for every Python script in `revision/code` |
| `R_versions.txt` | R 4.4.0 and the Bioconductor 3.20 packages used (limma 3.62.2, Seurat, scran, org.Hs.eg.db, GO.db) |
| `R_user_library.txt` | packages installed in the user R library (RRHO 1.46.0) |

Versions tagged `+computecanada` are the cluster's builds of the same upstream release; outside the cluster install the upstream
version without the suffix, for example:

```bash
sed 's/+computecanada//' requirements-revision-python311.txt > requirements-upstream.txt
python3.11 -m venv recipe-revision && source recipe-revision/bin/activate
pip install -r requirements-upstream.txt
```

`torch-geometric` was 2.7.0 for the revision analyses. The package tutorial (`RECIPE/tutorials`) only needs
`RECIPE/requirements.txt`; the versions it was last executed with are in `RECIPE/tutorials/pip_freeze_tutorial.txt`.

R packages:

```r
if (!requireNamespace("BiocManager", quietly = TRUE)) install.packages("BiocManager")
BiocManager::install(version = "3.20")
BiocManager::install(c("limma", "RRHO", "scran", "org.Hs.eg.db", "GO.db"))
install.packages("Seurat")
```
