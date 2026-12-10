"""8 Dec (user: in our other tissue datasets, which proteome correlates best with the pseudo-bulk?). For each external RECIPE run: pseudo-bulk
of all cells / libraries (sum of counts, log2 CPM) vs the training-label proteome (genes.csv label of fold 0 / the run), Pearson and Spearman
over labelled genes with >= 1 count. Usage: pseudobulk_vs_proteome.py OUT_CSV"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import pearsonr, spearmanr
RS = Path("/lustre10/scratch/luyingsu/recipe/revision/server_b/results")
RUNS = {"Mouse brain RIBOmap (label: Sharma whole brain)": (RS / "tissue_ribomap/s0_p42brain_r4", ""),
        "HeLa RIBOmap (label: same-tissue HeLa proteome)": (RS / "tissue_ribomap_hela/cv5_sametissue_r4", "fold0"),
        "Mouse oocyte/embryo Ribo-ITP (label: Kakihara 2025 pooled)": (RS / "tissue_riboitp_embryo/cv5_sametissue_r4", "fold0"),
        "Mouse spermatogenesis Ribo-seq (label: Li 2022 pooled)": (RS / "sperm_wang2020/cv5_r4", "fold0"),
        "Mouse haematopoietic progenitors 160-cell Ribo-seq (label: Zaro 2020 pooled)": (RS / "hspc_wang2025/cv5_r4", "fold0")}
rows = []
for name, (d, f) in RUNS.items():
    G = pd.read_csv(d / f / "genes.csv") if (d / f / "genes.csv").exists() else pd.read_csv(d / "genes.csv"); raw = np.load(d / "raw_counts.npy")
    if raw.shape[0] != len(G): raw = raw.T
    pb = raw.sum(1).astype(float); lab = G.label.to_numpy(float); m = np.isfinite(lab) & (pb > 0)
    x = np.log2(pb / pb.sum() * 1e6 + 1)
    rows.append({"dataset": name, "n_samples": raw.shape[1], "n_genes": int(m.sum()), "pearson_r": pearsonr(x[m], lab[m])[0], "spearman_rho": spearmanr(x[m], lab[m])[0]})
out = pd.DataFrame(rows); out.to_csv(sys.argv[1], index=False); print(out.round(3).to_string(index=False))
