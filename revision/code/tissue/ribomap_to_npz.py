"""7 Dec: convert the RIBOmap / STARmap raw count CSVs (genes x 119k cells, too wide for a fast pandas read) to sparse npz caches,
one file each: public/tissue_validation/ribomap/{ribomap_raw,ribomap_starmap_raw}.npz with keys data/indices/indptr/shape (CSR,
genes x cells, float32), genes, cells. Line-by-line numpy parsing."""
import gzip
from pathlib import Path
import numpy as np, scipy.sparse as sp
D = Path("/lustre10/scratch/luyingsu/recipe/public/tissue_validation/ribomap")
for src, dst in (("tissue_expression_matrix_raw_ribomap.csv.gz", "ribomap_raw.npz"), ("tissue_expression_matrix_raw.csv.gz", "ribomap_starmap_raw.npz")):
    genes, rows = [], []
    with gzip.open(D / src, "rt") as fh:
        cells = np.array(fh.readline().rstrip("\n").split(",")[1:])
        for line in fh:
            g, rest = line.split(",", 1); genes.append(g)
            rows.append(sp.csr_matrix(np.fromstring(rest, sep=",", dtype=np.float32)))
    M = sp.vstack(rows).tocsr(); assert M.shape == (len(genes), len(cells))
    np.savez_compressed(D / dst, data=M.data, indices=M.indices, indptr=M.indptr, shape=np.array(M.shape), genes=np.array(genes), cells=cells)
    print(src, "->", dst, M.shape, "nnz", M.nnz, flush=True)
