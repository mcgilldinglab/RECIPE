# T18 copy (30 Nov, user: letter figures on the original network): output tables/b3_oldppi_letterv9 (run with PPI_SET=big = original networks). Otherwise identical to b3_scalability.py.
"""B-3 (R1C3): wall time and peak GPU memory.
Bulk Module A (NeuralGraph, full-graph Adam): vs #nodes (random node subsets of the 11,619-node single-cell graph, with the
induced PPI) and vs #edges (random edge subsets at 11,619 nodes). Time per epoch = mean of 100 timed epochs after 10 warm-up
epochs (forward + backward + eval forward, as in the notebook loop); extrapolated to 3,000 epochs (upper bound; early
stopping usually ends earlier).
Single-cell: stage 1 = per-cell NeuralGraph inference (11,619 nodes); stage 2 = per-cell gene kNN graphs (CPU) + GraphSAGE
training on a batch of all cells (time per epoch x 391). Cells resampled with replacement from the 421 HEK293T cells.
"""
import os, sys, time, json
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn.functional as F, scipy.sparse as sp
from torch_geometric.data import Data
from torch_geometric.utils import from_scipy_sparse_matrix, subgraph

sys.path.insert(0, "/scratch/luyingsu/recipe/revision/common"); sys.path.insert(0, "/scratch/luyingsu/recipe/revision/server_b/code/round2")
import recipe_bulk_core as core  # noqa: E402
ROOT = Path("/scratch/luyingsu/recipe"); OUT = ROOT / "revision/server_b/deliverables_round2/tables/b3_oldppi_letterv9"; OUT.mkdir(parents=True, exist_ok=True)
dev = torch.device("cuda")
gpu = torch.cuda.get_device_name(0); print(gpu, flush=True)
rng = np.random.default_rng(0)

# PPI_SET = v2 (default; user 2026-10-23: STRING v12 9606 incl. archived IDs) | strict (current-ENSP match only) | big (package, round 2).
# Single-cell graph (11,619 nodes) for all benchmarks + one row for the human bulk graph (7,132 nodes). Timing/memory do not depend on the
# weights, so the stage-1 checkpoint is the same for all graphs.
PPI_SET = os.environ.get("PPI_SET", "v2")
_R = ROOT / "revision/server_b/results"
SC_PPI = {"big": ROOT / "RECIPE/data/networks/single_cell_transfer_ppi.csv", "strict": _R / "sc_small_ppi/single_cell_transfer_ppi_string12.npz",
          "v2": _R / "ppi_small/single_cell_transfer_ppi_string12_v2.npz"}[PPI_SET]
HUMAN_PPI = {"big": ROOT / "RECIPE/data/networks/human_ppi_unknown.csv", "strict": ROOT / "revision/from_a/9606ppi_matrix.csv",
             "v2": _R / "ppi_small/human_ppi_string12_v2.csv"}[PPI_SET]
M = (sp.load_npz(SC_PPI).tocoo() if SC_PPI.suffix == ".npz" else sp.coo_matrix(pd.read_csv(SC_PPI).values)).astype("float32")
EI, _ = from_scipy_sparse_matrix(M); NALL = M.shape[0]
SEQ = torch.tensor(np.load(ROOT / "RECIPE/data/bulk/single_cell_transfer_sequence.npy"), dtype=torch.float32)


def sync(): torch.cuda.synchronize()


def bulk_run(nodes, ei):
    n = len(nodes)
    d = Data(x=torch.rand(n, 1), edge_index=ei, y=torch.rand(n, 1)); d.pause = torch.rand(n, 1); d.seq = SEQ[nodes]
    d = d.to(dev); torch.cuda.reset_peak_memory_stats(); core.set_seed(0)
    m = core.NeuralGraph().to(dev); opt = torch.optim.Adam(m.parameters(), lr=7e-2); tr = torch.arange(int(0.75 * n), device=dev)
    def ep():
        m.train(); opt.zero_grad(); o, _ = m(d); F.mse_loss(o[tr], d.y[tr]).backward(); opt.step()
        m.eval()
        with torch.no_grad(): m(d)
    for _ in range(10): ep()
    sync(); t = time.perf_counter()
    for _ in range(100): ep()
    sync(); per = (time.perf_counter() - t) / 100
    return {"nodes": n, "edges": int(ei.shape[1]), "sec_per_epoch": per, "sec_3000_epochs": per * 3000,
            "peak_gpu_mem_GB": torch.cuda.max_memory_allocated() / 1e9}


rows = []
import os
SC_ONLY = os.environ.get("SC_ONLY") == "1"
for n in (() if SC_ONLY else (2000, 4000, 6000, 8000, 10000, NALL)):
    nodes = np.sort(rng.choice(NALL, n, replace=False)) if n < NALL else np.arange(NALL)
    ei, _ = subgraph(torch.tensor(nodes), EI, relabel_nodes=True, num_nodes=NALL)
    rows.append({"experiment": "bulk_vs_nodes", **bulk_run(torch.tensor(nodes), ei)}); print(rows[-1], flush=True)
if not SC_ONLY:  # the human bulk graph actually used for Fig. 3 (7,132 nodes)
    _eh = core.load_edge_index(HUMAN_PPI)
    rows.append({"experiment": "bulk_human_graph", **bulk_run(torch.arange(7132), _eh)}); print(rows[-1], flush=True)
for frac in (() if SC_ONLY else (0.1, 0.25, 0.5, 0.75, 1.0)):
    keep = torch.tensor(rng.random(EI.shape[1]) < frac)
    rows.append({"experiment": "bulk_vs_edges", "edge_fraction": frac, **bulk_run(torch.arange(NALL), EI[:, keep])}); print(rows[-1], flush=True)

# ---------------- single-cell stage 1 + 2 vs #cells ----------------
import b2_sc_stage2 as b2  # noqa: E402  (loads data, defines stage functions)
sd = torch.load(ROOT / "from_A_round2/proj/model/250502预测未知scribofinetunings8_0.813.pth", map_location="cpu")
m1 = core.NeuralGraph(); m1.load_state_dict(sd); m1 = m1.to(dev).eval()
from torch_geometric.utils import add_self_loops
ei1, _ = add_self_loops(EI); ei1 = ei1.to(dev); seq = SEQ.to(dev)
NCELL0 = b2.CELLS; RICH0 = b2.is_rich.copy()
expv = b2.expn.T.to_numpy(); zA = np.load(ROOT / "from_A_round2/proj/data/all_z_array_0503test.npy")
for nc in (100, 421, 1000, 2000, 5000):
    idx = rng.choice(NCELL0, nc, replace=nc > NCELL0)
    d0 = Data(x=torch.tensor(expv[0], dtype=torch.float32).view(-1, 1).to(dev), edge_index=ei1); d0.seq = seq; d0.pause = torch.zeros(NALL, 1, device=dev)
    with torch.no_grad():
        m1(d0)  # warm-up
    torch.cuda.reset_peak_memory_stats(); sync(); t = time.perf_counter()
    for c in idx[: min(nc, 200)]:  # stage 1 timed on <=200 cells, scaled linearly (independent per-cell passes)
        d = Data(x=torch.tensor(expv[c], dtype=torch.float32).view(-1, 1).to(dev), edge_index=ei1); d.seq = seq; d.pause = torch.zeros(NALL, 1, device=dev)
        with torch.no_grad(): m1(d)
    sync(); s1 = (time.perf_counter() - t) / min(nc, 200) * nc; mem1 = torch.cuda.max_memory_allocated() / 1e9
    # stage 2: kNN graphs (CPU) + training epochs on the resampled cell set
    b2.CELLS = nc; b2.is_rich = RICH0[idx]
    t = time.perf_counter(); btr = b2.knn_batch(expv[idx], zA[idx], b2.train_g, 3); knn_t = (time.perf_counter() - t) * (b2.NG / len(b2.train_g))
    torch.cuda.reset_peak_memory_stats(); model = b2.GraphSAGE().to(dev); opt = torch.optim.Adam(model.parameters(), lr=0.01)
    for _ in range(3):  # warm-up epochs (CUDA kernel initialisation), not timed
        opt.zero_grad(); mp, u = b2.gene_mean(model(btr.x, btr.edge_index), btr); F.mse_loss(mp, b2.Y[u]).backward(); opt.step()
    sync(); t = time.perf_counter()
    for _ in range(20):
        opt.zero_grad(); mp, u = b2.gene_mean(model(btr.x, btr.edge_index), btr); F.mse_loss(mp, b2.Y[u]).backward(); opt.step()
    sync(); per = (time.perf_counter() - t) / 20
    rows.append({"experiment": "singlecell_vs_cells", "cells": nc, "stage1_sec": s1, "stage1_peak_gpu_mem_GB": mem1,
                 "stage2_knn_build_sec_all_genes": knn_t, "stage2_sec_per_epoch": per, "stage2_sec_391_epochs": per * 391,
                 "stage2_peak_gpu_mem_GB": torch.cuda.max_memory_allocated() / 1e9, "stage2_train_nodes": int(btr.num_nodes)})
    print(rows[-1], flush=True); del btr
df = pd.DataFrame(rows); df["gpu"] = gpu; df["ppi"] = PPI_SET
df.to_csv(OUT / (("scalability_singlecell_warm" if SC_ONLY else "scalability") + ("" if PPI_SET == "big" else f"_ppi{PPI_SET}") + ".csv"), index=False)
