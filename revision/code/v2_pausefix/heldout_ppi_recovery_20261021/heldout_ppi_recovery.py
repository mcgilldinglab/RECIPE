"""R2C9 / R3C7: recovery of WITHHELD known interactions, with the degree shortcut controlled.

For each held-out fraction q and seed:
  1. remove q% of the undirected edges of the Module C training graph (human 9606ppi_matrix.csv, mouse msppi_matrixppiebilr2.csv)
     from EVERY input;
  2. retrain Module B on the reduced graph as in the notebooks (all proteins, NC, + self loops, lr 7e-2, early stopping on
     train R^2 with patience 500) and take node embeddings;
  3. train the edge classifier MLP(cat(h_i, h_j)) on the remaining edges with two negative-sampling schemes:
       uniform  - as in the paper (PyG negative_sampling = uniform non-edges)
       degree   - negatives drawn with endpoints proportional to node degree (removes the 'hub' shortcut);
  4. score with the order-invariant s(i,j) = [C(h_i,h_j) + C(h_j,h_i)] / 2 and evaluate the withheld edges (and, for human,
     BioPlex / HuRI pairs absent from all sources) against pair-level degree-matched negatives and uniform negatives.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score
from torch_geometric.utils import add_self_loops

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0]))
sys.path.insert(0, str(HERE.parents[0] / "independent_ppi_validation_20261021"))
from common.recipe_bulk_core import DATA_DIR, NeuralGraph, load_edge_index, load_species, set_seed  # noqa: E402

OUT = Path("/scratch/luyingsu/recipe/revision/server_b/results/v2_reruns/pausefix/heldout_ppi_recovery_20261021")
CFG = {"human": {"seq": "all_sequence_outputsnew7132.npy", "ppi": "9606ppi_matrix.csv"},
       "mouse": {"seq": "all_sequence_outputsnewms7594.npy", "ppi": "msppi_matrixppiebilr2.csv"}}


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1), nn.Sigmoid())

    def forward(self, x1, x2):
        return self.mlp(torch.cat((x1, x2), dim=-1)).squeeze(-1)


def undirected(ei):
    e = ei.numpy()
    e = e[:, e[0] != e[1]]
    return np.unique(np.sort(e, axis=0), axis=1).T


def both(pairs):
    return torch.as_tensor(np.ascontiguousarray(np.concatenate([pairs, pairs[:, ::-1]], 0).T), dtype=torch.long)


def train_module_b(sd, species, edge_index, seed, device, max_epochs=20000, patience=500):
    """Notebook Module B: all proteins in NC, early stopping on TRAIN R^2."""
    set_seed(seed)
    g = sd.nc.clone()
    g.seq = torch.tensor(np.load(DATA_DIR / CFG[species]["seq"]), dtype=torch.float32)
    g.edge_index, _ = add_self_loops(edge_index)
    g = g.to(device)
    model = NeuralGraph().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=7e-2)
    crit = nn.MSELoss()
    yv = g.y.view(-1)
    best, best_state, wait = -np.inf, None, 0
    for epoch in range(max_epochs):
        model.train()
        opt.zero_grad()
        out, _ = model(g)
        loss = crit(out.view(-1), yv)
        loss.backward()
        opt.step()
        r2 = 1 - ((out.view(-1) - yv) ** 2).sum().item() / ((yv - yv.mean()) ** 2).sum().item()
        if r2 > best:
            best, best_state, wait = r2, {k: v.detach().clone() for k, v in model.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        _, z = model(g)
    return z, {"module_b_train_r2": best, "module_b_epochs": epoch + 1}


def train_classifier(z, pos_pairs, n, scheme, seed, device, epochs=30, batch=8192):
    set_seed(seed)
    rng = np.random.default_rng(seed)
    pos = both(pos_pairs).t().to(device)
    pos = torch.cat([pos, torch.arange(n, device=device).repeat(2, 1).t()], 0)  # self loops were positives in the notebook
    deg = np.bincount(pos_pairs.ravel(), minlength=n).astype(float) + 1.0
    prob = deg / deg.sum()
    mlp = MLP().to(device)
    opt = torch.optim.Adam(mlp.parameters(), lr=1e-3)
    bce = nn.BCELoss()
    for _ in range(epochs):
        perm = torch.randperm(len(pos), device=device)
        for k in range(0, len(pos), batch):
            p = pos[perm[k:k + batch]]
            m = len(p)
            if scheme == "uniform":
                neg = torch.as_tensor(rng.integers(0, n, (m, 2)), device=device)
            else:
                neg = torch.as_tensor(np.stack([rng.choice(n, m, p=prob), rng.choice(n, m, p=prob)], 1), device=device)
            x1 = torch.cat([z[p[:, 0]], z[neg[:, 0]]])
            x2 = torch.cat([z[p[:, 1]], z[neg[:, 1]]])
            y = torch.cat([torch.ones(m, device=device), torch.zeros(m, device=device)])
            opt.zero_grad()
            loss = bce(mlp(x1, x2), y)
            loss.backward()
            opt.step()
    return mlp.eval()


def sym_score(mlp, z, pairs, device):
    p = torch.as_tensor(np.asarray(pairs), device=device)
    with torch.no_grad():
        return (0.5 * (mlp(z[p[:, 0]], z[p[:, 1]]) + mlp(z[p[:, 1]], z[p[:, 0]]))).cpu().numpy()


def matched_negatives(pos, deg_train, known, n, k_per, rng):
    nz = deg_train[deg_train > 0]
    edges_q = np.unique(np.quantile(nz, np.linspace(0, 1, 11)))
    dbin = np.where(deg_train == 0, 0, 1 + np.searchsorted(edges_q[1:-1], deg_train, side="right"))
    by = {b: np.flatnonzero(dbin == b) for b in np.unique(dbin)}
    out, target = set(), k_per * len(pos)
    while len(out) < target:
        for i, j in pos[rng.integers(0, len(pos), target)]:
            a, b = int(rng.choice(by[dbin[i]])), int(rng.choice(by[dbin[j]]))
            a, b = min(a, b), max(a, b)
            if a != b and (a, b) not in known:
                out.add((a, b))
                if len(out) == target:
                    break
    return np.array(sorted(out))


def uniform_negatives(k, known, n, rng):
    out = set()
    while len(out) < k:
        a, b = rng.integers(0, n, 2 * k), rng.integers(0, n, 2 * k)
        for i, j in zip(np.minimum(a, b), np.maximum(a, b)):
            if i != j and (i, j) not in known:
                out.add((int(i), int(j)))
                if len(out) == k:
                    break
    return np.array(sorted(out))


def evaluate(mlp, z, pos, deg_train, known, n, device, rng):
    sp = sym_score(mlp, z, pos, device)
    res = {}
    for kind in ("degree_matched", "uniform"):
        neg = matched_negatives(pos, deg_train, known, n, 10, rng) if kind == "degree_matched" else uniform_negatives(10 * len(pos), known, n, rng)
        sn = sym_score(mlp, z, neg, device)
        y, s = np.r_[np.ones(len(sp)), np.zeros(len(sn))], np.r_[sp, sn]
        res[kind] = {"n_pos": int(len(sp)), "auroc": float(roc_auc_score(y, s)), "auprc": float(average_precision_score(y, s)),
                     "auprc_baseline": len(sp) / len(s)}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--species", default="human")
    ap.add_argument("--fractions", nargs="+", type=float, default=[0.05, 0.10, 0.25])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 8])
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    device = torch.device(a.device)
    OUT.mkdir(parents=True, exist_ok=True)
    sd = load_species(a.species)
    n = len(sd.df)
    full = undirected(load_edge_index(DATA_DIR / CFG[a.species]["ppi"]))
    known_all = set(map(tuple, full))
    indep = {}
    if a.species == "human":
        import independent_ppi_validation as ipv  # BioPlex / HuRI pairs absent from every source
        merged = sd.df
        ensp = merged["protein_x"].astype(str).str.split(".").str[0]
        eg = pd.read_csv(DATA_DIR / "ENSP_GENE.csv").drop_duplicates("protein_id").set_index("protein_id")["gene_name"]
        g2n = {}
        for i, g in enumerate(ensp.map(eg)):
            if isinstance(g, str):
                g2n.setdefault(g, []).append(i)
        union = ipv.pairs_from_matrix(DATA_DIR / "ppi_ebi_string_ppi3ensp_lr_IntAct_corummatrix4p_p.csv")
        bp = pd.read_csv(ipv.PUB / "BioPlex/BioPlex_293T_Network_10K_Dec_2019.tsv", sep="\t")
        hpa = pd.read_csv(ipv.PUB / "HPA/hpa_ccd_all_genes.tsv", sep="\t").drop_duplicates("Ensembl").set_index("Ensembl")["Gene"]
        hu = pd.read_csv(ipv.PUB / "HuRI/HuRI.tsv", sep="\t", header=None, names=["a", "b"])
        bio, hur = ipv.map_pairs(bp["SymbolA"], bp["SymbolB"], g2n), ipv.map_pairs(hu["a"].map(hpa), hu["b"].map(hpa), g2n)
        indep = {"BioPlex_not_in_any_source": np.array(sorted(bio - union - known_all)), "HuRI_not_in_any_source": np.array(sorted(hur - union - known_all))}
        known_all |= union | bio | hur
    for q in a.fractions:
        for seed in a.seeds:
            path = OUT / a.species / f"heldout_{int(round(q * 100)):02d}" / f"seed{seed}.json"
            if path.exists():
                print("skip", path, flush=True)
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            t0 = time.time()
            rng = np.random.default_rng(20_000 + seed)
            perm = rng.permutation(len(full))
            n_out = int(round(q * len(full)))
            held, kept = full[np.sort(perm[:n_out])], full[np.sort(perm[n_out:])]
            z, binfo = train_module_b(sd, a.species, both(kept), seed, device)
            deg_kept = np.bincount(kept.ravel(), minlength=n).astype(float)
            rec = {"species": a.species, "q": q, "seed": seed, "n_heldout": int(len(held)), "n_kept": int(len(kept)), **binfo, "eval": {}}
            for scheme in ("uniform", "degree"):
                mlp = train_classifier(z, kept, n, scheme, seed, device)
                rec["eval"][scheme] = {"heldout_known_edges": evaluate(mlp, z, held, deg_kept, known_all, n, device, rng)}
                for name, pos in indep.items():
                    rec["eval"][scheme][name] = evaluate(mlp, z, pos, deg_kept, known_all, n, device, rng)
            rec["runtime_s"] = round(time.time() - t0, 1)
            path.write_text(json.dumps(rec, indent=2))
            print(json.dumps({k: rec[k] for k in ("species", "q", "seed", "runtime_s")}),
                  {s: {k: round(v["degree_matched"]["auroc"], 3) for k, v in e.items()} for s, e in rec["eval"].items()}, flush=True)


if __name__ == "__main__":
    main()
