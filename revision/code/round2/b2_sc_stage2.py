"""B-2: port of the Fig. 6 single-cell stage 2 (2504代码整合单细胞模型未知self learning大图mask.ipynb) + stage-1 z generation.

Stage 1 (z): NeuralGraph checkpoint run per cell (x = per-cell normalized expression, pause = the cell's fraction vector,
             11,619-node PPI + self loops) -> z (cells x genes x 32).
Stage 2:     one gene-gene kNN graph per cell (k nearest genes by that cell's expression), GraphSAGE(32->16, mean) + MLP,
             loss = MSE between the per-gene mean prediction over Rich cells and bulk NC3 (log2(x/median_bulk+1)),
             train/test/val genes = notebook split (random_state 42), Adam lr 0.01, <=391 epochs, early stopping on
             test R^2 (patience 50); the exported matrix uses the LAST-epoch weights, as in the notebook.
The loss is vectorised (scatter mean) but mathematically identical to the notebook's per-gene loop.

Modes (argv[1]):
  validate   - z regeneration check + stage 2 with seeds 12/123/8 vs A's predicted_expression_421_11619_250504{,s123,s8}.csv
  seeds      - >=10 seeds, collapse rate, restart-on-collapse, consensus
  knn        - k = 3/5/7/10/15 x seeds
  downsample - per-cell read thinning 100/50/25/10 % x 3 reps (z recomputed from thinned counts)
  ppi        - stage 1 from package Module D phase-1 checkpoints trained with big vs small PPI
"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from scipy.stats import pearsonr
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from torch_geometric.data import Data, Batch
from torch_geometric.nn import SAGEConv
from torch_geometric.utils import add_self_loops, from_scipy_sparse_matrix
import scipy.sparse as sp

sys.path.insert(0, "/scratch/luyingsu/recipe/revision/common")
import recipe_bulk_core as core  # noqa: E402
import os as _os
_orig_set_seed = core.set_seed
def _set_seed_threads(seed):  # keep the notebook seeding, but use all allocated CPU threads (core pins torch to 1 thread)
    _orig_set_seed(seed); torch.set_num_threads(int(_os.environ.get("SLURM_CPUS_PER_TASK", "1")))
core.set_seed = _set_seed_threads

ROOT = Path("/scratch/luyingsu/recipe"); A = ROOT / "from_A_round2/proj"
OUT = ROOT / "revision/server_b/deliverables_round2/tables/b2"; OUT.mkdir(parents=True, exist_ok=True)
MAT = ROOT / "revision/server_b/results/round2_b2"; MAT.mkdir(parents=True, exist_ok=True)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------- data (notebook alignment) ----------------
expn = pd.read_csv(A / "data/sc11619genes422cell_normalized.csv", index_col=0).fillna(0)  # genes x cells; NaN = 0/0 for zero-count genes, filled as in the notebook (cell 19)
raw = pd.read_csv(A / "data/sc11619genes422cell.csv", index_col=0).loc[expn.index, expn.columns].fillna(0)
meta = pd.read_csv(A / "brforepridictmeta_dataall.csv", index_col=0)
meta = meta[~meta.index.duplicated()].loc[expn.columns]
genes = expn.index.str.split(".").str[0]
cds = pd.read_csv(ROOT / "RECIPE/data/pausing/cds_annotations.csv")
cds["tx"] = cds.transcript_id_x.astype(str).str.split(".").str[0]
nc3 = cds.drop_duplicates("tx").set_index("tx").NC3.reindex(genes).fillna(0).to_numpy()
bulk = pd.read_csv(ROOT / "RECIPE/data/bulk/human_reference.csv")
y_all = np.log2(nc3 / np.median(bulk.NC3.values) + 1)
valid = np.where(nc3 != 0)[0]
SPLIT_SEED = int(_os.environ.get("SPLIT_SEED", "42"))  # gene split seed (3 Dec: default 42 = the notebook / unified split)
train_g, temp_g = train_test_split(valid, test_size=0.25, random_state=SPLIT_SEED)
test_g, val_g = train_test_split(temp_g, test_size=0.5, random_state=SPLIT_SEED)
is_rich = (meta.fraction == "Rich").to_numpy()
CELLS, NG = expn.shape[1], expn.shape[0]
print(f"cells {CELLS} genes {NG} train/test/val {len(train_g)}/{len(test_g)}/{len(val_g)} rich {is_rich.sum()}", flush=True)
Y = torch.tensor(y_all, dtype=torch.float32, device=dev)


def knn_batch(expv, z, gidx, k):
    """expv: cells x genes (numpy), z: cells x genes x 32; one kNN graph per cell on the gene subset gidx."""
    gs = []
    for c in range(CELLS):
        v = expv[c, gidx].reshape(-1, 1)
        _, ind = NearestNeighbors(n_neighbors=k + 1).fit(v).kneighbors(v)
        src = np.repeat(np.arange(len(gidx)), k); dst = ind[:, 1:].ravel()
        gs.append(Data(x=torch.tensor(z[c, gidx], dtype=torch.float32), edge_index=torch.tensor(np.vstack([src, dst]), dtype=torch.long),
                       rich=torch.full((len(gidx),), bool(is_rich[c])), gid=torch.tensor(gidx)))
    return Batch.from_data_list(gs).to(dev)


class GraphSAGE(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = SAGEConv(32, 16, aggr="mean")
        self.mlp = nn.Sequential(nn.Linear(16, 16), nn.GELU(), nn.Linear(16, 1))

    def forward(self, x, ei):
        return F.relu(self.mlp(F.relu(self.conv1(x, ei)))).squeeze(-1)


def gene_mean(pred, b):
    m = b.rich; gid = b.gid[m]; p = pred[m]
    s = torch.zeros(NG, device=dev).index_add_(0, gid, p); n = torch.zeros(NG, device=dev).index_add_(0, gid, torch.ones_like(p))
    u = torch.unique(gid); return s[u] / n[u], u


def r2(y, p):
    return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def set_seed(s):
    import random
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def train_stage2(seed, z, expv, k=3, epochs=391, patience=50):
    set_seed(seed)
    btr, bte, bva = (knn_batch(expv, z, g, k) for g in (train_g, test_g, val_g))
    model = GraphSAGE().to(dev); opt = torch.optim.Adam(model.parameters(), lr=0.01)
    best, cnt, hist = -np.inf, 0, []
    for ep in range(1, epochs + 1):
        model.train(); opt.zero_grad()
        mp, u = gene_mean(model(btr.x, btr.edge_index), btr); loss = F.mse_loss(mp, Y[u]); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            tp, tu = gene_mean(model(bte.x, bte.edge_index), bte); te = r2(Y[tu], tp)
            vp, vu = gene_mean(model(bva.x, bva.edge_index), bva); va = r2(Y[vu], vp)
        hist.append((ep, float(loss), te, va))
        if te > best: best, cnt = te, 0
        else:
            cnt += 1
            if cnt >= patience: break
    return model, {"seed": seed, "k": k, "epochs_run": ep, "best_test_r2": best, "last_test_r2": te, "last_val_r2": va}


def predict_all(model, z, expv, k=3):
    b = knn_batch(expv, z, np.arange(NG), k)
    with torch.no_grad():
        p = model(b.x, b.edge_index).view(CELLS, NG).cpu().numpy()
    return p


def pseudobulk_metrics(P):
    """Rich-cell pseudo-bulk vs bulk MS on test genes: NC3 (used for adaptation) and NC1/NC2 (independent replicates)"""
    pb = P[is_rich].mean(0); out = {}
    for rep in ("NC1", "NC2", "NC3"):
        y = cds.drop_duplicates("tx").set_index("tx")[rep].reindex(genes).fillna(0).to_numpy()
        yl = np.log2(y / np.median(bulk[rep].values) + 1)
        out[f"pseudobulk_vs_{rep}_test_r"] = pearsonr(yl[test_g], pb[test_g])[0]
    return out


def collapsed(P):
    return float(np.std(P)) < 1e-6


def agreement(P1, P2):
    """overall r and median per-gene Pearson across cells (cell-to-cell variation only)"""
    a = P1 - P1.mean(0); b = P2 - P2.mean(0)
    den = np.sqrt((a ** 2).sum(0) * (b ** 2).sum(0)); ok = den > 0
    g = (a * b).sum(0)[ok] / den[ok]
    return pearsonr(P1.ravel(), P2.ravel())[0], float(np.median(g))


def save_mat(P, name):
    pd.DataFrame(P, index=expn.columns, columns=expn.index).to_csv(MAT / f"{name}.csv")


# ---------------- stage 1: z from a NeuralGraph checkpoint ----------------
def normalize_like_notebook(counts):
    """scanpy.pp.normalize_total on AnnData(X=genes x cells): each GENE row scaled to the median row total."""
    X = counts.to_numpy(dtype=np.float64); tot = X.sum(1); tgt = np.median(tot[tot > 0])
    with np.errstate(divide="ignore", invalid="ignore"):
        Xn = np.where(tot[:, None] > 0, X / tot[:, None] * tgt, 0.0)
    return pd.DataFrame(Xn, index=counts.index, columns=counts.columns)


PAUSE_MODE = "literal"  # set by validate: "literal" = notebook merge (versioned vs unversioned IDs -> all 0), "corrected" = version-stripped join


def pause_vectors(mode):
    out = {}
    for f in ["Rich", "Leu3h", "Leu6h", "Arg3h", "Arg6h"]:
        p = pd.read_csv(ROOT / f"from_A_round2/pause/pause_scorescdsallscribo293{f}_dedup3sball.csv")
        if mode == "literal":
            v = pd.Series(p.High_Pause_Counts.values, index=p.Gene.astype(str)).reindex(genes)  # Gene = versioned ENST, genes unversioned
        else:
            p["tx"] = p.Gene.astype(str).str.split(".").str[0]
            v = p.groupby("tx").High_Pause_Counts.max().reindex(genes)
        out[f] = torch.tensor(v.fillna(0).to_numpy(), dtype=torch.float32).view(-1, 1)
    return out


def stage1_z(state_dict, expnorm, ppi_path, remap=False, pause_mode=None):
    pause = pause_vectors(pause_mode or PAUSE_MODE)
    if str(ppi_path).endswith(".npz"):
        M = sp.load_npz(ppi_path)
    else:
        M = sp.coo_matrix(pd.read_csv(ppi_path).values.astype("float32"))
    ei, ew = from_scipy_sparse_matrix(M); ei, _ = add_self_loops(ei, ew)
    seq = torch.tensor(np.load(ROOT / "RECIPE/data/bulk/single_cell_transfer_sequence.npy"), dtype=torch.float32)
    if remap:  # package Module D checkpoints use the package RBULK class (same computation, different layer names)
        from recipe.models import RBULK
        m = RBULK(sequence_dim=9216)
    else:
        m = core.NeuralGraph()
    m.load_state_dict(state_dict); m = m.to(dev).eval()
    ei, seq = ei.to(dev), seq.to(dev)
    Z = np.zeros((CELLS, NG, 32), dtype=np.float32)
    for c, cell in enumerate(expnorm.columns):
        d = Data(x=torch.tensor(expnorm[cell].to_numpy(), dtype=torch.float32).view(-1, 1).to(dev), edge_index=ei)
        d.seq = seq; d.pause = pause[meta.fraction.iloc[c]].to(dev)
        with torch.no_grad():
            _, z = m(d)
        Z[c] = z.cpu().numpy()
    return Z


def main(mode):
    expv = expn.T.to_numpy()
    zA = np.load(A / "data/all_z_array_0503test.npy")
    rows = []
    if mode == "validate":
        sd = torch.load(A / "model/250502预测未知scribofinetunings8_0.813.pth", map_location="cpu")
        zc = {"expnorm_vs_A_normalized_r": pearsonr(normalize_like_notebook(raw).to_numpy().ravel(), expn.to_numpy().ravel())[0],
              "pause_nonzero_literal": {f: int((v > 0).sum()) for f, v in pause_vectors("literal").items()},
              "pause_nonzero_corrected": {f: int((v > 0).sum()) for f, v in pause_vectors("corrected").items()}}
        for pm in ("literal", "corrected"):
            for xin in ("normalize_total(raw)",):
                t = time.time()
                Zr = stage1_z(sd, normalize_like_notebook(raw) if xin.startswith("normalize") else expn,
                              ROOT / "RECIPE/data/networks/single_cell_transfer_ppi.csv", pause_mode=pm)
                zc[f"{pm} | {xin}"] = {"z_vs_A_r": pearsonr(Zr.ravel()[::97], zA.ravel()[::97])[0],
                                       "max_abs_diff": float(np.abs(Zr - zA).max()), "seconds": time.time() - t}
                print(pm, xin, zc[f"{pm} | {xin}"], flush=True)
        print(zc, flush=True); json.dump(zc, open(OUT / "validate_stage1_z.json", "w"), indent=1, default=float)
        files = {12: "predicted_expression_421_11619_250504.csv", 123: "predicted_expression_421_11619_250504s123.csv", 8: "predicted_expression_421_11619_250504s8.csv"}
        Aref = {s: pd.read_csv(A / f, index_col=0).loc[expn.columns, expn.index].to_numpy() for s, f in files.items()}
        for s in (12, 123, 8):
            model, info = train_stage2(s, zA, expv); P = predict_all(model, zA, expv); save_mat(P, f"validate_seed{s}")
            for s2, ref in Aref.items():
                r_all, r_gene = agreement(P, ref)
                rows.append({**info, "compare_to": files[s2], "overall_r": r_all, "median_per_gene_r": r_gene,
                             "max_abs_diff": float(np.abs(P - ref).max()), **pseudobulk_metrics(P)})
            print(rows[-3:], flush=True)
        for a, b in [(12, 123), (12, 8), (123, 8)]:
            r_all, r_gene = agreement(Aref[a], Aref[b]); rows.append({"compare_to": f"A files {files[a]} vs {files[b]}", "overall_r": r_all, "median_per_gene_r": r_gene})
        pd.DataFrame(rows).to_csv(OUT / "validate_stage2.csv", index=False)
    elif mode == "seeds":
        seeds = list(range(10)) + [12, 123, 8, 42, 7]
        mats = {}
        for s in seeds:
            model, info = train_stage2(s, zA, expv); P = predict_all(model, zA, expv); info["collapsed"] = collapsed(P); info["restart_seed"] = None
            if info["collapsed"]:  # documented restart-on-collapse: same protocol, seed + 1000
                model, info2 = train_stage2(s + 1000, zA, expv); P = predict_all(model, zA, expv)
                info["restart_seed"] = s + 1000; info["collapsed_after_restart"] = collapsed(P); info["restart_last_test_r2"] = info2["last_test_r2"]
            info.update(pseudobulk_metrics(P)); rows.append(info); mats[s] = P; save_mat(P, f"seed{s}"); print(info, flush=True)
        good = [s for s in seeds if not collapsed(mats[s])]
        cons = np.median(np.stack([mats[s] for s in good]), 0); save_mat(cons, "consensus_median")
        pd.DataFrame(rows).to_csv(OUT / "seeds_stage2.csv", index=False)
        ag = [{"a": a, "b": b, **dict(zip(["overall_r", "median_per_gene_r"], agreement(mats[a], mats[b])))} for i, a in enumerate(good) for b in good[i + 1:]]
        ag += [{"a": s, "b": "consensus", **dict(zip(["overall_r", "median_per_gene_r"], agreement(mats[s], cons)))} for s in good]
        Aref = pd.read_csv(A / "predicted_expression_421_11619_250504s123.csv", index_col=0).loc[expn.columns, expn.index].to_numpy()
        ag.append({"a": "consensus", "b": "A s123 (Fig. 6)", **dict(zip(["overall_r", "median_per_gene_r"], agreement(cons, Aref)))})
        pd.DataFrame(ag).to_csv(OUT / "seeds_agreement.csv", index=False)
    elif mode == "knn":
        for k in (3, 5, 7, 10, 15):
            for s in (12, 123, 8):
                model, info = train_stage2(s, zA, expv, k=k); P = predict_all(model, zA, expv, k=k)
                info["collapsed"] = collapsed(P); info.update(pseudobulk_metrics(P)); rows.append(info); save_mat(P, f"knn{k}_seed{s}")
                print(info, flush=True)
        pd.DataFrame(rows).to_csv(OUT / "knn_stage2.csv", index=False)
    elif mode == "downsample":
        sd = torch.load(A / "model/250502预测未知scribofinetunings8_0.813.pth", map_location="cpu")
        rng = np.random.default_rng(2024)
        for frac in (1.0, 0.5, 0.25, 0.10):
            for rep in range(3 if frac < 1 else 1):
                cnt = raw.to_numpy()
                thin = cnt if frac == 1 else rng.binomial(np.round(cnt).astype(np.int64), frac).astype(float)
                thin = pd.DataFrame(thin, index=raw.index, columns=raw.columns)
                en = normalize_like_notebook(thin)
                Z = stage1_z(sd, en, ROOT / "RECIPE/data/networks/single_cell_transfer_ppi.csv")
                ev = en.T.to_numpy()
                for s in (123, 12, 8):
                    model, info = train_stage2(s, Z, ev); P = predict_all(model, Z, ev)
                    info.update({"read_fraction": frac, "rep": rep, "collapsed": collapsed(P), "median_reads_per_cell": float(np.median(thin.sum(0)))})
                    info.update(pseudobulk_metrics(P)); rows.append(info); save_mat(P, f"down{int(frac*100)}_rep{rep}_seed{s}"); print(info, flush=True)
        pd.DataFrame(rows).to_csv(OUT / "downsample_stage2.csv", index=False)
    elif mode == "seedfix":  # corrected collapse rule (test R2 < 0 or constant output); unique seeds; restart-on-collapse = seed + 1000
        prev = pd.read_csv(OUT / "seeds_stage2.csv").drop_duplicates("seed")
        seeds = sorted(prev.seed.astype(int))
        mats, rows = {}, []
        for _, r in prev.iterrows():
            s = int(r.seed); col = bool(r.last_test_r2 < 0 or r.collapsed)
            info = {"seed": s, "last_test_r2": r.last_test_r2, "collapsed": col, "final_run_seed": s}
            if col:
                model, i2 = train_stage2(s + 1000, zA, expv); P = predict_all(model, zA, expv)
                info.update({"final_run_seed": s + 1000, "restart_last_test_r2": i2["last_test_r2"], "restart_collapsed": bool(i2["last_test_r2"] < 0 or collapsed(P))})
                save_mat(P, f"seed{s}_restart")
            else:
                P = pd.read_csv(MAT / f"seed{s}.csv", index_col=0).to_numpy()
            info.update(pseudobulk_metrics(P)); mats[s] = P; rows.append(info); print(info, flush=True)
        pd.DataFrame(rows).to_csv(OUT / "seeds_stage2_final.csv", index=False)
        good = [s for s in seeds if not next(x for x in rows if x["seed"] == s)["collapsed"]]
        cons = np.median(np.stack([mats[s] for s in good]), 0); save_mat(cons, "consensus_median")
        Aref = pd.read_csv(A / "predicted_expression_421_11619_250504s123.csv", index_col=0).loc[expn.columns, expn.index].to_numpy()
        ag = [{"a": a, "b": b, "set": "non-collapsed seeds", **dict(zip(["overall_r", "median_per_gene_r"], agreement(mats[a], mats[b])))} for i, a in enumerate(good) for b in good[i + 1:]]
        ag += [{"a": s, "b": "consensus", "set": "all final runs", **dict(zip(["overall_r", "median_per_gene_r"], agreement(mats[s], cons)))} for s in seeds]
        ag.append({"a": "consensus (non-collapsed)", "b": "A s123 (Fig. 6)", "set": "", **dict(zip(["overall_r", "median_per_gene_r"], agreement(cons, Aref)))})
        pd.DataFrame(ag).to_csv(OUT / "seeds_agreement_final.csv", index=False)
    elif mode == "pausefix":  # stage 1 with correctly matched per-fraction pausing (version-stripped join), then stage 2
        sd = torch.load(A / "model/250502预测未知scribofinetunings8_0.813.pth", map_location="cpu")
        Z = stage1_z(sd, normalize_like_notebook(raw), ROOT / "RECIPE/data/networks/single_cell_transfer_ppi.csv", pause_mode="corrected")
        Aref = pd.read_csv(A / "predicted_expression_421_11619_250504s123.csv", index_col=0).loc[expn.columns, expn.index].to_numpy()
        for s in (123, 12, 8):
            model, info = train_stage2(s, Z, expv); P = predict_all(model, Z, expv)
            r_all, r_gene = agreement(P, Aref)
            info.update({"stage1_pause": "corrected", "collapsed": collapsed(P), "vs_A_s123_overall_r": r_all, "vs_A_s123_median_per_gene_r": r_gene})
            info.update(pseudobulk_metrics(P)); rows.append(info); save_mat(P, f"pausefix_seed{s}"); print(info, flush=True)
        pd.DataFrame(rows).to_csv(OUT / "pausefix_stage2.csv", index=False)
    elif mode == "ppi":
        RES = ROOT / "revision/server_b/results/sc_small_ppi"
        for tag, d, ppi in (("big", "sc_bigppi", ROOT / "RECIPE/data/networks/single_cell_transfer_ppi.csv"),
                            ("small", "sc_smallppi", RES / "single_cell_transfer_ppi_string12.npz")):
            sd = torch.load(RES / d / "phase1/phase1_pseudobulk_model.pth", map_location="cpu")
            sd = sd.get("state_dict", sd) if isinstance(sd, dict) else sd.state_dict()
            Z = stage1_z(sd, normalize_like_notebook(raw), ppi, remap=True)
            for s in (123, 12, 8, 0, 1):
                model, info = train_stage2(s, Z, expv); P = predict_all(model, Z, expv)
                info.update({"stage1_ppi": tag, "collapsed": collapsed(P)}); info.update(pseudobulk_metrics(P)); rows.append(info)
                save_mat(P, f"ppi_{tag}_seed{s}"); print(info, flush=True)
        pd.DataFrame(rows).to_csv(OUT / "ppi_stage1_stage2.csv", index=False)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "RECIPE/src"))
    main(sys.argv[1])
