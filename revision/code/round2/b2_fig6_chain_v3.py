"""Fig. 6 single-cell Ribo-seq chain, revision version (30 Oct): copy of b2_fig6_chain.py (unchanged) with
  - corrected pausing (env PAUSE=corrected, default): the fine-tuning input uses the Rich-fraction pausing and the per-cell stage 1 uses the
    pausing of each cell's fraction, joined on version-stripped transcript IDs (PAUSE=literal reproduces the notebook join, i.e. all 0);
  - the notebook's single-cell graph (b2_sc_stage2: per-cell gene-gene kNN, k = 3) and gene split, unchanged;
  - stage 2 for the seeds in env SEEDS (default 10 seeds), each matrix saved, median consensus saved;
  - optional read thinning (env DOWNSAMPLE=1): per-cell binomial thinning of the reads to 50 / 25 / 10 % (3 replicates each), z recomputed
    from the thinned counts with the fine-tuned checkpoint of this run, stage 2 with seeds 123 / 12 / 8, every matrix saved (R3C8: cell-level
    stability of predicted abundance, within-cell protein ranking and between-cell differences).
Validations against the author's checkpoint / matrices are skipped when those files are absent.
Usage: b2_fig6_chain_v3.py TAG SELF_LEARNING_CKPT PPI_PATH [legacy|rbulk]
"""
import sys, json, os
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, scipy.sparse as sp
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from torch_geometric.data import Data
from torch_geometric.utils import from_scipy_sparse_matrix

sys.path.insert(0, "/scratch/luyingsu/recipe/revision/server_b/code/round2")
sys.path.insert(0, "/scratch/luyingsu/recipe/RECIPE/src")
import b2_sc_stage2 as b2  # noqa: E402  (data, stage 1 z, stage 2)
from recipe.models import RBULK  # noqa: E402
from recipe.utils import remap_legacy_rbulk_state_dict  # noqa: E402

tag, sl_ckpt, ppi_path = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]); kind = sys.argv[4] if len(sys.argv) > 4 else "legacy"
PAUSE = os.environ.get("PAUSE", "corrected"); assert PAUSE in ("corrected", "literal")
SEEDS = [int(s) for s in os.environ.get("SEEDS", "123 12 8 0 1 42 7 3 5 9").split()]
OUT = b2.ROOT / "revision/server_b/deliverables_round2/tables/b2/fig6_chain_v3"; OUT.mkdir(parents=True, exist_ok=True)
MAT = b2.MAT / "fig6_chain_v3" / tag; MAT.mkdir(parents=True, exist_ok=True)
dev = b2.dev
PV = b2.pause_vectors(PAUSE)

# ---------- fine-tuning data (2503 notebook) ----------
rich_cells = b2.meta.index[b2.meta.fraction == "Rich"]
scribo = b2.raw[rich_cells].mean(1).to_numpy()
x = np.log2(scribo / np.median(scribo) + 1)
y = b2.y_all.copy()
valid = np.where(b2.nc3 != 0)[0]
trval, te = train_test_split(valid, test_size=0.2, random_state=42)
tr, va = train_test_split(trval, test_size=0.25, random_state=42)
M = sp.load_npz(ppi_path) if str(ppi_path).endswith(".npz") else sp.coo_matrix(pd.read_csv(ppi_path).values.astype("float32"))
ei, _ = from_scipy_sparse_matrix(M)
seq = torch.tensor(np.load(b2.ROOT / "RECIPE/data/bulk/single_cell_transfer_sequence.npy"), dtype=torch.float32)
data = Data(x=torch.tensor(x, dtype=torch.float32).view(-1, 1), edge_index=ei, y=torch.tensor(y, dtype=torch.float32).view(-1, 1))
data.pause = PV["Rich"].clone() if PAUSE == "corrected" else torch.zeros(len(x), 1); data.seq = seq
data = data.to(dev)

sd = torch.load(sl_ckpt, map_location="cpu")
if not isinstance(sd, dict):
    sd = sd.state_dict()
model = RBULK(sequence_dim=9216).to(dev)
try:
    model.load_state_dict(sd)
except RuntimeError:  # notebook (legacy) layer names -> package RBULK names
    sd, _ = remap_legacy_rbulk_state_dict(sd); model.load_state_dict(sd)
b2.set_seed(8)  # 2503 notebook: SEED = 8 before fine-tuning
opt = torch.optim.Adam(model.parameters(), lr=1e-3); crit = nn.MSELoss()
best, cnt, best_state, hist = -np.inf, 0, None, []
for ep in range(1, 1001):
    model.train(); opt.zero_grad(); out, _ = model(data); loss = crit(out[tr], data.y[tr]); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        o, _ = model(data)
    vr2 = r2_score(data.y[va].cpu().numpy(), o[va].cpu().numpy()); tr2 = r2_score(data.y[te].cpu().numpy(), o[te].cpu().numpy())
    hist.append((ep, float(loss), vr2, tr2))
    if vr2 > best:
        best, cnt, best_state, best_test = vr2, 0, {k: v.detach().clone() for k, v in model.state_dict().items()}, tr2
    else:
        cnt += 1
        if cnt >= 100: break
model.load_state_dict(best_state); torch.save(best_state, MAT / f"{tag}_finetuned.pth")
ft = {"tag": tag, "pause": PAUSE, "seeds": SEEDS, "self_learning_ckpt": str(sl_ckpt), "ppi": str(ppi_path), "finetune_epochs": ep,
      "finetune_best_val_r2": best, "finetune_test_r2": best_test, "graph": "per-cell gene-gene kNN, k = 3 (2504 notebook)"}
print(ft, flush=True)

# ---------- z and stage 2 ----------
sd_ft = {k: v.cpu() for k, v in best_state.items()}
Z = b2.stage1_z(sd_ft, b2.normalize_like_notebook(b2.raw), ppi_path, remap=True, pause_mode=PAUSE)
expv = b2.expn.T.to_numpy()
aref_f = b2.A / "predicted_expression_421_11619_250504s123.csv"
Aref = pd.read_csv(aref_f, index_col=0).loc[b2.expn.columns, b2.expn.index].to_numpy() if aref_f.exists() else None
rows, mats = [], []
for s in SEEDS:
    m2, info = b2.train_stage2(s, Z, expv); P = b2.predict_all(m2, Z, expv); info["restarted"] = False
    if info["last_test_r2"] < 0 or b2.collapsed(P):
        m2, info = b2.train_stage2(s + 1000, Z, expv); P = b2.predict_all(m2, Z, expv); info["restarted"] = True
    info.update({"tag": tag, "collapsed": b2.collapsed(P), **b2.pseudobulk_metrics(P)})
    if Aref is not None:
        r_all, r_gene = b2.agreement(P, Aref); info.update({"vs_A_s123_overall_r": r_all, "vs_A_s123_median_per_gene_r": r_gene})
    rows.append(info); print(info, flush=True)
    b2.save_mat(P, f"fig6_chain_v3/{tag}/seed{s}")
    if not b2.collapsed(P):
        mats.append(P)
cons = np.median(np.stack(mats), 0)
pd.DataFrame(cons, index=b2.expn.columns, columns=b2.expn.index).to_csv(MAT / f"{tag}_consensus.csv")
ft.update({"n_seeds_used_in_consensus": len(mats), "consensus": b2.pseudobulk_metrics(cons)})
pd.DataFrame(rows).to_csv(OUT / f"{tag}_stage2.csv", index=False)
pd.DataFrame(hist, columns=["epoch", "train_loss", "val_r2", "test_r2"]).to_csv(OUT / f"{tag}_finetune_history.csv", index=False)

# ---------- optional read thinning ----------
if os.environ.get("DOWNSAMPLE", "0") == "1":
    rng = np.random.default_rng(2024); drows = []
    for frac in (0.5, 0.25, 0.10):
        for rep in range(3):
            thin = pd.DataFrame(rng.binomial(np.round(b2.raw.to_numpy()).astype(np.int64), frac).astype(float), index=b2.raw.index, columns=b2.raw.columns)
            en = b2.normalize_like_notebook(thin); Zt = b2.stage1_z(sd_ft, en, ppi_path, remap=True, pause_mode=PAUSE); ev = en.T.to_numpy()
            for s in (123, 12, 8):
                m2, info = b2.train_stage2(s, Zt, ev); P = b2.predict_all(m2, Zt, ev)
                info.update({"tag": tag, "read_fraction": frac, "rep": rep, "collapsed": b2.collapsed(P),
                             "median_reads_per_cell": float(np.median(thin.sum(0))), **b2.pseudobulk_metrics(P)})
                drows.append(info); b2.save_mat(P, f"fig6_chain_v3/{tag}/down{int(frac * 100)}_rep{rep}_seed{s}"); print(info, flush=True)
    pd.DataFrame(drows).to_csv(OUT / f"{tag}_downsample.csv", index=False)
json.dump(ft, open(OUT / f"{tag}_summary.json", "w"), indent=1, default=float)
print(ft, flush=True)
