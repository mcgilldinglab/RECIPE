"""scTranslator, the user's fine-tuning protocol (stage3_fine-tune.py --epoch=100 --frac_finetune_test=0.25 --fix_set), on RECIPE's
unified single-cell gene split, with the corrected inference. Fig. 7 benchmark, 10 Dec 2026.

Kept from the official script / the user's workflow
  - checkpoint stage2_single-cell_scTranslator.pt; Adam(amsgrad) lr 2e-4; batch 1; MSE on the masked protein positions; 100 epochs, fixed
    (no early stopping, no model selection on test genes)
  - cells: [:100] of a seeded shuffle of all 421 cells, ShuffleSplit 75/25 -> 75 fine-tuning cells (the 25 are unused, as in the script)
  - --fix_set (store_false) -> SCDataset: per cell, min-max over ALL training proteins, then a random 1000-protein query
  - label = bulk protein y = log2(NC3 / median + 1) of the TRAINING genes, the same for every cell
Changed (official usage / honest evaluation)
  - genes: unified split rs<SPLIT>; train genes = labels; val genes only for a diagnostic; test genes never seen
  - encoder input = the whole id-bearing Ribo profile of the cell (same in fine-tuning and inference), not only the queried chunk
  - inference: query genes in chunks of <= 1000, NREP random slot orders averaged (the output depends on slot position/companions)
  - metric: Pearson of the Rich-cell mean on TEST genes only (Fig. 7 protocol); never pooled with training genes
  - input = RECIPE v2 per-cell Ribo (library size, log2(x/m+1)), the same input as every other Fig. 7 method

env: SPLIT, SEED, CKPT, EPOCHS (100), NCELL (100), FRAC (0.25), NREP (5), EVAL_EVERY (10), OUT
"""
import os, sys, time, json, random
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import ShuffleSplit

ROOT = Path("/lustre10/scratch/luyingsu/recipe"); D = ROOT / "github_RECIPE_r3/RECIPE/data"; ST = ROOT / "scTranslator"
sys.path.insert(0, str(ST / "code/model"))
from performer_enc_dec import *  # noqa: F401,F403  (classes of the pickled model)

SPLIT = int(os.environ.get("SPLIT", 3)); SEED = int(os.environ.get("SEED", 0))
CKPT = os.environ.get("CKPT", str(ST / "checkpoint/stage2_single-cell_scTranslator.pt"))
EPOCHS = int(os.environ.get("EPOCHS", 100)); NCELL = int(os.environ.get("NCELL", 100)); FRAC = float(os.environ.get("FRAC", 0.25))
NREP = int(os.environ.get("NREP", 5)); EVAL_EVERY = int(os.environ.get("EVAL_EVERY", 10)); LR = 2e-4; ENC, DEC = 20000, 1000
OUT = Path(os.environ.get("OUT", ROOT / "revision/server_b/results/fig7_bench/sctranslator_author")) / f"split{SPLIT}_seed{SEED}"
OUT.mkdir(parents=True, exist_ok=True)
t0 = time.time(); log = lambda *m: print(f"[{time.time()-t0:7.0f}s]", *m, flush=True)
strip = lambda ids: pd.Index(ids).astype(str).str.split(".").str[0]

def setup_seed(s):  # as scTranslator utils.setup_seed
    torch.manual_seed(s); torch.cuda.manual_seed_all(s); np.random.seed(s); random.seed(s); torch.backends.cudnn.deterministic = True
setup_seed(SEED)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---- data: identical construction to sctranslator_recipe_split.py / run_single_cell_baselines.py (--input-normalization libsize) ----
expn = pd.read_csv(D / "single_cell/expression_raw.csv", index_col=0).fillna(0)
genes, cells = strip(expn.index), expn.columns
meta = pd.read_csv(D / "single_cell/metadata.csv", index_col=0); meta = meta[~meta.index.duplicated()]
ref = (meta.reindex(cells)["fraction"].to_numpy() == "Rich")
prot = pd.read_csv(D / "pausing/cds_annotations.csv"); prot["tx"] = strip(prot["transcript_id_x"])
pt = prot.drop_duplicates("tx").set_index("tx")
raw = pt["NC3"].reindex(genes).fillna(0).to_numpy(float)
y = np.log2(raw / np.median(pd.read_csv(D / "bulk/human_reference.csv")["NC3"].values) + 1)
spf = D / f"splits/single_cell_split_rs{SPLIT}.csv"
if not spf.exists(): spf = ROOT / f"revision/server_b/results/sc_unified_split/single_cell_split_rs{SPLIT}.csv"
s = pd.read_csv(spf); assert (strip(s.transcript_id) == genes).all()
sp = s.split.to_numpy()
C = np.clip(expn.to_numpy(np.float64), 0, None); tot = C.sum(0); L = C / np.where(tot > 0, tot, 1.0) * np.median(tot[tot > 0])
refg = np.isin(np.asarray(genes), strip(pd.read_csv(D / "bulk/human_reference.csv").transcript_id).to_numpy())
X = np.log2(L / float(np.median(L[refg][:, ref].mean(1))) + 1.0).astype(np.float32)  # genes x cells

# ---- scTranslator ids (Hugo symbol -> my_Id, official query table; agrees with ID_dic); one transcript per id ----
q = pd.read_csv(ST / "dataset/test/query_protein_ID.csv").set_index("Hugo_Symbol")["my_Id"]
myid = pd.Series(pt["gene_name"].reindex(genes).to_numpy()).map(q).to_numpy()
has = ~pd.isna(myid)
ok = has & ~pd.Series(np.where(has, myid, -1)).duplicated(keep="first").to_numpy()
myid = np.where(ok, myid, 0).astype(np.int64)
tr = np.where(ok & (sp == "train"))[0]; va = np.where(ok & (sp == "val"))[0]; te = np.where(ok & (sp == "test"))[0]
assert not (set(tr) & set(te)) and not (set(tr) & set(va))
log("split", SPLIT, "seed", SEED, "| genes with id", int(ok.sum()), "train/val/test covered", len(tr), len(va), len(te),
    "of", (sp == "train").sum(), (sp == "val").sum(), (sp == "test").sum())

def mm(v):  # scTranslator utils.normalization: min-max to (1e-8, 1)
    lo, hi = v.min(), v.max(); return 1e-8 + (v - lo) / (hi - lo) * (1 - 1e-8)

# ---- cells: [:NCELL] of a seeded shuffle, then ShuffleSplit(test_size=FRAC) as stage3_fine-tune.py ----
order = np.random.RandomState(SEED).permutation(len(cells))[:NCELL]
setup_seed(SEED + 1)  # the script re-seeds with seed + repeat (repeat = 1) before ShuffleSplit
ft_idx, _ = next(ShuffleSplit(n_splits=1, test_size=FRAC, random_state=SEED + 1).split(order))
ft_cells = order[ft_idx]; rc = np.where(ref)[0]; rc_unseen = np.setdiff1d(rc, ft_cells)
log("fine-tune cells", len(ft_cells), dict(pd.Series(meta.reindex(cells)["fraction"].to_numpy()[ft_cells]).value_counts()),
    "| Rich eval cells", len(rc), "(not fine-tuned on:", len(rc_unseen), ")")

# ---- encoder input: whole id-bearing profile, min-max per cell, zero-padded to 20000 (as SCDataset / fix_SCDataset) ----
inp = np.where(ok)[0]; assert len(inp) <= ENC
npad = ENC - len(inp)
Xin = torch.tensor(np.stack([mm(X[inp, c]) for c in range(X.shape[1])]), dtype=torch.float32)
Xpad = torch.cat([Xin, torch.zeros(Xin.shape[0], npad)], 1).to(dev)
idpad = torch.cat([torch.tensor(myid[inp]), torch.zeros(npad, dtype=torch.long)]).to(dev)
mpad = torch.cat([torch.ones(len(inp), dtype=torch.bool), torch.zeros(npad, dtype=torch.bool)]).to(dev)
ytr_mm = mm(y[tr])  # per-cell min-max over all training proteins; identical for every cell (bulk label)

model = torch.load(CKPT, map_location=dev, weights_only=False).to(dev)
opt = torch.optim.Adam(model.parameters(), lr=LR, amsgrad=True)

def forward(cidx, gidx):
    b, n = len(cidx), len(gidx)
    pid = torch.zeros(DEC, dtype=torch.long); pid[:n] = torch.tensor(myid[gidx]); pid = pid.to(dev).unsqueeze(0).expand(b, -1)
    pm = torch.zeros(b, DEC, dtype=torch.bool, device=dev); pm[:, :n] = True
    _, yh = model(Xpad[cidx], idpad.unsqueeze(0).expand(b, -1), pid, enc_mask=mpad.unsqueeze(0).expand(b, -1), dec_mask=pm)
    return yh.reshape(b, DEC)[:, :n]

@torch.no_grad()
def predict(gidx, cidx, nrep=NREP):
    """cells x genes; genes in chunks of <= 1000 with NREP random slot orders (fixed rng, same for every call), averaged."""
    model.eval(); rng = np.random.RandomState(12345); P = np.zeros((len(cidx), len(gidx)))
    for _ in range(nrep):
        perm = rng.permutation(len(gidx))
        for ch in np.array_split(perm, int(np.ceil(len(gidx) / DEC))):
            for i in range(0, len(cidx), 8):
                P[i:i + 8, ch] += forward(cidx[i:i + 8], gidx[ch]).float().cpu().numpy()
    return P / nrep

def met(gidx, P):
    t, p = y[gidx], P.mean(0)
    return {"pearson": float(pearsonr(t, p)[0]), "spearman": float(spearmanr(t, p)[0])}

def evaluate(ep):
    Pv, Pt = predict(va, rc), predict(te, rc)
    r = {"epoch": ep, **{f"val_{k}": v for k, v in met(va, Pv).items()}, **{f"test_{k}": v for k, v in met(te, Pt).items()},
         "test_pearson_unseen_rich": met(te, Pt[np.isin(rc, rc_unseen)])["pearson"],
         "train_pearson_rich": met(tr[:DEC], predict(tr[:DEC], rc, 1))["pearson"]}
    log("eval", {k: round(v, 4) for k, v in r.items()}); return r, Pt.mean(0)

rows = []; r0, p0 = evaluate(0); rows.append(r0)
best = (-np.inf, 0, None)
for ep in range(1, EPOCHS + 1):
    model.train(); tl = 0
    for c in np.random.permutation(ft_cells):           # batch 1, one sample per fine-tuning cell
        g = np.random.choice(len(tr), min(DEC, len(tr)), replace=False)
        yt = torch.tensor(ytr_mm[g], dtype=torch.float32, device=dev).unsqueeze(0)
        opt.zero_grad(); loss = F.mse_loss(forward(np.array([c]), tr[g]), yt); loss.backward(); opt.step(); tl += loss.item()
    if ep % EVAL_EVERY == 0 or ep == EPOCHS:
        r, p = evaluate(ep); r["train_mse"] = tl / len(ft_cells); rows.append(r)
        if r["val_pearson"] > best[0]: best = (r["val_pearson"], ep, p)
    else:
        log(f"epoch {ep} train_mse {tl/len(ft_cells):.5f}")

final = rows[-1]
res = {"method": "scTranslator_author_protocol", "split": SPLIT, "seed": SEED, "epochs": EPOCHS, "n_ft_cells": int(len(ft_cells)),
       "n_test_covered": int(len(te)), "n_test_total": int((sp == "test").sum()), "nrep": NREP,
       "test_pearson": final["test_pearson"], "test_spearman": final["test_spearman"], "val_pearson": final["val_pearson"],
       "test_pearson_unseen_rich": final["test_pearson_unseen_rich"], "train_pearson_rich": final["train_pearson_rich"],
       "zeroshot_test_pearson": r0["test_pearson"], "valbest_epoch": best[1],
       "valbest_test_pearson": float(pearsonr(y[te], best[2])[0]), "ckpt": CKPT}
log("final", res)
pd.DataFrame(rows).to_csv(OUT / "epochs.csv", index=False)
pd.DataFrame({"transcript_id": np.asarray(genes)[te], "y": y[te], "pred": p, "pred_valbest": best[2], "pred_zeroshot": p0}).to_csv(
    OUT / "test_pred.csv", index=False)
json.dump(res, open(OUT / "result.json", "w"), indent=1)
log("done")
