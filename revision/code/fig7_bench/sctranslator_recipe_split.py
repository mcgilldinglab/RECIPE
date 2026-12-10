"""scTranslator on RECIPE's single-cell gene split (Fig. 7f benchmark).

Same task as RECIPE and the per-cell baselines: input = per-cell scRibo-seq (library-size normalised, log2(x/m+1), as RECIPE v2);
label = bulk protein y = log2(NC3 / median + 1), known only for TRAINING genes. scTranslator (stage-2 pretrained checkpoint) is
fine-tuned on Rich cells x training genes (each sample = one cell, a random 1000-gene subset of the training genes as the protein
query, as scTranslator's SCDataset), epochs selected on the validation genes (Pearson of the Rich-cell mean), evaluated once on
the test genes. Zero-shot (no fine-tuning) is reported too. Genes need a scTranslator id (Hugo symbol in query_protein_ID.csv);
metrics are on the covered test genes, and per-gene predictions are written so other methods can be compared on the same genes.

env: SPLIT (split seed), SEED (model seed), CKPT, OUT, EPOCHS (100), PATIENCE (15), LR (2e-4), BATCH (4)
"""
import os, sys, time, json, random
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import r2_score

ROOT = Path("/lustre10/scratch/luyingsu/recipe"); D = ROOT / "github_RECIPE_r3/RECIPE/data"; ST = ROOT / "scTranslator"
sys.path.insert(0, str(ST / "code/model"))
from performer_enc_dec import *  # noqa: F401,F403  (classes of the pickled model)

SPLIT = int(os.environ.get("SPLIT", 0)); SEED = int(os.environ.get("SEED", 0))
CKPT = os.environ.get("CKPT", str(ST / "checkpoint/stage2_single-cell_scTranslator.pt"))
EPOCHS = int(os.environ.get("EPOCHS", 100)); PATIENCE = int(os.environ.get("PATIENCE", 15))
LR = float(os.environ.get("LR", 2e-4)); BATCH = int(os.environ.get("BATCH", 4)); NQ = 1000
OUT = Path(os.environ.get("OUT", ROOT / "revision/server_b/results/fig7_bench/sctranslator")) / f"split{SPLIT}_seed{SEED}"
OUT.mkdir(parents=True, exist_ok=True)
t0 = time.time(); log = lambda *m: print(f"[{time.time()-t0:7.0f}s]", *m, flush=True)
strip = lambda ids: pd.Index(ids).astype(str).str.split(".").str[0]

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---- data: identical construction to run_single_cell_baselines.py (--input-normalization libsize) ----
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

# ---- scTranslator ids (Hugo symbol -> my_Id); one transcript per id (first in matrix order) ----
q = pd.read_csv(ST / "dataset/test/query_protein_ID.csv").set_index("Hugo_Symbol")["my_Id"]
gname = pt["gene_name"].reindex(genes).to_numpy()
myid = pd.Series(gname).map(q).to_numpy()
has = ~pd.isna(myid)
ok = has & ~pd.Series(np.where(has, myid, -1)).duplicated(keep="first").to_numpy()
myid = np.where(ok, myid, 0).astype(np.int64)
tr = np.where(ok & (sp == "train"))[0]; va = np.where(ok & (sp == "val"))[0]; te = np.where(ok & (sp == "test"))[0]
log("genes", len(genes), "with id", int(ok.sum()), "train/val/test covered", len(tr), len(va), len(te),
    "of", (sp == "train").sum(), (sp == "val").sum(), (sp == "test").sum(), "Rich cells", int(ref.sum()))
assert len(va) <= NQ and len(te) <= NQ

def mm(v):  # scTranslator's per-sample min-max normalisation to (1e-8, 1)
    lo, hi = v.min(), v.max(); return 1e-8 + (v - lo) / (hi - lo + 1e-12) * (1 - 1e-8)

inp = np.where(ok)[0]  # encoder input: every gene with an id (input Ribo-seq of all genes, as RECIPE)
rna_ids = torch.tensor(myid[inp]).long().to(dev)
Xin = torch.tensor(np.stack([mm(X[inp, c]) for c in range(X.shape[1])]), dtype=torch.float32).to(dev)  # cells x n_in
rc = np.where(ref)[0]

model = torch.load(CKPT, map_location=dev, weights_only=False).to(dev)
opt = torch.optim.Adam(model.parameters(), lr=LR, amsgrad=True)

ENC, DEC = 20000, NQ  # the pretrained MLP translator maps exactly 20,000 encoder positions to 1,000 decoder positions
assert len(inp) <= ENC
npad = ENC - len(inp)
Xpad = torch.cat([Xin, torch.zeros(Xin.shape[0], npad, device=dev)], 1)  # padding as scTranslator's fix_SCDataset (value 0, id 0, mask False)
idpad = torch.cat([rna_ids, torch.zeros(npad, dtype=torch.long, device=dev)])
mpad = torch.cat([torch.ones(len(inp), dtype=torch.bool), torch.zeros(npad, dtype=torch.bool)]).to(dev)

def forward(cidx, gidx):
    b, n = len(cidx), len(gidx)
    x = Xpad[cidx]; xid = idpad.unsqueeze(0).expand(b, -1); xm = mpad.unsqueeze(0).expand(b, -1)
    pid = torch.zeros(DEC, dtype=torch.long); pid[:n] = torch.tensor(myid[gidx]); pid = pid.to(dev).unsqueeze(0).expand(b, -1)
    pm = torch.zeros(b, DEC, dtype=torch.bool, device=dev); pm[:, :n] = True
    _, yh = model(x, xid, pid, enc_mask=xm, dec_mask=pm)
    return yh.reshape(b, DEC)[:, :n]

@torch.no_grad()
def predict(gidx, cidx=rc):
    model.eval(); out = []
    for i in range(0, len(cidx), 8):
        out.append(forward(cidx[i:i + 8], gidx).float().cpu().numpy())
    return np.concatenate(out)  # cells x genes

def met(gidx, P):
    t, p = y[gidx], P.mean(0)
    return {"pearson": float(pearsonr(t, p)[0]), "spearman": float(spearmanr(t, p)[0]), "r2_minmax": float(r2_score(mm(t), mm(p)))}

rows = []
P0v, P0t = predict(va), predict(te); z = {"epoch": 0, **{f"val_{k}": v for k, v in met(va, P0v).items()}, **{f"test_{k}": v for k, v in met(te, P0t).items()}}
log("zero-shot", {k: round(v, 4) for k, v in z.items()}); rows.append(z)
pd.DataFrame({"transcript_id": genes[te], "y": y[te], "pred_zeroshot": P0t.mean(0)}).to_csv(OUT / "test_pred_zeroshot.csv", index=False)

best, best_ep, best_state, bad = -np.inf, 0, None, 0
for ep in range(1, EPOCHS + 1):
    model.train(); perm = np.random.permutation(rc); tl = 0
    for i in range(0, len(perm), BATCH):
        cb = perm[i:i + BATCH]; g = np.random.choice(tr, min(NQ, len(tr)), replace=False)
        yt = torch.tensor(mm(y[g]), dtype=torch.float32, device=dev).unsqueeze(0).expand(len(cb), -1)
        opt.zero_grad(); loss = F.mse_loss(forward(cb, g), yt); loss.backward(); opt.step(); tl += loss.item() * len(cb)
    Pv = predict(va); m = met(va, Pv); rows.append({"epoch": ep, "train_mse": tl / len(perm), **{f"val_{k}": v for k, v in m.items()}})
    log(f"epoch {ep} train_mse {tl/len(perm):.4f} val r {m['pearson']:.4f}")
    if m["pearson"] > best:
        best, best_ep, bad = m["pearson"], ep, 0; best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    else:
        bad += 1
        if bad >= PATIENCE: break

model.load_state_dict(best_state)
Pt, Pv = predict(te), predict(va); mt, mv = met(te, Pt), met(va, Pv)
res = {"method": "scTranslator_finetuned", "split": SPLIT, "seed": SEED, "best_epoch": best_ep, "n_test_covered": len(te),
       "n_test_total": int((sp == "test").sum()), **{f"val_{k}": v for k, v in mv.items()}, **{f"test_{k}": v for k, v in mt.items()},
       **{f"zeroshot_test_{k}": z[f"test_{k}"] for k in ("pearson", "spearman")}, "ckpt": CKPT}
log("final", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()})
pd.DataFrame(rows).to_csv(OUT / "epochs.csv", index=False)
pd.DataFrame({"transcript_id": genes[te], "y": y[te], "pred": Pt.mean(0), "pred_zeroshot": P0t.mean(0)}).to_csv(OUT / "test_pred.csv", index=False)
json.dump(res, open(OUT / "result.json", "w"), indent=1)
