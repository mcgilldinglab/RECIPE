"""Benchmark on the lab's own data: RECIPE (B-4 pausefix checkpoints) vs Ribo-seq vs the reference-trained baselines (baselines.py).
  ref_human / ref_mouse  the training references themselves (HEK293T NC/KD; C18-4 NC/KO), per seed on that seed's held-out TEST genes
                         (notebook split; every method was trained on the same NC train genes):
                           NC  : rNC2 -> NC3 (in-distribution test set)
                           KD  : rKD2 -> KD3 (unseen condition, same genes)
                           KD - NC log2FC on the test genes (predicted KD - predicted NC vs KD3 - NC3)
                         RECIPE pausing = recomputed counts (RECIPE_PAUSE=recomputed, pause_recomputed.py), as for the checkpoints
  labwt                  lab mouse WT Ribo-seq (WT1, WT2; from_A_ribo_WT_20261031, pausing in results/wt_ribo_20261031/pausing) vs the lab
                         proteome (WT-1..3, cKO-1..3; Protein quantitation.xlsx), node level, as pairs_wt.py; no cKO Ribo-seq exists, so
                         across proteins only: each Ribo replicate vs WT mean, cKO mean and every proteome sample
Usage: python bench_inhouse.py ref_human|ref_mouse|labwt      Outputs: results/<set>_{long,summary}.csv
"""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from scipy import sparse as sp
from scipy.stats import pearsonr, spearmanr
from torch_geometric.data import Data
from torch_geometric.utils import from_scipy_sparse_matrix

ROOT = Path("/scratch/luyingsu/recipe"); HERE = Path(__file__).resolve().parent; OUT = HERE / "results"; OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT / "revision/server_b/code/v2_pausefix/common")); sys.path.insert(0, str(ROOT / "revision/server_b/code")); sys.path.insert(0, str(HERE))
import recipe_bulk_core as core  # noqa: E402
import pause_recomputed  # noqa: E402
from baselines import SEEDS, METHODS, predict_one, load_predictors, load_seed_models  # noqa: E402

SET = sys.argv[1]; SP = "human" if SET == "ref_human" else "mouse"
CKPT = {"human": str(ROOT / "revision/server_b/results/fig3_ppi_swap_pausefix/ppi9606v2/model_seed{s}.pth"),
        "mouse": str(ROOT / "revision/server_b/results/ppi_small_pausefix/c18_unknown/mouse_ppi10090v2/model_seed{s}.pth")}[SP]
NPZ = ROOT / f"from_A_rebuttal_final/my_project/data/ppi_small_20261023/{SP}_string12_v2.npz"
ref = pd.read_csv(ROOT / f"RECIPE/data/bulk/{SP}_reference.csv"); N = len(ref)
seq = torch.tensor(np.load(ROOT / f"RECIPE/data/bulk/{SP}_sequence_unknown.npy"), dtype=torch.float32)
ei, _ = from_scipy_sparse_matrix(sp.load_npz(NPZ).tocoo())
dev = torch.device("cpu"); torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))); lg = core.log2_median


def model(s):
    m = core.NeuralGraph(); m.load_state_dict(torch.load(CKPT.format(s=s), map_location="cpu")); return m.eval()


def recipe(m, x, pause):
    g = Data(x=torch.tensor(x, dtype=torch.float32).view(-1, 1), edge_index=ei); g.seq = seq; g.pause = torch.tensor(pause, dtype=torch.float32).view(-1, 1)
    return core.predict(m, g, dev)


def m_row(y, preds, **tag):
    out = []
    for k, p in preds.items():
        out.append({**tag, "method": k, "n_genes": len(y), "spearman": spearmanr(y, p)[0], "pearson": pearsonr(y, p)[0],
                    "R2": 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum(), "sign_agree": float((np.sign(p) == np.sign(y)).mean())})
    return out


rows = []
if SET.startswith("ref_"):
    pnc, pkd = {"human": ("High_Pause_Countsnc", "High_Pause_Countskd"), "mouse": ("High_Pause_Countsc18nc", "High_Pause_Countsc18ko")}[SP]
    ref = pause_recomputed.apply(ref, SP, pnc, pkd)  # requires RECIPE_PAUSE=recomputed semantics: corrected pausing, as for the checkpoints
    xn, xk = lg(ref[["rNC2"]].values).ravel(), lg(ref[["rKD2"]].values).ravel()
    yn, yk = lg(ref[["NC3"]].values).ravel(), lg(ref[["KD3"]].values).ravel()
    pn, pk = ref[pnc].fillna(0).to_numpy(), ref[pkd].fillna(0).to_numpy()
    for s in SEEDS:
        _, _, te = core.notebook_split(N, s); m = model(s)
        bm = load_seed_models(SP, s)
        PN = {"RECIPE": recipe(m, xn, pn), "RiboSeq": xn, **{k: predict_one(k, bm[k], xn) for k in METHODS}}
        PK = {"RECIPE": recipe(m, xk, pk), "RiboSeq": xk, **{k: predict_one(k, bm[k], xk) for k in METHODS}}
        rows += m_row(yn[te], {k: v[te] for k, v in PN.items()}, analysis="test_genes_NC", unit=f"seed{s}")
        rows += m_row(yk[te], {k: v[te] for k, v in PK.items()}, analysis="test_genes_KD", unit=f"seed{s}")
        rows += m_row(yk[te] - yn[te], {k: PK[k][te] - PN[k][te] for k in PN}, analysis="test_genes_KD_minus_NC", unit=f"seed{s}")
        print(SET, s, "done", flush=True)
else:  # labwt
    IN = Path("/scratch/luyingsu/from_A_ribo_WT_20261031"); RES = ROOT / "revision/server_b/results/wt_ribo_20261031"
    ref["tx"] = ref.transcript_id.str.split(".").str[0]; ref["pid"] = ref.protein_id_x.astype(str).str.split(".").str[0]
    ms_ = [model(s) for s in SEEDS]; BL = load_predictors("mouse"); P = {}
    for r in ("WT1", "WT2"):
        fc = pd.read_csv(IN / f"Ribo-{r}-counts.txt", sep="\t", comment="#"); fc["tx"] = fc.Geneid.str.split(".").str[0]
        x = lg(ref.tx.map(fc.groupby("tx")[fc.columns[6]].max()).fillna(0).to_numpy().reshape(-1, 1)).ravel()
        pc = pd.read_csv(RES / f"pausing/{r}/pause_counts.csv"); pc["pid"] = pc.protein_id.str.split(".").str[0]
        pause = ref.pid.map(pc.set_index("pid").High_Pause_Counts).fillna(0).to_numpy()
        P[r] = {"RECIPE": np.mean([recipe(m, x, pause) for m in ms_], 0), "RiboSeq": x, **{k: f(x) for k, f in BL.items()}}
    COLS = ["WT-1", "WT-2", "WT-3", "cKO-1", "cKO-2", "cKO-3"]
    ms = pd.read_excel(IN / "Protein quantitation.xlsx"); ms["pid"] = ms.Accession.str.split(".").str[0]
    t = ref[["pid"]].merge(ms[["pid"] + COLS], on="pid", how="left")
    for c in COLS:
        t[c] = np.log2(t[c] / t[c].median() + 1)
    t["WT_mean"] = t[COLS[:3]].mean(1).where(t[COLS[:3]].notna().sum(1) >= 2)   # mean over >= 2 detected replicates
    t["cKO_mean"] = t[COLS[3:]].mean(1).where(t[COLS[3:]].notna().sum(1) >= 2)
    for r in P:
        for c in ["WT_mean", "cKO_mean"] + COLS:
            ok = t[c].notna().to_numpy()
            rows += m_row(t[c].to_numpy()[ok], {k: v[ok] for k, v in P[r].items()},
                          analysis="across_protein_" + ("WT" if c.startswith("WT") else "cKO") + ("_mean" if "mean" in c else "_single"), unit=f"{r}x{c}")

long = pd.DataFrame(rows).assign(set=SET); long.to_csv(OUT / f"{SET}_long.csv", index=False)
summ = long.groupby(["analysis", "method"], sort=False).agg(n_units=("unit", "nunique"), n_genes=("n_genes", "median"), spearman=("spearman", "mean"),
                                                             pearson=("pearson", "mean"), R2=("R2", "mean"), sign_agree=("sign_agree", "mean")).reset_index()
summ.to_csv(OUT / f"{SET}_summary.csv", index=False)
pd.set_option("display.width", 250); print(f"######## {SET}"); print(summ.round(3).to_string(index=False))
