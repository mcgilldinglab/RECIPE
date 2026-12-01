"""T18 (6 Nov, user): R1C2 design with a PUBLIC HEK293(T) proteome as the label instead of the in-house MS.
Label (one dataset per run, --dataset): mean of 3 replicates, mapped to the 7,132 HEK293T nodes by first gene name (ENSP_GENE.csv, max
over duplicate genes, as A's opencell_labels), log2(x/median + 1) over the labelled proteins (author's transform).
Input/graph/model/training = Fig. 3 / opencell_heldout_model.py (our HEK293T Ribo-seq rNC2, NC pausing, sequence, STRING v2 PPI, all
7,132 nodes in the graph; unlabelled nodes are never used for loss, early stopping or evaluation).
Split among labelled proteins (as partial_lowabund_missingness.py): bottom 50% by the dataset's own abundance; 10% of it withheld;
8.33% of all labelled proteins as random test; the rest train/val (75 : 16.7). Ribo-seq baseline = linear calibration on train.
Pred files contain only labelled proteins; column names follow partial_lowabund_missingness.py so that r1c2_hide_table.py can read
them: y_KD / RECIPE_KD / Ribo-seq_KD = the public label and its predictions (no KD condition here), low15 = bottom-50% flag."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
sys.path.insert(0, "/scratch/luyingsu/recipe/revision/server_b/code/v2_reruns")
import common.recipe_bulk_core as core  # noqa: E402
from common.recipe_bulk_core import DATA_DIR, TRAIN_FRAC, VAL_FRAC, load_species, log2_median, predict, train_model  # noqa: E402
P = "/scratch/luyingsu/recipe/from_A_rebuttal_final/recipe_revision_data/public_data_20261021/"
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--dataset", required=True,
    choices=["opencell", "dda500", "directdia500", "diann500"]); ap.add_argument("--low", type=float, default=0.5)
ap.add_argument("--hide", type=float, default=0.10); ap.add_argument("--random-test", type=float, default=0.0833)
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 8, 12, 48]); args = ap.parse_args()
OUT = Path(args.out); OUT.mkdir(parents=True, exist_ok=False); core.CACHE_DIR = OUT / "cache"
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); print("PPI", core.ppi_variant(), dev, vars(args), flush=True)
sd = load_species("human")
gene = sd.df["protein_x"].astype(str).str.split(".").str[0].map(pd.read_csv(DATA_DIR / "ENSP_GENE.csv").drop_duplicates("protein_id").set_index("protein_id")["gene_name"])


def bygene(t, gcol, cols):
    t = t.copy(); t[cols] = t[cols].apply(pd.to_numeric, errors="coerce").replace(0, np.nan); t["g"] = t[gcol].astype(str).str.split(";").str[0]
    t = t.dropna(subset=cols, how="all"); t["m"] = t[cols].mean(axis=1)
    return gene.map(t.sort_values("m").groupby("g").last()["m"]).to_numpy(dtype=float)


if args.dataset == "opencell":
    pg = pd.read_csv(P + "PXD029191/proteinGroups.txt", sep="\t", low_memory=False)
    for c in ("Reverse", "Potential contaminant", "Only identified by site"):
        pg = pg[pg[c] != "+"]
    raw = bygene(pg.dropna(subset=["Gene names"]), "Gene names", ["iBAQ HEK_1", "iBAQ HEK_2", "iBAQ HEK_3"])
elif args.dataset in ("dda500", "directdia500"):
    f = "Spectronaut_DDA_protein_result.tsv" if args.dataset == "dda500" else "directDIA_pro_quantity.tsv"
    raw = bygene(pd.read_csv(P + "PXD029738/" + f, sep="\t" if args.dataset == "dda500" else ","), "PG.Genes", ["500ng_1", "500ng_2", "500ng_3"])
else:
    r = pd.read_csv(P + "PXD029738/DIANN_noirt_500ng_fasta_report.tsv", sep="\t", usecols=["Run", "Genes", "PG.Quantity"])
    w = r.drop_duplicates(["Run", "Genes"]).pivot(index="Genes", columns="Run", values="PG.Quantity"); w.columns = ["q1", "q2", "q3"]
    raw = bygene(w.reset_index(), "Genes", ["q1", "q2", "q3"])
lab = np.flatnonzero(np.isfinite(raw)); y = np.zeros(len(raw), dtype=np.float32); y[lab] = log2_median(raw[lab].reshape(-1, 1)).ravel()
a = np.log2(raw[lab]); low = lab[a <= np.quantile(a, args.low)]
print(args.dataset, "labelled", len(lab), "bottom", len(low), flush=True)
g = sd.nc.clone(); g.y = torch.tensor(y).view(-1, 1); x = g.x.view(-1).cpu().numpy().astype(float)
for seed in args.seeds:
    t0 = time.time(); rng = np.random.default_rng(seed)
    test = np.sort(rng.choice(low, size=int(round(args.hide * len(low))), replace=False))
    rest = rng.permutation(np.setdiff1d(lab, test)); n_rt = int(round(args.random_test * len(lab)))
    rtest, rest = np.sort(rest[:n_rt]), rest[n_rt:]
    n_val = int(round(len(rest) * VAL_FRAC / (TRAIN_FRAC + VAL_FRAC))); val, trn = np.sort(rest[:n_val]), np.sort(rest[n_val:])
    model, info = train_model(g, trn, val, seed=seed, device=dev, patience=sd.spec.patience)
    p = predict(model, g, dev).astype(float); b, c = np.polyfit(x[trn], y[trn], 1)
    split = np.full(len(raw), "unlabelled", dtype=object); split[trn] = "train"; split[val] = "val"; split[rtest] = "random_test"; split[test] = "test"
    pr = pd.DataFrame({"transcript_id": sd.df["transcript_id"], "log2_raw_intensity": np.log2(raw), "low15": np.isin(np.arange(len(raw)), low),
                       "split": split, "y_KD": y, "RECIPE_KD": p, "Ribo-seq_KD": b * x + c}).iloc[lab]
    pr.to_csv(OUT / f"pred_human_seed{seed}.csv.gz", index=False)
    print(seed, f"test={len(test)} rt={len(rtest)} val={len(val)} train={len(trn)}", info, f"{time.time() - t0:.0f}s", flush=True)
json.dump(vars(args) | {"ppi": core.ppi_variant(), "n_labelled": int(len(lab))}, open(OUT / "config.json", "w"), indent=1)
