"""PPI module (Module B embeddings -> Module C edge classifier) on the small STRING-only graph v2, with held-out databases.

Run with RECIPE_PPI=string_v2. For each species and seed:
  full  : Module B on the full v2 graph (notebook protocol: all proteins, NC, + self loops, lr 7e-2, early stopping on train R^2,
          patience 500) -> embeddings; edge classifier MLP(cat(h_i, h_j)) as in the paper (uniform negatives) and with
          degree-proportional negatives; symmetric score s(i,j) = [C(h_i,h_j) + C(h_j,h_i)] / 2 for every pair i < j.
          Refined network (Methods thresholds): new = s > 0.99 and absent from v2; removed = s < 0.5 and present in v2.
  q10   : 10% of v2 edges withheld from every input before Module B / C training; withheld edges are then scored.
Evaluation (all with tests from common/stats.py):
  * withheld edges and every held-out database (pairs absent from v2) vs pair-level degree-matched and uniform negatives
    (10 per positive): AUROC (Mann–Whitney P), AUPRC;
  * fraction of new edges supported by a held-out database vs degree-matched control pairs (Fisher's exact test);
  * co-expression across the 6 MS replicates for new / removed / random / degree-matched random pairs (Cohen's d, Welch P).
Human held-out databases: external_ppi_sets_20261023_ppi-string_v2 (CORUM, IntAct, BioGRID+HuRI, ligand-receptor, BioPlex,
HuRI). Mouse: BioGRID (gene symbols), CORUM (UniProt / ENSMUSP), ligand-receptor (gene symbols), mapped here.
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
from scipy.stats import ttest_ind
from sklearn.metrics import average_precision_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0]))
sys.path.insert(0, str(HERE.parents[0] / "heldout_ppi_recovery_20261021"))
import heldout_ppi_recovery as H  # noqa: E402  (Module B / classifier / negative sampling, unchanged)
from common.recipe_bulk_core import DATA_DIR, load_edge_index, load_species, log2_median, ppi_path, ppi_suffix, ppi_variant  # noqa: E402
from common.stats import auroc_test, rate_test  # noqa: E402

BASE = Path("/scratch/luyingsu/recipe/revision/server_b/results/v2_reruns/pausefix")
OUT = BASE / ("ppi_module_v2_threshold_sweep" + ppi_suffix())
EXT_HUMAN = BASE / ("external_ppi_sets_20261023" + ppi_suffix())


def mouse_external(sd, train):
    m = pd.read_csv(DATA_DIR / "msensp_enst_uniport.csv")
    ensp = sd.df["protein_x"].astype(str).str.split(".").str[0].to_numpy() if "protein_x" in sd.df else \
        sd.df["protein_id_x"].astype(str).str.split(".").str[0].to_numpy()
    e2n = {p: i for i, p in enumerate(ensp)}
    g2n, u2n = {}, {}
    for p, g, u in zip(m.protein_id, m.gene_name, m.protein):
        if p in e2n:
            if isinstance(g, str):
                g2n.setdefault(g, set()).add(e2n[p])
            if isinstance(u, str):
                u2n.setdefault(u, set()).add(e2n[p])

    def nodes(x, by_gene):
        if not isinstance(x, str):
            return set()
        if x.startswith("ENSMUSP"):
            return {e2n[x]} if x in e2n else set()
        return (g2n if by_gene else u2n).get(x, set())

    def pairs(a, b, by_gene):
        out = set()
        for x, y in zip(a, b):
            for i in nodes(x, by_gene):
                for j in nodes(y, by_gene):
                    if i != j:
                        out.add((min(i, j), max(i, j)))
        return np.array(sorted(out - train), dtype=np.int64).reshape(-1, 2)

    bg = pd.read_csv(DATA_DIR / "ppiBIOGRID_ms.csv")
    co = pd.read_csv(DATA_DIR / "corumppims.csv")
    lr = pd.read_csv(DATA_DIR / "mslr.csv") if (DATA_DIR / "mslr.csv").exists() else None  # not transferred to B
    sets = {"BioGRID_gene_level": pairs(bg.OFFICIAL_SYMBOL_A, bg.OFFICIAL_SYMBOL_B, True),
            "CORUM_complexes": pairs(co.Protein1, co.Protein2, False)}
    if lr is not None:
        sets["ligand_receptor_gene_level"] = pairs(lr["from"], lr["to"], True)
    return sets


def human_external():
    return {f.name.replace("_heldout_pairs.npy", ""): np.load(f).astype(np.int64) for f in sorted(EXT_HUMAN.glob("*_heldout_pairs.npy"))}


def score_all_pairs(mlp, z, n, device, chunk=4_000_000):
    """Symmetric scores for all i < j (upper triangle), returned as float16 to keep memory modest."""
    iu = np.triu_indices(n, 1)
    s = np.empty(len(iu[0]), dtype=np.float16)
    for k in range(0, len(s), chunk):
        s[k:k + chunk] = H.sym_score(mlp, z, np.stack([iu[0][k:k + chunk], iu[1][k:k + chunk]], 1), device)
    return iu, s


def eval_sets(mlp, z, sets, deg, known, n, device, rng):
    res = {}
    for name, pos in sets.items():
        if len(pos) < 20:
            res[name] = {"n_pos": int(len(pos)), "note": "too few pairs"}
            continue
        if len(pos) > 20000:  # subsample very large sets for speed (fixed rng)
            pos = pos[rng.choice(len(pos), 20000, replace=False)]
        sp_ = H.sym_score(mlp, z, pos, device)
        out = {"n_pos": int(len(pos)), "frac_pos_touching_isolated": float((np.minimum(deg[pos[:, 0]], deg[pos[:, 1]]) == 0).mean())}
        for kind in ("degree_matched", "uniform"):
            neg = H.matched_negatives(pos, deg, known, n, 10, rng) if kind == "degree_matched" else H.uniform_negatives(10 * len(pos), known, n, rng)
            sn = H.sym_score(mlp, z, neg, device)
            t = auroc_test(sp_, sn)
            out[kind] = {**t, "auprc": float(average_precision_score(np.r_[np.ones(len(sp_)), np.zeros(len(sn))], np.r_[sp_, sn])),
                         "auprc_baseline": len(sp_) / (len(sp_) + len(sn))}
        res[name] = out
    return res


def coexpression(df, pairs):
    x = np.column_stack([log2_median(df[[c]].values).ravel() for c in ("NC1", "NC2", "NC3", "KD1", "KD2", "KD3")])
    x = (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-9)
    return (x[pairs[:, 0]] * x[pairs[:, 1]]).mean(1)


def cohen_d(a, b):
    return float((a.mean() - b.mean()) / np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2))


def run(species, mode, seed, device):
    path = OUT / species / mode / f"seed{seed}.json"
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rng = np.random.default_rng(seed)
    sd = load_species(species)
    n = len(sd.df)
    full = H.undirected(load_edge_index(ppi_path(species)))
    full_set = set(map(tuple, full))
    if mode == "q10":
        perm = rng.permutation(len(full))
        k = int(round(0.10 * len(full)))
        held, kept = full[perm[:k]], full[perm[k:]]
    else:
        held, kept = np.empty((0, 2), int), full
    ei = H.both(kept)
    z, binfo = H.train_module_b(sd, species, ei, seed, device)
    deg = np.bincount(kept.ravel(), minlength=n)
    ext = human_external() if species == "human" else mouse_external(sd, full_set)
    known = full_set | {tuple(p) for s in ext.values() for p in map(tuple, s)}
    res = {"species": species, "mode": mode, "seed": seed, "ppi_variant": ppi_variant(), "graph": str(ppi_path(species)),
           "n_nodes": n, "n_edges_undirected": int(len(full)), "n_heldout": int(len(held)), **binfo, "eval": {}}
    for scheme in ("uniform", "degree"):
        mlp = H.train_classifier(z, kept, n, scheme, seed, device)
        sets = dict(ext)
        if mode == "q10":
            sets = {"withheld_known_edges": held, **sets}
        res["eval"][scheme] = eval_sets(mlp, z, sets, deg, known, n, device, rng)
        if mode == "full" and scheme == "uniform":  # refined network as in Fig. 5 (paper scheme)
            iu, s = score_all_pairs(mlp, z, n, device)
            in_g = np.zeros(len(s), bool)
            idx = full[:, 0] * n + full[:, 1]
            lin = iu[0].astype(np.int64) * n + iu[1]
            in_g[np.isin(lin, idx)] = True
            new = np.stack([iu[0][(s > 0.99) & ~in_g], iu[1][(s > 0.99) & ~in_g]], 1)
            rem = np.stack([iu[0][(s < 0.5) & in_g], iu[1][(s < 0.5) & in_g]], 1)
            np.save(path.with_name(f"seed{seed}_new_edges.npy"), new.astype(np.int32))
            np.save(path.with_name(f"seed{seed}_removed_edges.npy"), rem.astype(np.int32))
            ctrl = H.matched_negatives(new, deg, full_set, n, 5, rng) if len(new) else np.empty((0, 2), int)
            rnd = H.uniform_negatives(max(len(new), 1000), full_set, n, rng)
            ext_all = set().union(*[set(map(tuple, v)) for v in ext.values()])
            sup = lambda pp: sum((int(a), int(b)) in ext_all for a, b in pp)  # noqa: E731
            ref = {"n_new": int(len(new)), "n_removed": int(len(rem)), "n_kept_known": int(in_g.sum() - len(rem)),
                   "new_supported_by_heldout_db": rate_test(sup(new), max(len(new), 1), sup(ctrl), max(len(ctrl), 1)) if len(new) else None}
            ce = {k: coexpression(sd.df, v) for k, v in (("new", new), ("removed", rem), ("kept_known", full[rng.choice(len(full), 20000)]),
                                                        ("random", rnd), ("degree_matched_to_new", ctrl)) if len(v)}
            ref["coexpression_mean"] = {k: float(v.mean()) for k, v in ce.items()}
            for a, b in (("new", "removed"), ("new", "random"), ("new", "degree_matched_to_new"), ("kept_known", "removed")):
                if a in ce and b in ce:
                    ref[f"coexpr_{a}_vs_{b}"] = {"cohen_d": cohen_d(ce[a], ce[b]),
                                                 "p_welch_one_sided": float(ttest_ind(ce[a], ce[b], equal_var=False, alternative="greater").pvalue)}
            res["refined_network"] = ref
            # threshold sweep (R1C4): same scores, addition x removal thresholds
            sweep = []
            kk = full[rng.choice(len(full), 20000)]; ce_k = coexpression(sd.df, kk)
            for t_add in (0.90, 0.95, 0.99):
                nw = np.stack([iu[0][(s > t_add) & ~in_g], iu[1][(s > t_add) & ~in_g]], 1)
                ce_n = coexpression(sd.df, nw) if len(nw) else np.array([])
                for t_rem in (0.1, 0.3, 0.5):
                    rm = np.stack([iu[0][(s < t_rem) & in_g], iu[1][(s < t_rem) & in_g]], 1)
                    ce_r = coexpression(sd.df, rm) if len(rm) else np.array([])
                    sweep.append({"add_threshold": t_add, "remove_threshold": t_rem, "n_new": int(len(nw)), "n_removed": int(len(rm)),
                                  "frac_string_removed": float(len(rm) / len(full)),
                                  "coexpr_new_mean": float(ce_n.mean()) if len(ce_n) else None,
                                  "coexpr_removed_mean": float(ce_r.mean()) if len(ce_r) else None, "coexpr_kept_mean": float(ce_k.mean()),
                                  "cohen_d_kept_vs_removed": cohen_d(ce_k, ce_r) if len(ce_r) > 1 else None,
                                  "cohen_d_new_vs_removed": cohen_d(ce_n, ce_r) if len(ce_n) > 1 and len(ce_r) > 1 else None})
            res["threshold_sweep"] = sweep
    res["runtime_s"] = round(time.time() - t0, 1)
    path.write_text(json.dumps(res, indent=2))
    print(species, mode, seed, json.dumps({k: res["eval"]["uniform"].get(k, {}).get("degree_matched", {}).get("auroc")
                                           for k in res["eval"]["uniform"]}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--species", default="human")
    ap.add_argument("--modes", nargs="+", default=["full", "q10"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 8])
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    assert ppi_variant() != "published", "run with RECIPE_PPI=string_v2 (or another small-graph variant)"
    H.CFG[a.species]["ppi"] = str(ppi_path(a.species))  # Module B input graph is passed explicitly; kept for provenance
    for mode in a.modes:
        for seed in a.seeds:
            run(a.species, mode, seed, torch.device(a.device))


if __name__ == "__main__":
    main()
