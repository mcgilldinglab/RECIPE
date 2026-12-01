# T18 copy (30 Nov, user: letter figures on the original network): RECIPE_PPI=published, RECIPE_PAUSE=original_mousekd, output
# results/v2_reruns/pausefix/ppi_robustness_oldppi_orig, extra kind 'none' (unperturbed graph, same script). Otherwise identical to run_ppi_robustness.py.
"""R1C1 (also R5C5, R3C6): sensitivity of Module A to PPI quality.

Perturbations of the Fig. 3 PPI graph (undirected pairs; both directions changed together):
  remove_q   - delete q% of existing edges at random
  add_q      - add random edges between unconnected pairs, q% of the edge count
  no_ppi     - empty graph (message passing only over nothing; anchor for 'PPI helps')
  degree_rand- degree-preserving randomization (double-edge swaps), keeps node degrees, destroys biology
  add_db_q   - add q% of the edge count as REAL pairs from independent databases absent from the network
               (deduplicated union of human_external() / mouse_external(); all of them if the union is smaller)
  add_db_all - add the whole union; add_rand_dball = the same number of random edges (matched control)
  add_db_CORUM / add_db_BioPlex / add_db_BioGRIDHuRI - all pairs of one database (human BioGRID+HuRI, ENSP-mapped)
  ch_<v> / chrand_<v> (T9, 28 Oct) - STRING evidence-channel ablation: remove the pairs listed in channels_20261029/<species>_remove_<v>.npy
               (v = coexp_only: co-expression-only pairs, text_only: text-mining-only pairs, exp_db: pairs without experimental or
               database evidence; built by code/ppi_small/build_channel_variants_v2.py) / remove the same number of random pairs
Same split / training / evaluation as the reference runs (notebook split, train on NC, evaluate the independent test
set on NC and KD). The perturbation is drawn with its own seed so it differs across training seeds.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.recipe_bulk_core import load_species, notebook_split, predict, regression_metrics, train_model  # noqa: E402

OUT = Path("/scratch/luyingsu/recipe/revision/server_b/results/v2_reruns/pausefix/ppi_robustness_oldppi_orig/runs")


def undirected_pairs(edge_index: torch.Tensor) -> np.ndarray:
    e = edge_index.numpy()
    e = e[:, e[0] != e[1]]
    return np.unique(np.sort(e, axis=0), axis=1).T  # (m, 2), i < j


def to_edge_index(pairs: np.ndarray, n: int) -> torch.Tensor:
    if len(pairs) == 0:
        return torch.zeros(2, 0, dtype=torch.long)
    both = np.concatenate([pairs, pairs[:, ::-1]], 0).T
    return torch.as_tensor(np.ascontiguousarray(both), dtype=torch.long)


CH_DIR = OUT.parent / "channels_20261029"
DB_SINGLE = {"add_db_CORUM": "CORUM_complexes", "add_db_BioPlex": "BioPlex_293T_APMS", "add_db_BioGRIDHuRI": "BioGRID_HuRI_ENSP"}


def db_sources(sd, base_pairs: np.ndarray) -> dict:
    """Independent-database pairs absent from the network, per source (node indices of load_species, i < j)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ppi_module_v2_20261023"))
    import ppi_module_v2 as P  # noqa: E402  (EXT_HUMAN depends on RECIPE_PPI, asserted in main)
    if sd.spec.name == "human":
        deg = np.bincount(base_pairs.ravel(), minlength=len(sd.df))
        ref = np.load(P.EXT_HUMAN / "training_degree.npy")
        if len(ref) != len(sd.df) or not np.array_equal(deg, ref):  # same n and node order as the graph the pairs were built on
            raise SystemExit(f"human_external() indexing does not match load_species: n {len(ref)} vs {len(sd.df)}")
        return P.human_external()
    return P.mouse_external(sd, set(map(tuple, base_pairs.tolist())))


def db_union(sets: dict, base_pairs: np.ndarray) -> np.ndarray:
    u = np.unique(np.concatenate([np.sort(v, 1) for v in sets.values()]), axis=0)
    u = u[u[:, 0] != u[:, 1]]
    existing = set(map(tuple, base_pairs.tolist()))
    assert not any(p in existing for p in map(tuple, u.tolist())), "database pairs overlap the network"
    return u


def random_new(pairs: np.ndarray, n: int, need: int, rng: np.random.Generator) -> np.ndarray:
    existing = set(map(tuple, pairs))
    new = set()
    while len(new) < need:
        a, b = rng.integers(0, n, 2 * need), rng.integers(0, n, 2 * need)
        for i, j in zip(np.minimum(a, b), np.maximum(a, b)):
            if i != j and (i, j) not in existing and (i, j) not in new:
                new.add((i, j))
                if len(new) == need:
                    break
    return np.array(sorted(new))


def perturb(pairs: np.ndarray, n: int, kind: str, q: float, rng: np.random.Generator, db: np.ndarray | None = None) -> np.ndarray:
    m = len(pairs)
    if kind == "none":  # T18 (30 Nov): unperturbed arm from the same script
        return pairs
    if kind == "remove":
        keep = rng.permutation(m)[: m - int(round(q * m))]
        return pairs[np.sort(keep)]
    if kind == "add":
        return np.concatenate([pairs, random_new(pairs, n, int(round(q * m)), rng)], 0)
    if kind == "add_db":  # q * m database pairs without replacement (all of them if the union is smaller)
        take = np.sort(rng.permutation(len(db))[: min(int(round(q * m)), len(db))])
        return np.concatenate([pairs, db[take]], 0)
    if kind == "add_db_all" or kind in DB_SINGLE:
        return np.concatenate([pairs, db], 0)
    if kind == "add_rand_dball":  # random edges, as many as the database union
        return np.concatenate([pairs, random_new(pairs, n, len(db), rng)], 0)
    if kind.startswith("ch_"):  # db = node pairs to remove (i < j)
        code, rm = pairs[:, 0].astype(np.int64) * n + pairs[:, 1], db[:, 0].astype(np.int64) * n + db[:, 1]
        assert np.isin(rm, code).all(), "removal list contains pairs outside the network"
        return pairs[~np.isin(code, rm)]
    if kind.startswith("chrand_"):  # the same number of random pairs removed
        keep = rng.permutation(m)[: m - len(db)]
        return pairs[np.sort(keep)]
    if kind == "no_ppi":
        return pairs[:0]
    if kind == "degree_rand":  # double-edge swap, 10 * m attempts
        p = pairs.copy()
        existing = set(map(tuple, p))
        for _ in range(10 * m // 1000):
            idx = rng.integers(0, m, (1000, 2))
            for x, y in idx:
                (a, b), (c, d) = p[x], p[y]
                if len({a, b, c, d}) < 4:
                    continue
                e1, e2 = (min(a, d), max(a, d)), (min(c, b), max(c, b))
                if e1 in existing or e2 in existing:
                    continue
                existing -= {(a, b), (c, d)}
                existing |= {e1, e2}
                p[x], p[y] = e1, e2
        return p
    raise ValueError(kind)


def run(sd, kind, q, seed, device, base_pairs, db=None, sources=None):
    tag = kind if q is None else f"{kind}_{int(round(q * 100)):02d}"
    out = OUT / sd.spec.name / tag / f"seed{seed}"
    if (out / "metrics.json").exists():
        print("skip", out, flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rng = np.random.default_rng(10_000 + seed)
    n = len(sd.df)
    pairs = perturb(base_pairs, n, kind, q or 0.0, rng, db)
    extra = {}
    if kind.startswith("ch_") or kind.startswith("chrand_"):
        extra["n_removed"] = int(len(base_pairs) - len(pairs))
    if kind.startswith("add_db") or kind == "add_rand_dball":
        added = pairs[len(base_pairs):]
        extra["n_added"] = int(len(added))
        if kind.startswith("add_db"):
            got = set(map(tuple, added.tolist()))
            extra["db"] = {"union_size": int(len(db)), "n_requested": None if q is None else int(round(q * len(base_pairs))),
                           "n_added": int(len(added)), "capped": q is not None and len(added) < int(round(q * len(base_pairs))),
                           "per_source": {k: int(len(got & set(map(tuple, v.tolist())))) for k, v in sources.items()}}
        np.save(out / "added_edges.npy", added.astype(np.int32))
    ei = to_edge_index(pairs, n)
    nc, kd = sd.nc.clone(), sd.kd.clone()
    nc.edge_index = kd.edge_index = ei
    tr, va, te = notebook_split(n, seed)
    model, info = train_model(nc, tr, va, seed=seed, device=device, patience=sd.spec.patience)
    m = {"species": sd.spec.name, "perturbation": kind, "q": q, "seed": seed, "n_edges_undirected": int(len(pairs)),
         "n_edges_original": int(len(base_pairs)), **extra, **info, "eval": {}}
    for cond, data in (("NC", nc), ("KD", kd)):
        y = data.y.view(-1).cpu().numpy()
        p = predict(model, data, device)
        m["eval"][cond] = {"test": regression_metrics(y[te], p[te]), "val": regression_metrics(y[va], p[va])}
        pd.DataFrame({"idx": te, f"y_{cond}": y[te], f"p_{cond}": p[te]}).to_csv(out / f"test_predictions_{cond}.csv", index=False)
    m["runtime_s"] = round(time.time() - t0, 1)
    (out / "metrics.json").write_text(json.dumps(m, indent=2))
    r = m["eval"]["KD"]["test"]
    print(f"{sd.spec.name} {tag} seed{seed}: edges {len(pairs)} KD test r={r['pearson']:.3f} MAE={r['mae']:.3f} ({m['runtime_s']}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--species", default="human")
    ap.add_argument("--kinds", nargs="+", default=["remove", "add", "no_ppi", "degree_rand"])
    ap.add_argument("--fractions", nargs="+", type=float, default=[0.05, 0.10, 0.25])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 8, 12, 48])
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    assert os.environ.get("RECIPE_PPI") == "published", os.environ.get("RECIPE_PPI")
    assert os.environ.get("RECIPE_PAUSE") == "original_mousekd", os.environ.get("RECIPE_PAUSE")
    device = torch.device(a.device)
    sd = load_species(a.species)
    base = undirected_pairs(sd.nc.edge_index)
    sources = union = None
    if any(k.startswith("add_db") or k == "add_rand_dball" for k in a.kinds):
        sources = db_sources(sd, base)
        union = db_union(sources, base)
        print(a.species, "edges", len(base), "database union", len(union), {k: len(v) for k, v in sources.items()}, flush=True)
    for kind in a.kinds:
        for q in (a.fractions if kind in ("remove", "add", "add_db") else [None]):
            if kind == "add_db" and int(round(q * len(base))) >= len(union):
                print(f"add_db_{int(round(q * 100)):02d}: needs {int(round(q * len(base)))} > union {len(union)} -> same edges as add_db_all, not run", flush=True)
                continue
            db = db_union({DB_SINGLE[kind]: sources[DB_SINGLE[kind]]}, base) if kind in DB_SINGLE else union
            if kind.startswith("ch_") or kind.startswith("chrand_"):
                db = np.load(CH_DIR / f"{a.species}_remove_{kind.split('_', 1)[1]}.npy").astype(np.int64)
            for seed in a.seeds:
                run(sd, kind, q, seed, device, base, db, sources)


if __name__ == "__main__":
    main()
