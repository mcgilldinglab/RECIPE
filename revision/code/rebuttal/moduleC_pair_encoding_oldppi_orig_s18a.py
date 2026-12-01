# T18 copy (10 Nov, user: S18a as box plots on the current models): output rebuttal_v8/result/S18a_withheld_runs; otherwise identical to moduleC_pair_encoding_oldppi_orig.py.
# T18 copy (8 Nov, user): published pausing columns, mouse KD = C18-KD (RECIPE_PAUSE=original_mousekd); output results/ppi_pair_encoding_oldppi_orig. Otherwise identical to moduleC_pair_encoding_oldppi.py.
"""T18 copy (7 Nov, user: unify on the published unknown PPI; Figure 5 with the add encoder): moduleC_pair_encoding.py with
RECIPE_PPI=published, encoders from env ENCS (default "add"), output results/ppi_pair_encoding_oldppi/. Human held-out database sets
are empty for this network (none built for it).
T12 (R3C7, 30 Oct): symmetric pair encodings for the Module C edge classifier. Copy of fig5_moduleC.py (T7) with these changes only:
  * EncMLP(enc): the classifier input is built from (z_i, z_j) by one of four encoders - concat [z_i ; z_j] (= H.MLP, trained on both
    orders and scored as the average of both orders), add z_i + z_j, hadamard z_i * z_j, add_hadamard [z_i + z_j ; z_i * z_j];
    otherwise the same MLP (Linear(dim, 32) - ReLU - Linear(32, 1) - Sigmoid), optimiser, epochs, batch, clean uniform negatives, seeds;
  * per seed Module B is trained once and the four classifiers are trained on the same z; every encoder is evaluated with a copy of the
    same rng state, so the evaluation negatives are identical across encoders (and for concat identical to T7 / r11);
  * modes full, q05, q10, q25 (the r11 withholding); output results/ppi_pair_encoding_20261030/<enc>/<species>/<mode>/ with the T7 files
    plus seed<s>_classifier.pt (state dict), and z/<species>/<mode>/seed<s>_z.npy (+ seed<s>_z.json, Module B info) once per seed;
  * concat only: fraction of input edges with |C(z_i, z_j) - C(z_j, z_i)| > 0.1 (diagnostic, json key "order_dependence").
Usage: moduleC_pair_encoding.py SPECIES MODE(q05|q10|q25|full) SEED [SEED ...]

T7 / Figure 5 on our PPI network (28 Oct): copy of r11_withheld_edges.py (unchanged), mode 'full' with the uniform classifier only
(the r11 'full' runs cited in the letter), seeds as given. In addition it writes per seed seed<s>_input_edge_scores.npy (symmetric score
s(i,j) = [C(h_i,h_j) + C(h_j,h_i)]/2 for every input edge i < j, row order = H.undirected(edge_index)), seed<s>_input_edges.npy (those
pairs) and seed<s>_new_pairs.csv (every non-input pair with s > 0.99). Output: results/fig5_moduleC_v2/<species>/.

Figure R11 (R2C9) redone: recovery of interactions withheld BEFORE training, STRING v2 network.
Fixes relative to A's ppi_module_v2.py (q10 mode):
  * withholding is done per STRING protein pair, not per node pair: nodes with identical STRING neighbour sets (isoforms mapped to the
    same STRING protein; human 290 nodes / 143 groups, mouse 285 / 137) form one group, and all node pairs of a withheld group pair are
    removed together - otherwise a sibling isoform pair stays in training and leaks the answer;
  * withheld pairs are removed from every training input: the Module B message-passing graph, the classifier positives, AND the classifier
    negatives (training negatives are resampled until they are not a known STRING edge);
  * fractions 5 / 10 / 25% and seeds 0 / 1 / 8 / 12 / 48, as in the R1C1 perturbation series.
Module B (node embeddings) and the edge classifier are A's implementation (heldout_ppi_recovery.py, unchanged hyper-parameters).
Evaluation: one representative node pair per withheld protein pair (random subsample of <= 20,000), ten negatives per positive drawn
uniformly (primary, Figure R11) or degree-matched (Reviewer #3 Major Comment #7), negatives never a STRING v2 or independent-database
pair; AUROC, AUPRC and the AUPRC of a random classifier. Independent databases (pairs absent from STRING v2) are scored in the same runs.
Mode 'full' (no withholding) scores every non-STRING pair and saves the top-ranked candidates for the case examples.
Pausing input: RECIPE_PAUSE=recomputed (code/pause_recomputed.py).
Usage: r11_withheld_edges.py SPECIES MODE(q05|q10|q25|full) SEED [SEED ...]"""
import copy, json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score

os.environ["RECIPE_PPI"] = "published"  # T18: old unknown PPI
os.environ.setdefault("RECIPE_PAUSE", "recomputed")  # corrected pausing input, used by all modules since 26 Oct
V = Path("/scratch/luyingsu/recipe/revision/server_b/code/v2_reruns")
for p in (V, V / "heldout_ppi_recovery_20261021", V / "ppi_module_v2_20261023"):
    sys.path.insert(0, str(p))
import heldout_ppi_recovery as H  # noqa: E402
import ppi_module_v2 as PM  # noqa: E402  (external sets, all-pair scoring, co-expression)
from common.recipe_bulk_core import load_edge_index, load_species, ppi_path, ppi_variant  # noqa: E402

OUT = Path("/scratch/luyingsu/recipe/revision/server_b/deliverables_round2/rebuttal_v8/result/S18a_withheld_runs")  # T18 10 Nov: S18a withheld recovery, current models
species, mode, seeds = sys.argv[1], sys.argv[2], [int(s) for s in sys.argv[3:]]
assert mode in ("full", "q05", "q10", "q25")
ENCS = tuple(os.environ.get("ENCS", "add").split(","))  # T18: add only (user)
assert ppi_variant() == "published" and os.environ["RECIPE_PAUSE"] == "original_mousekd"
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class EncMLP(nn.Module):
    """H.MLP with the input built from (z_i, z_j) by encoder enc; concat is H.MLP exactly (same layer names, state dicts interchangeable)"""
    DIM = {"concat": 64, "add": 32, "hadamard": 32, "add_hadamard": 64}

    def __init__(self, enc):
        super().__init__()
        self.enc = enc
        self.mlp = nn.Sequential(nn.Linear(self.DIM[enc], 32), nn.ReLU(), nn.Linear(32, 1), nn.Sigmoid())

    def encode(self, x1, x2):
        if self.enc == "concat":
            return torch.cat((x1, x2), dim=-1)
        if self.enc == "add":
            return x1 + x2
        if self.enc == "hadamard":
            return x1 * x2
        return torch.cat((x1 + x2, x1 * x2), dim=-1)

    def forward(self, x1, x2):
        return self.mlp(self.encode(x1, x2)).squeeze(-1)


def protein_groups(full, n):
    """group id per node: nodes with the same non-empty neighbour set share a group (isoforms of one STRING protein)"""
    nb = [[] for _ in range(n)]
    for i, j in full:
        nb[i].append(j); nb[j].append(i)
    key = {}
    return np.array([key.setdefault(tuple(sorted(nb[i])) if nb[i] else ("isolated", i), len(key)) for i in range(n)])


def train_classifier_clean(z, pos_pairs, n, scheme, seed, known_codes, enc, epochs=30, batch=8192):
    """A's H.train_classifier, except that training negatives are never a known STRING pair (incl. withheld ones); classifier EncMLP(enc)"""
    H.set_seed(seed); rng = np.random.default_rng(seed)
    pos = H.both(pos_pairs).t().to(dev)
    pos = torch.cat([pos, torch.arange(n, device=dev).repeat(2, 1).t()], 0)  # self loops were positives in the notebook
    deg = np.bincount(pos_pairs.ravel(), minlength=n).astype(float) + 1.0; prob = deg / deg.sum()
    mlp = EncMLP(enc).to(dev); opt = torch.optim.Adam(mlp.parameters(), lr=1e-3); bce = nn.BCELoss()

    def draw(m):
        out = np.empty((0, 2), np.int64)
        while len(out) < m:
            k = 2 * (m - len(out))
            c = rng.integers(0, n, (k, 2)) if scheme == "uniform" else np.stack([rng.choice(n, k, p=prob), rng.choice(n, k, p=prob)], 1)
            a, b = c.min(1), c.max(1); code = a * n + b
            pos_ = np.minimum(np.searchsorted(known_codes, code), len(known_codes) - 1)
            ok = (a != b) & (known_codes[pos_] != code)  # known_codes is sorted: O(log m) lookup per pair
            out = np.vstack([out, c[ok]])
        return torch.as_tensor(out[:m], device=dev)
    for _ in range(epochs):
        perm = torch.randperm(len(pos), device=dev)
        for k in range(0, len(pos), batch):
            p = pos[perm[k:k + batch]]; m = len(p); neg = draw(m)
            x1 = torch.cat([z[p[:, 0]], z[neg[:, 0]]]); x2 = torch.cat([z[p[:, 1]], z[neg[:, 1]]])
            y = torch.cat([torch.ones(m, device=dev), torch.zeros(m, device=dev)])
            opt.zero_grad(); bce(mlp(x1, x2), y).backward(); opt.step()
    return mlp.eval()


def score_vs_negatives(mlp, z, pos, deg, known, n, rng):
    sp_ = H.sym_score(mlp, z, pos, dev); out = {"n_pos": int(len(pos))}
    for kind in ("uniform", "degree_matched"):
        neg = H.uniform_negatives(10 * len(pos), known, n, rng) if kind == "uniform" else H.matched_negatives(pos, deg, known, n, 10, rng)
        sn = H.sym_score(mlp, z, neg, dev); y = np.r_[np.ones(len(sp_)), np.zeros(len(sn))]; s = np.r_[sp_, sn]
        out[kind] = {"auroc": float(roc_auc_score(y, s)), "auprc": float(average_precision_score(y, s)), "auprc_random": float(y.mean())}
    return out


def order_dependence(mlp, z, pairs):
    """|C(z_i, z_j) - C(z_j, z_i)| over the given pairs (diagnostic for concat)"""
    p = torch.as_tensor(np.asarray(pairs), device=dev)
    with torch.no_grad():
        d = (mlp(z[p[:, 0]], z[p[:, 1]]) - mlp(z[p[:, 1]], z[p[:, 0]])).abs().cpu().numpy()
    return {"pairs": "input edges i < j (STRING v2 minus withheld)", "n": int(len(d)), "frac_absdiff_gt_0.1": float((d > 0.1).mean()),
            "mean_absdiff": float(d.mean()), "median_absdiff": float(np.median(d)), "max_absdiff": float(d.max())}


sd = load_species(species); n = len(sd.df)
full = H.undirected(load_edge_index(ppi_path(species)))
grp = protein_groups(full, n)
gpair = np.sort(np.stack([grp[full[:, 0]], grp[full[:, 1]]], 1), 1)
ugp, inv = np.unique(gpair, axis=0, return_inverse=True); inv = inv.ravel()
ext = PM.human_external() if species == "human" else PM.mouse_external(sd, set(map(tuple, full)))
known = set(map(tuple, full)) | {tuple(p) for s in ext.values() for p in map(tuple, s)}
known_codes = np.sort(full[:, 0].astype(np.int64) * n + full[:, 1])
print(species, mode, "nodes", n, "STRING pairs", len(full), "protein pairs", len(ugp), "groups with >1 node", int((np.bincount(grp) > 1).sum()), flush=True)

for seed in seeds:
    zpath = OUT / "z" / species / mode / f"seed{seed}_z.npy"
    paths = {enc: OUT / enc / species / mode / f"seed{seed}.json" for enc in ENCS}
    todo = [enc for enc in ENCS if not paths[enc].exists()]
    for enc in ENCS:
        if enc not in todo: print("skip", paths[enc])
    if not todo:
        continue
    for p in (zpath, *paths.values()):
        p.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time(); rng = np.random.default_rng(seed)
    if mode == "full":
        held_pp = np.empty(0, int)
    else:
        q = int(mode[1:]) / 100
        held_pp = rng.permutation(len(ugp))[: int(round(q * len(ugp)))]
    hmask = np.isin(inv, held_pp)
    kept, held = full[~hmask], full[hmask]
    if zpath.exists():  # resumed run: reuse this seed's Module B embeddings so that all encoders see the same z
        z = torch.as_tensor(np.load(zpath), device=dev); binfo = json.loads(zpath.with_suffix(".json").read_text())
    else:
        z, binfo = H.train_module_b(sd, species, H.both(kept), seed, dev)
        np.save(zpath, z.cpu().numpy()); zpath.with_suffix(".json").write_text(json.dumps(binfo, indent=2))
    t_b = round(time.time() - t0, 1)
    deg = np.bincount(kept.ravel(), minlength=n)
    res0 = {"species": species, "mode": mode, "seed": seed, "ppi": str(ppi_path(species)), "n_string_pairs": int(len(full)),
            "n_protein_pairs": int(len(ugp)), "n_withheld_protein_pairs": int(len(held_pp)), "n_withheld_node_pairs": int(len(held)), **binfo,
            "z": str(zpath), "module_b_runtime_s": t_b}
    if len(held):  # one representative node pair per withheld protein pair
        first = pd.Series(np.flatnonzero(hmask)).groupby(inv[hmask]).first().to_numpy()
        reps = full[first]
        if len(reps) > 20000: reps = reps[rng.choice(len(reps), 20000, replace=False)]
    rng_eval = rng  # every encoder evaluates with a copy of this state -> identical evaluation negatives
    for enc in todo:
        path, rng, t1 = paths[enc], copy.deepcopy(rng_eval), time.time()
        res = {**res0, "encoder": enc, "classifier_input_dim": EncMLP.DIM[enc], "eval": {}}
        for scheme in ("uniform",):
            mlp = train_classifier_clean(z, kept, n, scheme, seed, known_codes, enc)
            torch.save(mlp.state_dict(), path.with_name(f"seed{seed}_classifier.pt"))
            ev = {}
            if len(held):
                ev["withheld_STRING_pairs"] = score_vs_negatives(mlp, z, reps, deg, known, n, rng)
            for name, pos in ext.items():
                if len(pos) >= 20:
                    pos = pos[rng.choice(len(pos), 20000, replace=False)] if len(pos) > 20000 else pos
                    ev[name] = score_vs_negatives(mlp, z, pos, deg, known, n, rng)
            res["eval"][f"classifier_trained_{scheme}_negatives"] = ev
            if enc == "concat":
                res["order_dependence"] = order_dependence(mlp, z, kept)
            if mode == "full" and scheme == "uniform":  # candidates for the case examples: highest-scoring pairs absent from STRING v2
                iu, s = PM.score_all_pairs(mlp, z, n, dev)
                lin = iu[0].astype(np.int64) * n + iu[1]
                new = known_codes[np.minimum(np.searchsorted(known_codes, lin), len(known_codes) - 1)] != lin
                idx = np.flatnonzero(new & (s >= 0.95))
                top = idx[np.argsort(-s[idx].astype(np.float32))][:5000]
                pd.DataFrame({"i": iu[0][top], "j": iu[1][top], "score": s[top].astype(np.float32)}).to_csv(path.with_name(f"seed{seed}_top_new_pairs.csv"), index=False)
                res["n_new_pairs_score_gt_0.99"] = int((new & (s > 0.99)).sum()); res["n_new_pairs_score_ge_0.95"] = int(len(idx))
                hi = np.flatnonzero(new & (s > 0.99))
                pd.DataFrame({"i": iu[0][hi], "j": iu[1][hi], "score": s[hi].astype(np.float32)}).to_csv(path.with_name(f"seed{seed}_new_pairs.csv"), index=False)
                es = H.sym_score(mlp, z, full, dev).astype(np.float32)  # float32 scores of the input edges (all-pair scores are float16)
                np.save(path.with_name(f"seed{seed}_input_edge_scores.npy"), es); np.save(path.with_name(f"seed{seed}_input_edges.npy"), full)
                res["n_input_edges"] = int(len(full)); res["n_input_score_ge_0.5"] = int((es >= 0.5).sum())
                del iu, s, lin, new
        res["runtime_s"] = round(time.time() - t1, 1)  # classifier + evaluation; Module B time in module_b_runtime_s
        path.write_text(json.dumps(res, indent=2))
        w = res["eval"]["classifier_trained_uniform_negatives"].get("withheld_STRING_pairs", {}).get("uniform", {})
        print(species, mode, seed, enc, "withheld", len(held_pp), "AUROC %.3f AUPRC %.3f (random %.3f)" % (w.get("auroc", np.nan), w.get("auprc", np.nan), w.get("auprc_random", np.nan)),
              "new>0.99", res.get("n_new_pairs_score_gt_0.99", "-"), "order>0.1", res.get("order_dependence", {}).get("frac_absdiff_gt_0.1", "-"),
              f"B {t_b}s C {res['runtime_s']}s", flush=True)
