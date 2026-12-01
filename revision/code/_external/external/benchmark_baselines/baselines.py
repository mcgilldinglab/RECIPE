"""Bulk-unknown baselines of the RECIPE benchmark (VanillaNN, KRR-new, XGBoost, RF, SVM), trained on the reference sample and
applied zero-shot to external Ribo-seq, like the RECIPE checkpoints.

Model classes, hyperparameters, grids and early stopping are copied from
from_A_figcode_20261030/benchmark_code/sctranslator_known_scrna_benchmark/run_bulk_unknown_{vanillann,krr,xgboost,rf,svm}.py:
  input  x = log2(rNC2 / median + 1)   (one feature: the reference Ribo-seq of each gene)
  target y = log2(NC3 / median + 1)    (reference protein)
  genes split 75 / 16.7 / 8.3 % by train_test_split (identical to recipe_bulk_core.notebook_split), best model on validation R2.
Seeds are the RECIPE checkpoint seeds (0 1 8 12 48), so every baseline seed trains on the same genes as that RECIPE seed.
Reference: human HEK293T (24077132kdncmergedf.csv), mouse C18 (24msc18allmergedDF7594.csv).
Usage: python baselines.py train human|mouse     -> models/<species>/seed<s>/..., reference_test_metrics.csv
"""
import pickle, sys
from copy import deepcopy
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.optim as optim, xgboost as xgb
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

ROOT = Path("/scratch/luyingsu/recipe"); HERE = Path(__file__).resolve().parent
REF = {"human": ROOT / "from_A_rebuttal_final/my_project/data/24077132kdncmergedf.csv",
       "mouse": ROOT / "from_A_rebuttal_final/my_project/data/24msc18allmergedDF7594.csv"}
SEEDS = (0, 1, 8, 12, 48)
METHODS = ("VanillaNN", "KRR-new", "XGBoost", "RF", "SVM")
torch.set_num_threads(1)


def log2_median_scale(v):
    v = np.asarray(v, dtype=np.float64); d = float(np.median(v))
    return np.log2(v / (1.0 if np.isclose(d, 0.0) else d) + 1.0)


class VanillaNN(nn.Module):
    def __init__(self):
        super().__init__(); self.model = nn.Sequential(nn.Linear(1, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x):
        return self.model(x)


class KRRNew:
    def __init__(self, gamma=5.0, alpha=1e-3):
        self.gamma, self.alpha = gamma, alpha

    def _k(self, a, b):
        return np.exp(-self.gamma * (np.sum(a ** 2, 1)[:, None] + np.sum(b ** 2, 1)[None, :] - 2.0 * a @ b.T))

    def fit(self, x, y):
        self.x_train = np.asarray(x, np.float64); k = self._k(self.x_train, self.x_train)
        self.dual_coef_ = np.linalg.solve(k + self.alpha * np.eye(len(k)), np.asarray(y, np.float64)); return self

    def predict(self, x):
        return self._k(np.asarray(x, np.float64), self.x_train) @ self.dual_coef_


def train_seed(x, y, seed):
    tr, tmp = train_test_split(np.arange(len(x)), test_size=0.25, random_state=seed)
    va, te = train_test_split(tmp, test_size=1 / 3, random_state=seed)
    xt, yt, xv, yv = x[tr], y[tr], x[va], y[va]
    m = {}
    # VanillaNN: Adam lr 1e-4, full batch, up to 40000 epochs, patience 300 on val R2
    torch.manual_seed(seed); np.random.seed(seed)
    net, opt, lf = VanillaNN(), None, nn.MSELoss(); opt = optim.Adam(net.parameters(), lr=1e-4)
    X, Y, XV = (torch.tensor(a, dtype=torch.float32) for a in (xt, yt.reshape(-1, 1), xv))
    best, state, pat = -np.inf, deepcopy(net.state_dict()), 0
    for _ in range(40000):
        net.train(); opt.zero_grad(); loss = lf(net(X), Y); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            r2 = r2_score(yv, net(XV).view(-1).numpy())
        if r2 > best:
            best, state, pat = r2, deepcopy(net.state_dict()), 0
        else:
            pat += 1
            if pat >= 300:
                break
    net.load_state_dict(state); net.eval(); m["VanillaNN"] = net
    # KRR-new: grid gamma x alpha, best val R2
    best = -np.inf
    for g in (0.5, 1.0, 5.0, 10.0):
        for a in (1e-4, 1e-3, 1e-2):
            k = KRRNew(g, a).fit(xt, yt); r2 = r2_score(yv, k.predict(xv))
            if r2 > best:
                best, m["KRR-new"] = r2, k
    # XGBoost: lr 0.01, depth 6, one round at a time up to 3000, patience 500 on val R2
    dt, dv = xgb.DMatrix(xt, label=yt), xgb.DMatrix(xv, label=yv)
    p = {"objective": "reg:squarederror", "eval_metric": "rmse", "learning_rate": 0.01, "max_depth": 6, "seed": seed, "nthread": 1}
    bst, best, bbest, pat = None, -np.inf, None, 0
    for _ in range(3000):
        bst = xgb.train(p, dt, num_boost_round=1, xgb_model=bst, verbose_eval=False); r2 = r2_score(yv, bst.predict(dv))
        if r2 > best:
            best, bbest, pat = r2, bst.copy(), 0
        else:
            pat += 1
            if pat >= 500:
                break
    m["XGBoost"] = bbest
    # RF: StandardScaler, depth 6, n_estimators 1..300 with patience 10 on val R2, refit at the best n
    sc = StandardScaler().fit(xt); best, bn, pat = -np.inf, 1, 0
    for n in range(1, 301):
        r2 = r2_score(yv, RandomForestRegressor(max_depth=6, n_estimators=n, random_state=seed).fit(sc.transform(xt), yt).predict(sc.transform(xv)))
        if r2 > best:
            best, bn, pat = r2, n, 0
        else:
            pat += 1
            if pat >= 10:
                break
    m["RF"] = (sc, RandomForestRegressor(max_depth=6, n_estimators=bn, random_state=seed).fit(sc.transform(xt), yt))
    # SVM: StandardScaler on x and y, RBF SVR, grid C x epsilon, best val R2 (scaled)
    sx, sy = StandardScaler().fit(xt), StandardScaler().fit(yt.reshape(-1, 1)); best = -np.inf
    for c in (0.1, 1.0, 10.0):
        for e in (0.01, 0.1):
            s = SVR(kernel="rbf", C=c, epsilon=e).fit(sx.transform(xt), sy.transform(yt.reshape(-1, 1)).ravel())
            r2 = r2_score(sy.transform(yv.reshape(-1, 1)).ravel(), s.predict(sx.transform(xv)))
            if r2 > best:
                best, m["SVM"] = r2, (sx, sy, s)
    return m, te


def predict_one(name, model, x):
    """x: (n, 1) log2-median Ribo-seq -> predicted log2-median protein."""
    x = np.asarray(x, np.float64).reshape(-1, 1)
    if name == "VanillaNN":
        with torch.no_grad():
            return model(torch.tensor(x, dtype=torch.float32)).view(-1).numpy().astype(np.float64)
    if name == "KRR-new":
        return model.predict(x)
    if name == "XGBoost":
        return model.predict(xgb.DMatrix(x)).astype(np.float64)
    if name == "RF":
        sc, rf = model; return rf.predict(sc.transform(x))
    sx, sy, s = model; return sy.inverse_transform(s.predict(sx.transform(x)).reshape(-1, 1)).ravel()


def load_seed_models(species, seed):
    """{method: fitted model} of one seed"""
    class _U(pickle.Unpickler):  # models were pickled from `python baselines.py train`, i.e. with classes under __main__
        def find_class(self, module, name):
            return globals()[name] if module == "__main__" else super().find_class(module, name)
    with open(HERE / f"models/{species}/seed{seed}.pkl", "rb") as f:
        return _U(f).load()


def load_predictors(species):
    """{method: f(xl) -> mean prediction over the 5 seeds}; xl = node-level log2-median Ribo-seq."""
    ms = {s: load_seed_models(species, s) for s in SEEDS}
    return {name: (lambda xl, name=name: np.mean([predict_one(name, ms[s][name], xl) for s in SEEDS], 0)) for name in METHODS}


if __name__ == "__main__" and sys.argv[1] == "train":
    sp = sys.argv[2]; d = pd.read_csv(REF[sp])
    x = log2_median_scale(d[["rNC2"]].to_numpy()).astype(np.float32); y = log2_median_scale(d["NC3"].to_numpy()).astype(np.float32)
    (HERE / f"models/{sp}").mkdir(parents=True, exist_ok=True); rows = []
    for s in SEEDS:
        m, te = train_seed(x, y, s)
        pickle.dump(m, open(HERE / f"models/{sp}/seed{s}.pkl", "wb"))
        for name in METHODS:
            pr = predict_one(name, m[name], x[te])
            rows.append({"species": sp, "seed": s, "method": name, "n_test": len(te), "R2": r2_score(y[te], pr),
                         "pearson": pearsonr(y[te], pr)[0], "spearman": spearmanr(y[te], pr)[0]})
        rows.append({"species": sp, "seed": s, "method": "RiboSeq(identity)", "n_test": len(te), "R2": r2_score(y[te], x[te, 0]),
                     "pearson": pearsonr(y[te], x[te, 0])[0], "spearman": spearmanr(y[te], x[te, 0])[0]})
        print(sp, s, "done", flush=True)
    r = pd.DataFrame(rows); r.to_csv(HERE / f"models/{sp}/reference_test_metrics.csv", index=False)
    print(r.groupby("method")[["R2", "pearson", "spearman"]].mean().round(4).to_string())
