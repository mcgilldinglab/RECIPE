# T18 copy (9 Nov, user): Module A retrain with the published pausing columns (mouse KD = C18-KD), output moduleA_retrain_orig; for seeds without a published checkpoint (mouse 7).
# T18 copy (8 Nov, user): Module A (Fig. 3, reference design) on the old unknown PPI with RECIPE_PAUSE=recomputed_nckd; output results/v2_reruns/pausefix/moduleA_oldppi_nckd/<sp>/seed<s>. Otherwise identical to run_missingness.py.
"""R1C2 (also R5C1, R2C4): abundance-dependent (non-random) proteomic missingness.

Designs (test proteins are never used for training or early stopping):
  mnar      - hold out the lowest-abundance q% of MS-measured proteins (mean log2 MS over 6 replicates)
  mnar_soft - abundance-dependent but probabilistic: P(missing) = logistic((t_q - a) / s), t_q = q-quantile of
              abundance a, s = 0.25 * SD(a); exactly q% sampled without replacement (left-censoring with noise)
  mcar      - hold out a random q% (same size) = the existing random-masking benchmark
  reference - the original notebook split (random 8.33% test, 16.7% val), anchor to the published pipeline
For mnar/mnar_soft/mcar the remaining proteins are split train:val = 75:16.7, as in the notebooks.
The model is trained on NC (rNC2 -> NC3) and evaluated on the held-out proteins in NC and KD (rKD2 -> KD3).

Baselines on the same held-out proteins: raw Ribo-seq (log2 median-normalized) and a linear
Ribo-seq -> protein calibration fitted on the training proteins.
Besides regression metrics, AUROC asks whether held-out proteins are ranked as low-abundance among ALL proteins
(score = -prediction; positives = held-out proteins). Pearson inside the hard lowest-q set is range-restricted.
"""
import argparse
import os
os.environ["RECIPE_PPI"] = "published"; os.environ["RECIPE_PAUSE"] = "original_mousekd"  # T18: old unknown PPI, relabelled human pausing
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.recipe_bulk_core import (  # noqa: E402
    TRAIN_FRAC, VAL_FRAC, load_species, notebook_split, predict, regression_metrics, train_model,
)

OUT_ROOT = Path("/scratch/luyingsu/recipe/revision/server_b/results/v2_reruns/base/abundance_missingness_20261020/runs")


def lowest_abundance(ms_abundance: np.ndarray, frac: float) -> np.ndarray:
    n_test = int(round(frac * ms_abundance.size))
    return np.sort(np.argsort(ms_abundance, kind="stable")[:n_test])


def make_split(design: str, frac: float, ms_abundance: np.ndarray, seed: int):
    n = ms_abundance.size
    if design == "reference":
        return notebook_split(n, seed)
    rng = np.random.default_rng(seed)
    if design == "mnar":
        test_idx = lowest_abundance(ms_abundance, frac)
    elif design == "mnar_soft":
        a = ms_abundance
        weights = 1.0 / (1.0 + np.exp((a - np.quantile(a, frac)) / (0.25 * a.std())))
        test_idx = np.sort(rng.choice(n, size=int(round(frac * n)), replace=False, p=weights / weights.sum()))
    elif design == "mcar":
        test_idx = np.sort(rng.choice(n, size=int(round(frac * n)), replace=False))
    else:
        raise ValueError(design)
    rest = rng.permutation(np.setdiff1d(np.arange(n), test_idx))
    n_val = int(round(len(rest) * VAL_FRAC / (TRAIN_FRAC + VAL_FRAC)))
    return np.sort(rest[n_val:]), np.sort(rest[:n_val]), test_idx


def run_one(sd, design: str, frac: float, seed: int, device: torch.device, skip_existing: bool):
    tag = "reference" if design == "reference" else f"{design}_q{int(round(frac * 100)):02d}"
    out_dir = (OUT_ROOT / sd.spec.name / tag / f"seed{seed}") if design != "reference" else (
        Path("/scratch/luyingsu/recipe/revision/server_b/results/v2_reruns/pausefix/moduleA_retrain_orig")
        / sd.spec.name / f"seed{seed}")
    if skip_existing and (out_dir / "metrics.json").exists():
        print(f"skip {out_dir}", flush=True)
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    train_idx, val_idx, test_idx = make_split(design, frac, sd.ms_abundance, seed)
    assert not (set(test_idx) & (set(train_idx) | set(val_idx)))
    model, train_info = train_model(sd.nc, train_idx, val_idx, seed=seed, device=device, patience=sd.spec.patience)
    torch.save(model.state_dict(), out_dir / "model.pth")

    low_set = lowest_abundance(sd.ms_abundance, frac if design != "reference" else 0.15)
    x_train, y_train = sd.nc.x.view(-1).cpu().numpy()[train_idx], sd.nc.y.view(-1).cpu().numpy()[train_idx]
    slope, intercept = np.polyfit(x_train, y_train, 1)

    split = np.full(len(sd.df), "train", dtype=object)
    split[val_idx], split[test_idx] = "val", "test"
    pred_df = pd.DataFrame({"transcript_id": sd.df["transcript_id"], "split": split,
                            "ms_abundance_mean": sd.ms_abundance, "in_lowest_q": np.isin(np.arange(len(sd.df)), low_set)})
    metrics = {"species": sd.spec.name, "design": design, "frac": frac, "seed": seed,
               "n_train": len(train_idx), "n_val": len(val_idx), "n_test": len(test_idx),
               "test_ms_abundance_max": float(sd.ms_abundance[test_idx].max()),
               "linear_fit": {"slope": float(slope), "intercept": float(intercept)}, **train_info, "eval": {}}

    for cond, data in (("NC", sd.nc), ("KD", sd.kd)):
        y = data.y.view(-1).cpu().numpy()
        x = data.x.view(-1).cpu().numpy()
        preds = {"recipe": predict(model, data, device), "ribo_raw": x, "linear": slope * x + intercept}
        pred_df[f"y_true_{cond}"] = y
        for name, p in preds.items():
            pred_df[f"{name}_{cond}"] = p
        subsets = {"test": test_idx}
        if design == "mcar":  # random test proteins that are also in the lowest-q abundance set
            subsets["test_lowq"] = np.intersect1d(test_idx, low_set)
        metrics["eval"][cond] = {s: {name: regression_metrics(y[idx], p[idx]) for name, p in preds.items()}
                                 for s, idx in subsets.items()}
        is_test = np.isin(np.arange(len(y)), test_idx)
        for name, p in preds.items():
            metrics["eval"][cond]["test"][name]["auroc_low"] = float(roc_auc_score(is_test, -p))
        metrics["eval"][cond]["test"]["truth_auroc_low"] = float(roc_auc_score(is_test, -y))

    pred_df.to_csv(out_dir / "predictions.csv", index=False)
    metrics["runtime_s"] = round(time.time() - t0, 1)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    r = metrics["eval"]["KD"]["test"]
    print(f"{sd.spec.name} {tag} seed{seed}: KD test n={r['recipe']['n']} RECIPE r={r['recipe']['pearson']:.3f} "
          f"MAE={r['recipe']['mae']:.3f} AUROC={r['recipe']['auroc_low']:.3f} | linear r={r['linear']['pearson']:.3f} MAE={r['linear']['mae']:.3f} AUROC={r['linear']['auroc_low']:.3f} "
          f"| epoch {train_info['best_epoch']} ({metrics['runtime_s']}s)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--species", nargs="+", default=["human", "mouse"])
    parser.add_argument("--designs", nargs="+", default=["reference", "mnar"])
    parser.add_argument("--fractions", nargs="+", type=float, default=[0.05, 0.10, 0.15])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 8, 12, 48])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-skip", action="store_true", help="re-run even if metrics.json exists")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    for species in args.species:
        sd = load_species(species)
        for design in args.designs:
            for frac in ([None] if design == "reference" else args.fractions):
                for seed in args.seeds:
                    run_one(sd, design, frac, seed, device, skip_existing=not args.no_skip)


if __name__ == "__main__":
    main()
