"""R1C4: sensitivity of Module A to the ribosome-pausing threshold tau.

Pause features are recomputed from the per-position scores (revision/pause_tau_sweep_20261021) with ONE consistent definition for
both species: NC pause = mean of NC1 / NC2 counts above tau, KD pause = mean of KD1 / KD2 counts above tau. This also removes
the human NC / KD label swap (report 11). tau = 2.5, 3.0, 3.3, 4.0, 5.0; seeds 0 1 8 12 48; notebook split; train on NC.
Selection follows the reviewer's request: compare tau on the VALIDATION set; the test set is reported but not used to choose.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.recipe_bulk_core import load_species, log2_median, notebook_split, predict, regression_metrics, train_model  # noqa: E402

BASE = Path("/scratch/luyingsu/recipe/revision/server_b/results/v2_reruns/base")
SWEEP = BASE / "pause_tau_sweep_20261021"
OUT = Path(os.environ.get("TAU_OUT", BASE / "pause_tau_sensitivity_20261021"))  # TAU_OUT: rerun that also saves test predictions
TAUS = [2.5, 3.0, 3.3, 4.0, 5.0]


def main(species="human", device_name="cuda"):
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device(device_name)
    sd = load_species(species)
    df = sd.df
    counts = pd.read_csv(SWEEP / f"{species}_pause_counts_by_tau.csv")
    assert len(counts) == len(df)
    fc_meas = (np.column_stack([log2_median(df[[c]].values).ravel() for c in ("KD1", "KD2", "KD3")]).mean(1)
               - np.column_stack([log2_median(df[[c]].values).ravel() for c in ("NC1", "NC2", "NC3")]).mean(1))
    for tau in TAUS:
        nc, kd = sd.nc.clone(), sd.kd.clone()
        nc.pause = torch.tensor(counts[[f"NC1_tau{tau}", f"NC2_tau{tau}"]].mean(1).to_numpy(np.float32)).view(-1, 1)
        kd.pause = torch.tensor(counts[[f"KD1_tau{tau}", f"KD2_tau{tau}"]].mean(1).to_numpy(np.float32)).view(-1, 1)
        for seed in (0, 1, 8, 12, 48):
            path = OUT / species / f"tau{tau}" / f"seed{seed}.json"
            if path.exists():
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            tr, va, te = notebook_split(len(df), seed)
            model, info = train_model(nc, tr, va, seed=seed, device=device, patience=sd.spec.patience)
            p_nc, p_kd = predict(model, nc, device), predict(model, kd, device)
            y_nc, y_kd = nc.y.view(-1).cpu().numpy(), kd.y.view(-1).cpu().numpy()
            rec = {"species": species, "tau": tau, "seed": seed, **info,
                   "val": {"NC": regression_metrics(y_nc[va], p_nc[va]), "KD": regression_metrics(y_kd[va], p_kd[va]),
                           "FC_pearson": float(pearsonr(fc_meas[va], (p_kd - p_nc)[va])[0])},
                   "test": {"NC": regression_metrics(y_nc[te], p_nc[te]), "KD": regression_metrics(y_kd[te], p_kd[te]),
                            "FC_pearson": float(pearsonr(fc_meas[te], (p_kd - p_nc)[te])[0])}}
            path.write_text(json.dumps(rec, indent=2))
            for part, idx in (("val", va), ("test", te)):
                pd.DataFrame({"idx": idx, "y_KD": y_kd[idx], "p_KD": p_kd[idx], "y_NC": y_nc[idx], "p_NC": p_nc[idx]}).to_csv(
                    path.with_name(f"seed{seed}_{part}_predictions.csv"), index=False)
            print(f"{species} tau{tau} seed{seed}: val KD r={rec['val']['KD']['pearson']:.3f} | test KD r={rec['test']['KD']['pearson']:.3f} "
                  f"FC r={rec['test']['FC_pearson']:.3f}", flush=True)
    rows = []
    for p in (OUT / species).glob("tau*/seed*.json"):
        m = json.loads(p.read_text())
        for part in ("val", "test"):
            rows.append({"tau": m["tau"], "seed": m["seed"], "part": part, "NC_r": m[part]["NC"]["pearson"], "KD_r": m[part]["KD"]["pearson"],
                         "KD_mae": m[part]["KD"]["mae"], "FC_r": m[part]["FC_pearson"]})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / f"{species}_by_seed.csv", index=False)
    agg = t.groupby(["part", "tau"])[["NC_r", "KD_r", "KD_mae", "FC_r"]].agg(["mean", "std"]).round(4)
    agg.to_csv(OUT / f"{species}_summary.csv")
    print(agg.to_string())


if __name__ == "__main__":
    main(*sys.argv[1:])
