# T18 copy (27 Nov, user): self loops exactly as the notebook (2411预测已知标准化ms 早停seed.ipynb c0/c1: add_self_loops on the published
# matrix WITHOUT removing the self loops it already contains; mouse: 239 nodes then have two). Mouse Fig. 2 seed 5 (published seed),
# RECIPE_PAUSE=original_mousekd, so the only intended difference from the notebook is the mouse KD pausing column. Default OUT_NAME
# moduleB_oldppi_full_orig_nbsl. Otherwise identical to moduleB_full_oldppi.py.
"""Module B (Fig. 2, known proteins) retrained on the STRING v2 network with the corrected pausing, with the training loop of the
author's notebooks (2411代码整合预测已知标准化 final.ipynb c4 = checkpoint 12new2; 2411预测已知标准化ms 早停seed.ipynb c0/c1; see
from_A_figcode_20261030/REPORT_figcode.md section 4). moduleB_v2.py stopped at 200 / 500 epochs, which is why it reached only KD r ~ 0.70.
- all proteins, NC graph (rNC2 -> NC3) for training, KD graph (rKD2 -> KD3) for testing; self loops added;
- full-graph Adam(lr 0.07), MSE, at most 20000 epochs;
- each epoch: train-mode forward, loss, backward, step; train R^2 from that train-mode output (before the step, as in the notebook);
  whenever train R^2 improves, keep the weights after the step (the notebook saves state_dict there) and reset the patience counter;
  stop after PATIENCE epochs without improvement (human seed 12: 450 = 12new2 used in Fig. 2; otherwise 500 as in 8new and the mouse runs).
Seeds: human 12 (Fig. 2) + 0, 5, 8; mouse 5 (Fig. 2) + 8, 12. Usage: moduleB_v2_full.py [species ...]
Output: results/v2_reruns/pausefix/moduleB_v2_full/<species>/seed<s>/{model.pth, metrics.json, train_log.csv}.
T18 copy (7 Nov, user: unify every model on the published "unknown" PPI): identical loop, RECIPE_PPI=published (human
ppi_ebi_string_ppi3ensp_lr_IntAct_corummatrix4p_p.csv, mouse msppi_matrixppiebilr2BIOGRID_corum_uniport.csv; as published: directed,
with the self loops it contains). Module B adds one self loop per node: existing self loops are removed first, so every node has exactly
one (as in the STRING runs). Usage: moduleB_full_oldppi.py [SPECIES SEED ...] (default Fig. 2 seeds: human 12, mouse 5); env OUT_NAME = output folder name. Output: results/v2_reruns/pausefix/moduleB_oldppi_full/."""
import json, os, sys
from copy import deepcopy
from pathlib import Path
import numpy as np, torch
from torch import nn, optim
from sklearn.metrics import r2_score
from torch_geometric.utils import add_self_loops, remove_self_loops

os.environ["RECIPE_PPI"] = "published"  # T18: old unknown PPI
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common.recipe_bulk_core import DATA_DIR, NeuralGraph, load_edge_index, load_species, ppi_path, predict, regression_metrics, set_seed  # noqa: E402

OUT = Path("/scratch/luyingsu/recipe/revision/server_b/results/v2_reruns/pausefix/" + os.environ.get("OUT_NAME", "moduleB_oldppi_full_orig_nbsl"))
import common.recipe_bulk_core as _core; _core.CACHE_DIR = OUT / "cache"
CFG = {"human": ("all_sequence_outputsnew7132.npy", [12]), "mouse": ("all_sequence_outputsnewms7594.npy", [5])}
MAX_EPOCHS, LR = 20000, 7e-2
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SP_ARG, SEEDS_ARG = (sys.argv[1], [int(x) for x in sys.argv[2:]]) if len(sys.argv) > 2 else (None, None)  # T18: species + seeds
for sp in ([SP_ARG] if SP_ARG else (sys.argv[1:] or list(CFG))):
    assert _core.ppi_variant() == "published"
    seqf, seeds = CFG[sp]
    seeds = SEEDS_ARG or seeds
    sd = load_species(sp)
    seq = torch.tensor(np.load(DATA_DIR / seqf), dtype=torch.float32)
    ei, _ = add_self_loops(load_edge_index(ppi_path(sp)))  # notebook: existing self loops kept
    print(sp, 'PPI', ppi_path(sp), 'edges incl. self loops', ei.shape[1], flush=True)
    nc, kd = sd.nc.clone(), sd.kd.clone()
    nc.seq = kd.seq = seq; nc.edge_index = kd.edge_index = ei
    for s in seeds:
        out = OUT / sp / f"seed{s}"
        if (out / "metrics.json").exists():
            print(sp, s, "exists, skipped", flush=True); continue
        out.mkdir(parents=True, exist_ok=True)
        patience = 450 if (sp, s) == ("human", 12) else 500
        set_seed(s)
        model = NeuralGraph().to(dev); opt = optim.Adam(model.parameters(), lr=LR); crit = nn.MSELoss()
        tr, te = nc.to(dev), kd.to(dev); y_tr = tr.y.view(-1).cpu().numpy(); y_te = te.y.view(-1).cpu().numpy()
        best, best_state, best_epoch, best_test_r2, counter, log = -np.inf, None, 0, np.nan, 0, []
        for epoch in range(1, MAX_EPOCHS + 1):
            model.train(); opt.zero_grad()
            o, _ = model(tr)
            loss = crit(o.view(-1), tr.y.view(-1)); loss.backward(); opt.step()
            train_r2 = r2_score(y_tr, o.detach().view(-1).cpu().numpy())
            if train_r2 > best:
                best, best_state, best_epoch, counter = train_r2, deepcopy(model.state_dict()), epoch, 0
                best_test_r2 = r2_score(y_te, predict(model, te, dev))
            else:
                counter += 1
                if counter >= patience:
                    break
            if epoch % 100 == 0:
                log.append((epoch, float(loss), train_r2, best, best_epoch, best_test_r2))
                print(f"{sp} seed{s} epoch {epoch} loss {float(loss):.4f} train_r2 {train_r2:.4f} best {best:.4f}@{best_epoch} KD_r2 {best_test_r2:.4f}", flush=True)
        model.load_state_dict(best_state)
        torch.save(model.state_dict(), out / "model.pth")
        np.savetxt(out / "train_log.csv", np.array(log), delimiter=",", header="epoch,loss,train_r2,best_train_r2,best_epoch,KD_r2_at_best", comments="")
        r = {"species": sp, "seed": s, "ppi": str(ppi_path(sp)), "pause": os.environ.get("RECIPE_PAUSE", ""), "lr": LR,
             "max_epochs": MAX_EPOCHS, "patience": patience, "best_epoch": best_epoch, "stopped_epoch": epoch,
             "best_train_r2_trainmode": float(best), "KD_r2_at_best": float(best_test_r2),
             "NC_all": regression_metrics(y_tr, predict(model, nc, dev)), "KD_all": regression_metrics(y_te, predict(model, kd, dev))}
        (out / "metrics.json").write_text(json.dumps(r, indent=2))
        print(sp, s, "KD r (all proteins) = %.4f, R2 = %.4f, best epoch %d, stopped %d" % (r["KD_all"]["pearson"], r["KD_all"]["r2"], best_epoch, epoch), flush=True)
