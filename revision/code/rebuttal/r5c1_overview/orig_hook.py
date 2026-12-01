"""T18 (30 Nov, user: letter frozen-model figures S27/S33 on the original network). Imported before an unchanged zero-shot evaluation script runs:
(1) scipy.sparse.load_npz of the STRING v2 graphs (human_string12_v2.npz / mouse_string12_v2.npz, 7,132 / 7,594 nodes) returns the ORIGINAL
    published network (ppi_ebi_string_ppi3ensp_lr_IntAct_corummatrix4p_p.csv / msppi_matrixppiebilr2BIOGRID_corum_uniport.csv; same node order as
    RECIPE/data/bulk/<species>_reference.csv, checked 30 Nov); shape asserted;
(2) torch.load of the STRING v2 held-out-protein checkpoints (fig3_ppi_swap_pausefix/ppi9606v2/model_seed{s}.pth, ppi_small_pausefix/c18_unknown/
    mouse_ppi10090v2/model_seed{s}.pth) returns the original-network checkpoint: ORIG_MODE=single -> the Figure 3 models (human: published
    checkpoint seed 15; mouse: retrained seed 32) for every s; ORIG_MODE=ensemble -> moduleA_retrain_orig/<species>/seed{s}/model.pth (same s).
Every redirect is logged once. Usage: set ORIG_MODE, then `import orig_hook` before the script."""
import os, re
import numpy as np, pandas as pd, scipy.sparse as sp, torch

MODE = os.environ.get("ORIG_MODE", "single"); assert MODE in ("single", "ensemble"), MODE
D = "/scratch/luyingsu/recipe/from_A_rebuttal_final/my_project/data"
NET = {"human": f"{D}/ppi_ebi_string_ppi3ensp_lr_IntAct_corummatrix4p_p.csv", "mouse": f"{D}/msppi_matrixppiebilr2BIOGRID_corum_uniport.csv"}
NPZ = {"human": re.compile(r"human_string12_v2\.npz$"), "mouse": re.compile(r"mouse_string12_v2\.npz$")}
CK = {"human": re.compile(r"fig3_ppi_swap_pausefix/ppi9606v2/model_seed(\d+)\.pth$"), "mouse": re.compile(r"ppi_small_pausefix/c18_unknown/mouse_ppi10090v2/model_seed(\d+)\.pth$")}
A = "/scratch/luyingsu/recipe/revision/server_b/results/v2_reruns/pausefix/moduleA_retrain_orig"
SINGLE = {"human": "/scratch/luyingsu/recipe/from_A_rebuttal_final/my_project/model/241103预测未知cpmlog1p均一化e_200best_models15.pth",
          "mouse": f"{A}/mouse/seed32/model.pth"}
N = {"human": 7132, "mouse": 7594}
_seen, _cache = set(), {}
_load_npz, _torch_load = sp.load_npz, torch.load


def _log(a, b):
    if a not in _seen: print(f"[orig_hook] {a} -> {b}", flush=True); _seen.add(a)


def load_npz(f, *a, **k):
    s = str(f)
    for spc, p in NPZ.items():
        if p.search(s):
            if spc not in _cache:
                m = sp.csr_matrix(pd.read_csv(NET[spc], dtype=np.float32, engine="c").to_numpy()); assert m.shape == (N[spc], N[spc]), m.shape
                _cache[spc] = m
            _log(s, NET[spc]); return _cache[spc].copy()
    return _load_npz(f, *a, **k)


def load(f, *a, **k):
    s = str(f)
    for spc, p in CK.items():
        m = p.search(s)
        if m:
            new = SINGLE[spc] if MODE == "single" else f"{A}/{spc}/seed{m.group(1)}/model.pth"
            _log(s, new); return _torch_load(new, *a, **k)
    return _torch_load(f, *a, **k)


sp.load_npz = load_npz; torch.load = load
print(f"[orig_hook] active, mode={MODE}", flush=True)
