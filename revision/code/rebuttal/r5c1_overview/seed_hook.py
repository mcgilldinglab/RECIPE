"""R5C1 single-seed inference (user 7 Nov): if R5C1_SEED is set, every torch.load of the frozen held-out-protein checkpoints
(human fig3_ppi_swap_pausefix/ppi9606v2/model_seed*.pth, mouse ppi_small_pausefix/c18_unknown/mouse_ppi10090v2/model_seed*.pth) is
redirected to module_A_reference_retrain/<species>/seed<R5C1_SEED>/model.pth (same architecture, graph and 7,132 / 7,594 nodes), so the
scripts' 5-model ensemble becomes that single seed. Other checkpoints (e.g. the baselines) are untouched. Each redirect is logged once."""
import os, re
import torch

SEED = os.environ.get("R5C1_SEED")
M = "/scratch/luyingsu/recipe/revision/server_b/results/v2_reruns/pausefix/model_v2_freeze_20261021/module_A_reference_retrain"
PAT = {"human": re.compile(r"fig3_ppi_swap_pausefix/ppi9606v2/model_seed\d+\.pth$"),
       "mouse": re.compile(r"ppi_small_pausefix/c18_unknown/mouse_ppi10090v2/model_seed\d+\.pth$")}
_seen = set()
if SEED is not None:
    _orig = torch.load

    def _load(f, *a, **k):
        s = str(f)
        for sp, p in PAT.items():
            if p.search(s):
                new = f"{M}/{sp}/seed{SEED}/model.pth"
                if s not in _seen: print(f"[seed_hook] {s} -> {new}", flush=True); _seen.add(s)
                return _orig(new, *a, **k)
        return _orig(f, *a, **k)
    torch.load = _load
