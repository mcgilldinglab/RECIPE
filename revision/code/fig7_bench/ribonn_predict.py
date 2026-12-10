"""Run the published RiboNN human multi-task models (Zenodo 17258709) on results/fig7_bench/ribonn/prediction_input.txt.
Same procedure as RiboNN's `make predict_human` (src/main.py --predict): top-5 models per test fold, averaged within fold, then the
mean over folds; written as predicted_TE_<cell type> + mean_predicted_TE. Only the prediction code is imported (no mlflow/training)."""
import os, sys
from pathlib import Path
import pandas as pd

ROOT = Path("/lustre10/scratch/luyingsu/recipe"); CODE = ROOT / "public/ribonn/code/RiboNN-1.0.0"
OUT = ROOT / "revision/server_b/results/fig7_bench/ribonn"
os.chdir(CODE); sys.path.insert(0, str(CODE))
from src.predict import predict_using_nested_cross_validation_models  # noqa: E402

run_df = pd.read_csv(CODE / "models/human/runs.csv")
W = OUT / "rundir"; W.mkdir(parents=True, exist_ok=True)  # RiboNN loads models/<run_id>/state_dict.pth relative to the cwd
if not (W / "models").exists(): (W / "models").symlink_to(CODE / "models/human")
os.chdir(W)

# Speed-up only (identical outputs): RiboNN one-hot encodes every transcript in Python for each of the 50 models it applies;
# encode once, keep the batches (0/1 values, exact in fp16) and reuse them for every model.
import time, torch  # noqa: E402
import src.data as _data  # noqa: E402
_orig = _data.RiboNNDataModule.predict_dataloader
class _B:
    def __init__(self, t): self.t = t
    def to(self, d): return self.t.to(d).float()
_cache = {}
def _cached(self):
    if id(self) not in _cache:
        t = time.time(); bs = []
        for b in _orig(self):
            assert torch.equal(b.half().float(), b); bs.append(_B(b.half()))
        _cache[id(self)] = bs; print(f"encoded {sum(len(b.t) for b in bs)} transcripts in {time.time()-t:.0f}s", flush=True)
    return _cache[id(self)]
_data.RiboNNDataModule.predict_dataloader = _cached

pred = predict_using_nested_cross_validation_models(str(OUT / "prediction_input.txt"), run_df, 5, batch_size=32,
                                                    num_workers=int(os.environ.get("SLURM_CPUS_PER_TASK", 2)))
cols = [c for c in pred.columns if c.startswith("predicted_")]
te = pred.groupby("tx_id", as_index=False)[cols].mean()
te["mean_predicted_TE"] = te[cols].mean(axis=1)
te.to_csv(OUT / "ribonn_predicted_TE.csv", index=False)
print("transcripts", len(te), "HEK293T TE summary", te["predicted_TE_HEK293T"].describe().round(3).to_dict())
