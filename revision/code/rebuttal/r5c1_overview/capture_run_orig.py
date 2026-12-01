"""T18 copy (30 Nov, user: S27/S33 on the original network): imports orig_hook (original graphs + original-network checkpoints, ORIG_MODE single/
ensemble); bench_mouse_battle env switched to RECIPE_PPI=published / original_mousekd / PPI_SET=big. Otherwise identical to capture_run.py."""
"""R5C1 per-entry P values (user 7 Nov): run an existing zero-shot evaluation script UNCHANGED except that (a) every output folder is
redirected to NEWOUT and (b) its per-sample metric function (`metrics` or `m_row`) is wrapped so that, for every across-protein
evaluation, the measured values and the RECIPE / Ribo-seq predictions on the shared genes are recorded. At exit the records are written
to NEWOUT/capture_<tag>.csv.gz (one row per unit x gene) and NEWOUT/capture_<tag>_units.csv (per unit: Pearson r of both methods and the
paired protein-level bootstrap of the Pearson r difference, B = 2,000, saved as NEWOUT/capture_<tag>_boot.npy, one row per unit).
The original scripts and their result folders are not modified (all replacements are exact-text and asserted).
Usage: capture_run.py SCRIPT NEWOUT TAG [script args...]"""
import atexit, json, os, re, sys
from pathlib import Path
import numpy as np, pandas as pd

SCRIPT, NEWOUT, TAG = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]; ARGS = sys.argv[4:]
NEWOUT.mkdir(parents=True, exist_ok=True)
src = SCRIPT.read_text()
REPL = {  # exact text -> replacement, per script (output folders only)
    "bench_human.py": [('OUT = Path(__file__).resolve().parent / "results"', f'OUT = Path("{NEWOUT}")')],
    "bench_mouse_battle.py": [('OUT = HERE / "results"', f'OUT = Path("{NEWOUT}")'), ('"OUT_SUFFIX": "_pausefix_benchtmp"', '"OUT_SUFFIX": "_oldppi_orig_letterv9_capture"'),
                              ('"RECIPE_PPI": "string_v2", "RECIPE_PAUSE": "recomputed", "PPI_SET": "v2"', '"RECIPE_PPI": "published", "RECIPE_PAUSE": "original_mousekd", "PPI_SET": "big"')],
    "infer_mouse_panel.py": [('OUT = E / "results"', f'OUT = Path("{NEWOUT}")'), ('BB / "results/mouse_panel_long.csv"', f'Path("{NEWOUT}") / "bb_mouse_panel_long.csv"'),
                             ('BB / "results/mouse_panel_summary.csv"', f'Path("{NEWOUT}") / "bb_mouse_panel_summary.csv"')],
    "eval_tissue_more.py": [('OUT = E / ("results" + os.environ.get("RESULTS_SUFFIX", ""))', f'OUT = Path("{NEWOUT}")')],
    "eval_mouse_tissue_unpaired.py": [('OUT = E / "results"', f'OUT = Path("{NEWOUT}")')],
    "bench_inhouse.py": [('OUT = HERE / "results"', f'OUT = Path("{NEWOUT}")')],
}[SCRIPT.name]
for a, b in REPL:
    assert src.count(a) == 1, (SCRIPT.name, a); src = src.replace(a, b)
fn = "m_row" if SCRIPT.name in ("bench_mouse_battle.py", "bench_inhouse.py") else "metrics"
m = re.search(rf"^def {fn}\(.*?(?=^\S)", src, flags=re.S | re.M); assert m, fn
WRAP = f'''
_r5c1_orig = {fn}
def {fn}(y, preds, **tag):
    import builtins as _b
    _rows = _r5c1_orig(y, preds, **tag)
    _a = str(tag.get("analysis", "across_protein"))
    if "RECIPE" in preds and "RiboSeq" in preds and (_a.startswith("across") or "analysis" not in tag):
        _b._R5C1_CAP.append((dict(tag), y, preds["RECIPE"], preds["RiboSeq"]))
    return _rows
'''
src = src[:m.end()] + WRAP + src[m.end():]
import builtins
builtins._R5C1_CAP = []
sys.path.insert(0, str(Path(__file__).resolve().parent)); import seed_hook  # noqa: E402,F401  (no-op unless R5C1_SEED is set)
import orig_hook  # noqa: E402,F401  (T18: original network + original-network checkpoints)


def dump():
    rng = np.random.default_rng(0); B = 2000; units, boots, genes = [], [], []
    for i, (tag, y, a, b) in enumerate(builtins._R5C1_CAP):
        if isinstance(y, pd.Series) and isinstance(a, pd.Series):
            g = y.dropna().index.intersection(a.dropna().index).intersection(b.dropna().index)
            yy, aa, bb, gg = y[g].to_numpy(float), a[g].to_numpy(float), b[g].to_numpy(float), np.asarray(g)
        else:
            yy, aa, bb = (np.asarray(v, float) for v in (y, a, b)); k = ~(np.isnan(yy) | np.isnan(aa) | np.isnan(bb))
            yy, aa, bb = yy[k], aa[k], bb[k]; gg = np.flatnonzero(k)
        n = len(yy)
        if n < 10: continue
        ra, rb = np.corrcoef(aa, yy)[0, 1], np.corrcoef(bb, yy)[0, 1]; d = np.empty(B)
        for t in range(B):
            j = rng.integers(0, n, n); d[t] = np.corrcoef(aa[j], yy[j])[0, 1] - np.corrcoef(bb[j], yy[j])[0, 1]
        p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
        units.append({"cap_id": i, "tag": json.dumps({k: str(v) for k, v in tag.items()}), **{k: str(v) for k, v in tag.items()},
                      "n_genes": n, "RECIPE_r": ra, "RiboSeq_r": rb, "delta": ra - rb, "P_boot": p})
        boots.append(d); genes.append(pd.DataFrame({"cap_id": i, "gene": gg, "y": yy, "RECIPE": aa, "RiboSeq": bb}))
    pd.DataFrame(units).to_csv(NEWOUT / f"capture_{TAG}_units.csv", index=False)
    np.save(NEWOUT / f"capture_{TAG}_boot.npy", np.array(boots))
    if genes: pd.concat(genes).to_csv(NEWOUT / f"capture_{TAG}_genes.csv.gz", index=False)
    print(f"[capture] {len(units)} units -> {NEWOUT}", flush=True)


atexit.register(dump)
sys.argv = [str(SCRIPT)] + ARGS
sys.path.insert(0, str(SCRIPT.parent))
os.chdir(SCRIPT.parent)
exec(compile(src, str(SCRIPT), "exec"), {"__file__": str(SCRIPT), "__name__": "__main__"})
