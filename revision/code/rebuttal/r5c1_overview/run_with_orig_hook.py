"""T18 (30 Nov): run an unchanged script (infer_cl2.py / infer_deep.py) with orig_hook active. Usage: run_with_orig_hook.py SCRIPT [args...]"""
import runpy, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); import orig_hook  # noqa: E402,F401
sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name="__main__")
