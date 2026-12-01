"""GO:MF enrichment of real vs predicted down-regulated proteins with g:Profiler (Fig. 3d/e).

Mirrors the manual workflow (g:Profiler web, GO molecular function, default g:SCS threshold 0.05) and
ribo模型下游通路.R (top 10 terms per side by adjusted P, union, -log10 adjusted P on both sides).
Runs on the login node: it only sends HTTP requests (compute nodes have no internet).
Usage: go_gprofiler.py DOWNSTREAM_DIR [DOWNSTREAM_DIR ...]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy.stats import hypergeom

URL = "https://biit.cs.ut.ee/gprofiler/api/gost/profile/"
VENN_BACKGROUND = 1251  # constant used in 2411代码整合预测未知下游通路.ipynb (reproduces the paper's P = 2.76e-48)


def gost(genes):
    body = {"organism": "hsapiens", "query": [g.split(".")[0] for g in genes], "sources": ["GO:MF"],
            "user_threshold": 0.05, "significance_threshold_method": "g_SCS", "domain_scope": "annotated",
            "all_results": True, "no_evidences": True, "no_iea": False}
    r = requests.post(URL, json=body, timeout=300)
    r.raise_for_status()
    j = r.json()
    res = pd.DataFrame(j["result"])[["native", "name", "p_value", "significant", "term_size", "query_size",
                                     "intersection_size"]]
    res["neg_log10_padj"] = -np.log10(res["p_value"])
    return res.sort_values("p_value"), j["meta"]["version"]


for d in map(Path, sys.argv[1:]):
    before = (d / "before_down.txt").read_text().split()
    after = (d / "after_down.txt").read_text().split()
    b, version = gost(before)
    a, _ = gost(after)
    b.to_csv(d / "go_mf_before_down.csv", index=False)
    a.to_csv(d / "go_mf_after_down.csv", index=False)

    top = list(dict.fromkeys(list(b[b.significant].head(10)["name"]) + list(a[a.significant].head(10)["name"])))
    bar = pd.DataFrame({"term_name": top})
    bar["before_neg_log10_padj"] = bar.term_name.map(b.drop_duplicates("name").set_index("name")["neg_log10_padj"])
    bar["after_neg_log10_padj"] = bar.term_name.map(a.drop_duplicates("name").set_index("name")["neg_log10_padj"])
    bar.to_csv(d / "go_mf_top10_union.csv", index=False)

    sb, sa = set(b[b.significant].native), set(a[a.significant].native)
    x = len(sb & sa)
    venn = {"real_terms": len(sb), "pred_terms": len(sa), "shared": x, "background": VENN_BACKGROUND,
            "hypergeom_p": float(hypergeom.sf(x - 1, VENN_BACKGROUND, len(sb), len(sa))),
            "n_before_down": len(before), "n_after_down": len(after), "gprofiler_version": version}
    (d / "go_venn.json").write_text(json.dumps(venn, indent=1))
    print(d, venn, flush=True)
