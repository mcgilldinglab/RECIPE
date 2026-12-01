# T18 copy (30 Nov, S18b on the original network): Nibi paths (PUB, OUT); run with RECIPE_PPI=published (OUT = external_ppi_sets_20261023, the path
# ppi_module_v2 reads for the original network). Otherwise identical to A's external_ppi_sets.py.
"""Held-out interaction databases for validating the PPI module when every model uses the small STRING-only graph.

For a given training graph (default: the current RECIPE_PPI variant for human), build positive pair sets from sources that are
NOT used to build that graph, mapped onto the 7,132 human model nodes, and keep only pairs absent from the training graph
(STRING's experiments/databases channels import part of these resources, so overlap must be removed explicitly).
Node mapping: exact ENSP (version stripped) for ENSP-based sources, as for graph construction; BioPlex (gene symbols) and HuRI
(Ensembl genes) only provide gene identifiers and are mapped gene -> nodes of that gene (flagged 'gene_level').
Outputs (per source): pairs i<j (node indices of the species table), node coverage and degree of the endpoints in the
training graph, so that degree-matched negatives can be drawn downstream.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.recipe_bulk_core import DATA_DIR, load_edge_index, ppi_path, ppi_suffix  # noqa: E402

PUB = Path("/scratch/luyingsu/recipe/revision/server_b/results/v2_reruns/base/public_data_20261021")
OUT = Path("/scratch/luyingsu/recipe/revision/server_b/results/v2_reruns/base/external_ppi_sets_20261023" + ppi_suffix())
ENSP = re.compile(r"ENSP\d{11}")


def node_maps():
    df = pd.read_csv(DATA_DIR / "24077132kdncmergedf.csv")
    ensp = df["protein_x"].astype(str).str.split(".").str[0].to_numpy()
    eg = pd.read_csv(DATA_DIR / "ENSP_GENE.csv").drop_duplicates("protein_id").set_index("protein_id")["gene_name"]
    genes = pd.Series(ensp).map(eg).to_numpy()
    ensp2node = {p: i for i, p in enumerate(ensp)}
    gene2nodes = {}
    for i, g in enumerate(genes):
        if isinstance(g, str):
            gene2nodes.setdefault(g, []).append(i)
    return len(df), ensp2node, gene2nodes


def pairs_from_ensp(a, b, ensp2node):
    out = set()
    for x, y in zip(a, b):
        i, j = ensp2node.get(x), ensp2node.get(y)
        if i is not None and j is not None and i != j:
            out.add((min(i, j), max(i, j)))
    return out


def pairs_from_genes(a, b, gene2nodes):
    out = set()
    for x, y in zip(a, b):
        for i in gene2nodes.get(x, ()):
            for j in gene2nodes.get(y, ()):
                if i != j:
                    out.add((min(i, j), max(i, j)))
    return out


def intact_pairs(ensp2node, min_miscore=None):
    """Human–human IntAct records; every ENSP listed for an interactor is tried (any match counts)."""
    cols = ["Alt. ID(s) interactor A", "Alt. ID(s) interactor B", "Taxid interactor A", "Taxid interactor B", "Confidence value(s)"]
    out = set()
    for ch in pd.read_csv(DATA_DIR / "intact.txt", sep="\t", usecols=cols, chunksize=500_000, dtype=str):
        ch = ch[ch["Taxid interactor A"].str.startswith("taxid:9606", na=False) & ch["Taxid interactor B"].str.startswith("taxid:9606", na=False)]
        if min_miscore is not None:
            ms = ch["Confidence value(s)"].str.extract(r"intact-miscore:([0-9.]+)")[0].astype(float)
            ch = ch[ms > min_miscore]
        for a, b in zip(ch["Alt. ID(s) interactor A"].fillna(""), ch["Alt. ID(s) interactor B"].fillna("")):
            na = {ensp2node[p] for p in ENSP.findall(a) if p in ensp2node}
            nb = {ensp2node[p] for p in ENSP.findall(b) if p in ensp2node}
            for i in na:
                for j in nb:
                    if i != j:
                        out.add((min(i, j), max(i, j)))
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    n, ensp2node, gene2nodes = node_maps()
    train_file = ppi_path("human")
    ei = load_edge_index(train_file).numpy()
    train = set(zip(np.minimum(ei[0], ei[1]).tolist(), np.maximum(ei[0], ei[1]).tolist()))
    train.discard(None)
    deg = np.bincount(ei[0], minlength=n)
    corum = pd.read_csv(DATA_DIR / "corumppi.csv")
    lr = pd.read_csv(DATA_DIR / "geneppilr补充.csv")
    bh = pd.read_csv(DATA_DIR / "BIOGRID_huri_PPI.csv", usecols=["protein_id1", "protein_id2"])
    bp = pd.read_csv(PUB / "BioPlex/BioPlex_293T_Network_10K_Dec_2019.tsv", sep="\t")
    hpa = pd.read_csv(PUB / "HPA/hpa_ccd_all_genes.tsv", sep="\t").drop_duplicates("Ensembl").set_index("Ensembl")["Gene"]
    hu = pd.read_csv(PUB / "HuRI/HuRI.tsv", sep="\t", header=None, names=["a", "b"])
    sources = {
        "CORUM_complexes": (pairs_from_ensp(corum.Protein1, corum.Protein2, ensp2node), "ENSP"),
        "ligand_receptor": (pairs_from_ensp(lr.protein_id1, lr.protein_id2, ensp2node), "ENSP (gene-expanded in the source file)"),
        "BioGRID_HuRI_ENSP": (pairs_from_ensp(bh.protein_id1, bh.protein_id2, ensp2node), "ENSP"),
        "IntAct_all": (intact_pairs(ensp2node), "ENSP"),
        "IntAct_miscore_gt_0.4": (intact_pairs(ensp2node, 0.4), "ENSP"),
        "BioPlex_293T_APMS": (pairs_from_genes(bp.SymbolA, bp.SymbolB, gene2nodes), "gene_level"),
        "HuRI_Y2H": (pairs_from_genes(hu.a.map(hpa), hu.b.map(hpa), gene2nodes), "gene_level"),
    }
    summary = {"training_graph": str(train_file), "n_nodes": n, "n_training_edges": len(train),
               "n_isolated_nodes_in_training": int((deg == 0).sum()), "sources": {}}
    for name, (pairs, mapping) in sources.items():
        held = sorted(pairs - train)
        arr = np.array(held, dtype=np.int32).reshape(-1, 2)
        np.save(OUT / f"{name}_heldout_pairs.npy", arr)
        d_min = np.minimum(deg[arr[:, 0]], deg[arr[:, 1]]) if len(arr) else np.array([])
        summary["sources"][name] = {
            "mapping": mapping, "pairs_on_nodes": len(pairs), "already_in_training_graph": len(pairs & train),
            "heldout_pairs": len(held), "fraction_in_training": len(pairs & train) / max(len(pairs), 1),
            "heldout_nodes_covered": int(len(np.unique(arr))) if len(arr) else 0,
            "heldout_pairs_touching_isolated_node": int((d_min == 0).sum()) if len(arr) else 0,
            "heldout_median_min_degree": float(np.median(d_min)) if len(arr) else None}
        print(name, summary["sources"][name], flush=True)
    np.save(OUT / "training_degree.npy", deg)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
