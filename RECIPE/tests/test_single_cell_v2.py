"""Unit tests for the revised single-cell Ribo-seq module (recipe.single_cell_v2) on small synthetic data (CPU)."""
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from recipe.single_cell_v2 import (
    apply_condition_module,
    cds_codon_features,
    cell_deviation,
    fit_condition_module,
    gene_level_base,
    libsize_log_median_input,
    load_ppi_coo,
    smoothed_deviation,
    train_phase2_with_restart,
    within_condition_cell_graph,
)
from recipe.single_cell_v2_workflow import load_translatome_fold_changes

RNG = np.random.default_rng(0)
N_GENES, N_CELLS = 60, 24
FRACTIONS = np.array(["Rich"] * 8 + ["Arg3h"] * 8 + ["Leu3h"] * 8)
RICH = FRACTIONS == "Rich"


def _raw():
    return pd.DataFrame(RNG.poisson(3.0, size=(N_GENES, N_CELLS)).astype(float), index=[f"g{i}" for i in range(N_GENES)],
                        columns=[f"c{j}" for j in range(N_CELLS)])


def _ppi():
    a = sp.random(N_GENES, N_GENES, density=0.1, random_state=1, format="csr")
    return ((a + a.T) > 0).astype(np.float32).tocoo()


def _split():
    ids = RNG.permutation(N_GENES)
    return np.sort(ids[:40]), np.sort(ids[40:50]), np.sort(ids[50:])


def test_libsize_input_has_bulk_scale():
    raw = _raw()
    ref = np.ones(N_GENES, dtype=bool)
    per_cell, pseudobulk, scale = libsize_log_median_input(raw, RICH, ref)
    assert per_cell.shape == raw.shape and scale > 0
    assert np.isclose(np.median(pseudobulk[ref]), 1.0)  # log2(median / m + 1) = 1


def test_cell_graph_stays_within_condition_and_is_symmetric():
    ei = within_condition_cell_graph(RNG.normal(size=(N_CELLS, N_GENES)), FRACTIONS, n_neighbors=3, n_pcs=5, seed=0).numpy()
    assert (FRACTIONS[ei[0]] == FRACTIONS[ei[1]]).all()
    pairs = set(map(tuple, ei.T))
    assert all((b, a) in pairs for a, b in pairs)


def test_smoothed_deviation_has_zero_control_mean():
    x = RNG.normal(size=(N_CELLS, N_GENES))
    ei = within_condition_cell_graph(x, FRACTIONS, n_neighbors=2, n_pcs=5, seed=0)
    dev = smoothed_deviation(x, ei, RICH)
    assert np.allclose(dev[RICH].mean(0), 0.0, atol=1e-5)


def test_gene_level_base_uses_training_labels_only():
    raw = _raw()
    per_cell, _, _ = libsize_log_median_input(raw, RICH, np.ones(N_GENES, dtype=bool))
    labels = RNG.normal(size=N_GENES)
    train, _, test = _split()
    base1, _ = gene_level_base(per_cell.to_numpy(), raw.to_numpy(), RICH, labels, train, _ppi())
    labels2 = labels.copy()
    labels2[test] += 100.0
    base2, _ = gene_level_base(per_cell.to_numpy(), raw.to_numpy(), RICH, labels2, train, _ppi())
    assert np.allclose(base1, base2)


def test_phase2_trains_and_predicts_every_cell():
    z = RNG.normal(size=(N_CELLS, N_GENES, 32)).astype(np.float32)
    labels = RNG.normal(size=N_GENES)
    split = _split()
    ei = within_condition_cell_graph(RNG.normal(size=(N_CELLS, N_GENES)), FRACTIONS, n_neighbors=2, n_pcs=5, seed=0)
    dev = smoothed_deviation(RNG.normal(size=(N_CELLS, N_GENES)), ei, RICH)
    base = np.zeros(N_GENES, dtype=np.float32)
    _, pred, info = train_phase2_with_restart(z, base, dev, labels, split, RICH, ei, seed=0, device=torch.device("cpu"),
                                              max_epochs=3, patience=2)
    assert pred.shape == (N_CELLS, N_GENES)
    assert {"best_val_r2", "restarted", "between_cell_var_share"} <= set(info)


def test_condition_module_ignores_non_training_targets():
    feats = pd.DataFrame(RNG.normal(size=(N_GENES, 4)), index=[f"g{i}" for i in range(N_GENES)])
    t = {"Arg": RNG.normal(size=N_GENES), "Leu": RNG.normal(size=N_GENES)}
    train, _, test = _split()
    s1, info = fit_condition_module(feats, t, train, _ppi())
    t2 = {k: v.copy() for k, v in t.items()}
    for v in t2.values():
        v[test] += 50.0
    s2, _ = fit_condition_module(feats, t2, train, _ppi())
    assert all(np.allclose(s1[k], s2[k]) for k in s1)
    assert info["Arg"]["n_train_genes"] == len(train)


def test_apply_condition_module_keeps_control_and_applies_shift():
    pred = np.abs(RNG.normal(size=(N_CELLS, N_GENES))).astype(np.float32) + 5.0  # stays > 0 after centring
    zero = {"Arg3h": np.zeros(N_GENES), "Leu3h": np.zeros(N_GENES)}
    out = apply_condition_module(pred, FRACTIONS, zero, centring="all")
    assert np.allclose(out[RICH], pred[RICH], atol=1e-6)
    assert np.allclose(out[FRACTIONS == "Arg3h"].mean(0), pred[RICH].mean(0), atol=1e-5)
    down = apply_condition_module(pred, FRACTIONS, {"Arg3h": np.full(N_GENES, -1.0)}, centring="all")
    assert (down[FRACTIONS == "Arg3h"] <= out[FRACTIONS == "Arg3h"] + 1e-6).all()


def test_conditions_without_shift_are_unchanged():
    fr = np.array(["Rich"] * 6 + ["Arg3h"] * 6 + ["Arg6h"] * 6)
    pred = np.abs(RNG.normal(size=(18, 10))).astype(np.float32) + 5.0
    out = apply_condition_module(pred, fr, {"Arg3h": np.full(10, -1.0)}, centring="all")
    assert np.allclose(out[fr == "Arg6h"], pred[fr == "Arg6h"]) and np.allclose(out[fr == "Rich"], pred[fr == "Rich"])
    assert not np.allclose(out[fr == "Arg3h"], pred[fr == "Arg3h"])


def test_cds_codon_features():
    f = cds_codon_features({"g0": "ATGCGTCTGAAA", "g1": "ATGTAA"}, ["g0", "g1", "g2"])
    assert np.isclose(f.loc["g0", "arg_frac"], 0.25) and np.isclose(f.loc["g0", "leu_frac"], 0.25)
    assert f.loc["g2"].isna().all()


def test_translatome_holds_out_downstream_proteins(tmp_path):
    n = 70
    df = pd.DataFrame({"transcript_id": [f"g{i}" for i in range(n)], "symbol": ["YBX1"] + [f"P{i}" for i in range(1, n)]})
    for c in ("UT1", "UT2", "UT3"):
        df[c] = 100.0 + RNG.normal(size=n)
    for c in ("Arg1", "Arg2", "Arg3", "Leu1", "Leu2", "Leu3"):
        df[c] = 40.0 + RNG.normal(size=n)
    df.loc[5:9, ["Arg1", "Arg2", "Arg3"]] = 5.0  # strongest decreases
    p = tmp_path / "t.csv"
    df.to_csv(p, index=False)
    fc, held = load_translatome_fold_changes(p, pd.Index(df.transcript_id), held_out_top_down=5)
    assert np.isnan(fc["Arg"][0]) and all(np.isnan(fc["Arg"][i]) for i in range(5, 10))
    assert "g0" in held and np.isfinite(fc["Arg"][20])


def _phase2(head_mode, dev, lam=1.0, nonnegative=False):
    rng = np.random.default_rng(5)
    z = rng.normal(size=(N_CELLS, N_GENES, 32)).astype(np.float32)
    labels = rng.normal(size=N_GENES)
    ids = rng.permutation(N_GENES)
    split = (np.sort(ids[:40]), np.sort(ids[40:50]), np.sort(ids[50:]))
    ei = within_condition_cell_graph(rng.normal(size=(N_CELLS, N_GENES)), FRACTIONS, n_neighbors=2, n_pcs=5, seed=0)
    base = rng.normal(size=N_GENES).astype(np.float32)
    _, pred, info = train_phase2_with_restart(z, base, dev, labels, split, RICH, ei, seed=0, device=torch.device("cpu"),
                                              max_epochs=3, patience=2, lam=lam, head_mode=head_mode,
                                              nonnegative=nonnegative)
    return pred, info


def test_phase2_prediction_is_nonnegative_by_default():
    x = RNG.normal(size=(N_CELLS, N_GENES))
    dev = cell_deviation(x, RICH)
    raw, _ = _phase2("gene", dev)
    clipped, _ = _phase2("gene", dev, nonnegative=True)
    assert (raw < 0).any() and (clipped >= 0).all() and np.allclose(clipped, np.maximum(raw, 0), atol=1e-5)


def test_gene_head_mode_keeps_control_mean_and_leaves_only_deviation_between_cells():
    x = RNG.normal(size=(N_CELLS, N_GENES))
    ei = within_condition_cell_graph(x, FRACTIONS, n_neighbors=2, n_pcs=5, seed=0)
    dev = smoothed_deviation(x, ei, RICH)
    p_gene, info = _phase2("gene", dev)
    p_cell, _ = _phase2("cell", dev)
    assert info["head_mode"] == "gene"
    # the loss sees only control-cell means, which are identical in both modes
    assert np.allclose(p_gene[RICH].mean(0), p_cell[RICH].mean(0), atol=1e-4)
    # gene mode: prediction - lambda * deviation is the same for every cell of a gene
    assert np.allclose((p_gene - dev).std(0), 0.0, atol=1e-5)
    assert not np.allclose((p_cell - dev).std(0), 0.0, atol=1e-5)


def test_gene_head_mode_without_deviation_is_constant_per_gene():
    pred, _ = _phase2("gene", None, lam=0.0)
    assert np.allclose(pred.std(0), 0.0, atol=1e-6)


def test_cell_deviation_has_zero_control_mean_and_no_smoothing():
    x = RNG.normal(size=(N_CELLS, N_GENES))
    dev = cell_deviation(x, RICH)
    assert np.allclose(dev[RICH].mean(0), 0.0, atol=1e-6)
    assert np.allclose(dev, x - x[RICH].mean(0), atol=1e-6)


def test_condition_module_reports_validation_r():
    feats = pd.DataFrame(RNG.normal(size=(N_GENES, 4)), index=[f"g{i}" for i in range(N_GENES)])
    t = {"Arg": RNG.normal(size=N_GENES)}
    train, val, _ = _split()
    _, info = fit_condition_module(feats, t, train, _ppi(), val_ids=val)
    assert info["Arg"]["n_val_genes"] == len(val) and np.isfinite(info["Arg"]["val_r"])


def test_load_ppi_coo_reads_csv_with_and_without_header(tmp_path):
    m = np.array([[0, 1, 0], [1, 0, 2], [0, 2, 0]], dtype=np.float32)
    pd.DataFrame(m).to_csv(tmp_path / "with_header.csv", index=False)
    pd.DataFrame(m).to_csv(tmp_path / "no_header.csv", index=False, header=False)
    for name in ("with_header.csv", "no_header.csv"):
        assert np.array_equal(load_ppi_coo(tmp_path / name).toarray(), m)


def test_condition_module_output_is_nonnegative():
    from recipe.single_cell_v2 import apply_condition_module
    pred = np.array([[-0.5, 1.0], [0.2, 2.0], [0.1, -0.3]], dtype=np.float32)
    out = apply_condition_module(pred, np.array(["Rich", "Arg", "Arg"]), {"Arg": np.array([-1.0, 0.5])})
    assert (out >= 0).all() and out[0, 1] == 1.0
