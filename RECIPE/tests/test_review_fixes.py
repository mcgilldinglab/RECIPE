"""Tests for the fixes of the December 2026 review (H1-H4, M3-M5, L1-L7) on small synthetic inputs (CPU, fast)."""
from __future__ import annotations

import importlib.util
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def _load_script(relative: str, name: str):
    path = PACKAGE_ROOT / relative
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------------------------------------------- L7
def test_load_torch_checkpoint_requires_opt_in_for_full_pickle(tmp_path):
    from recipe.utils import is_bundled_checkpoint, load_torch_checkpoint

    full = tmp_path / "full.pth"
    torch.save(torch.nn.Linear(2, 1), full)
    plain = tmp_path / "plain.pth"
    torch.save(torch.nn.Linear(2, 1).state_dict(), plain)

    assert isinstance(load_torch_checkpoint(plain), dict)
    with pytest.raises(pickle.UnpicklingError, match="allow-full-pickle"):
        load_torch_checkpoint(full)
    with pytest.warns(RuntimeWarning, match="unpickling"):
        assert isinstance(load_torch_checkpoint(full, allow_full_pickle=True), torch.nn.Linear)

    assert is_bundled_checkpoint(PACKAGE_ROOT / "models" / "single_cell" / "bulk_self_learning_full.pth")
    assert not is_bundled_checkpoint(full)


def test_edge_classifier_loader_refuses_and_warns(tmp_path):
    from recipe.ppi_inference import _checkpoint_loader_with_legacy_mlp

    full = tmp_path / "edge_full.pth"
    torch.save(torch.nn.Linear(2, 1), full)
    with pytest.raises(pickle.UnpicklingError, match="allow-full-pickle"):
        _checkpoint_loader_with_legacy_mlp(full, map_location="cpu")
    with pytest.warns(RuntimeWarning, match="unpickling"):
        model = _checkpoint_loader_with_legacy_mlp(full, map_location="cpu", allow_full_pickle=True)
    assert isinstance(model, torch.nn.Linear)


# ---------------------------------------------------------------------------------------------------------------- H3
SCT = _load_script("benchmarks/single_cell/run_sctranslator_chunked_inference.py", "sctranslator_inference_review")


def test_sctranslator_full_checkpoint_needs_opt_in(tmp_path):
    checkpoint = tmp_path / "full.pt"
    torch.save(torch.nn.Linear(2, 1), checkpoint)
    with pytest.raises(pickle.UnpicklingError, match="allow-full-pickle"):
        SCT.load_sctranslator_model(checkpoint, None, torch.device("cpu"))


def test_sctranslator_summary_scores_test_genes_only(tmp_path):
    for name in (
        "X_testcell_traingene_adata0001.h5ad",
        "y_testcell_traingene_adata0001.h5ad",
        "X_testcell_testgene_adata_01.h5ad",
        "y_testcell_testgene_adata_01.h5ad",
        "X_testcell_testgene_adata_02.h5ad",  # no protein file: ignored
    ):
        (tmp_path / name).write_bytes(b"")
    groups = SCT.find_chunk_pairs(tmp_path)
    assert [p[0].name for p in groups[SCT.TRAIN_GENE_GROUP]] == ["X_testcell_traingene_adata0001.h5ad"]
    assert [p[0].name for p in groups[SCT.TEST_GENE_GROUP]] == ["X_testcell_testgene_adata_01.h5ad"]

    rng = np.random.default_rng(0)
    test_truth = pd.Series(rng.normal(size=20))
    test_pred = test_truth + rng.normal(scale=1.0, size=20)
    train_truth = pd.Series(rng.normal(size=30))
    summary = SCT.build_summary(
        {SCT.TEST_GENE_GROUP: (test_truth, test_pred), SCT.TRAIN_GENE_GROUP: (train_truth, train_truth.copy())}, seed=3
    )
    assert summary["count"] == 20 and summary["gene_group"] == SCT.TEST_GENE_GROUP
    assert summary["pearson_r"] < 0.99  # not pooled with the perfectly fitted training genes
    assert summary["train_gene_metrics"]["count"] == 30
    with pytest.raises(ValueError, match="test-gene"):
        SCT.build_summary({SCT.TRAIN_GENE_GROUP: (train_truth, train_truth)}, seed=3)


def test_gene_split_from_recipe_split_csv(tmp_path):
    sys.path.insert(0, str(PACKAGE_ROOT / "benchmarks" / "single_cell"))
    from benchmark_utils import gene_split_from_csv

    gene_ids = np.array(["T1.2", "T2", "T3", "T4", "T5"])
    split = pd.DataFrame(
        {"node_index": [0, 1, 2, 3, 4], "transcript_id": ["T1", "T2", "T3", "T4", "T5"],
         "split": ["train", "test", "val", "unlabeled", "train"]}
    )
    split.to_csv(tmp_path / "split.csv", index=False)
    out = gene_split_from_csv(tmp_path / "split.csv", gene_ids)
    assert out["train"].tolist() == [0, 4] and out["test"].tolist() == [1] and out["val"].tolist() == [2]

    split.loc[1, "transcript_id"] = "T9"
    split.to_csv(tmp_path / "bad.csv", index=False)
    with pytest.raises(ValueError, match="disagree"):
        gene_split_from_csv(tmp_path / "bad.csv", gene_ids)


# ---------------------------------------------------------------------------------------------------------------- H4
def test_cpm_never_overwrites_bundled_file_and_needs_overwrite(tmp_path):
    from recipe.assets import DATA_ROOT
    from recipe.data_construction import normalize_gene_by_cell_matrix

    raw = pd.DataFrame({"gene": ["a", "b"], "c1": [1.0, 3.0], "c2": [2.0, 2.0]})
    raw_csv = tmp_path / "raw.csv"
    raw.to_csv(raw_csv, index=False)

    with pytest.raises(ValueError, match="Refusing"):
        normalize_gene_by_cell_matrix(raw_csv, DATA_ROOT / "single_cell" / "expression_normalized.csv", overwrite=True)

    out = tmp_path / "expression_cpm.csv"
    assert normalize_gene_by_cell_matrix(raw_csv, out)["status"] == "written"
    assert normalize_gene_by_cell_matrix(raw_csv, out)["status"] == "unchanged"
    out.write_text("different\n")
    with pytest.raises(FileExistsError):
        normalize_gene_by_cell_matrix(raw_csv, out)
    assert normalize_gene_by_cell_matrix(raw_csv, out, overwrite=True)["status"] == "overwritten"
    assert pd.read_csv(out)["c1"].tolist() == [250000.0, 750000.0]


# ---------------------------------------------------------------------------------------------------------------- L6
def test_coexpression_default_excludes_protein_targets(tmp_path):
    from recipe.data_construction import build_coexpression_matrix, detect_expression_columns

    ref = pd.DataFrame({"transcript_id": ["a", "b", "c"], "rNC1": [1, 2, 3], "rKD1": [3, 1, 2], "NC1": [5, 6, 9],
                        "KD3": [1, 1, 2]})
    assert detect_expression_columns(ref) == ["rNC1", "rKD1"]
    assert detect_expression_columns(ref, include_protein_columns=True) == ["rNC1", "rKD1", "NC1", "KD3"]
    ref.to_csv(tmp_path / "ref.csv", index=False)
    summary = build_coexpression_matrix(tmp_path / "ref.csv", tmp_path / "co.csv", expression_columns=["NC1", "KD3"])
    assert summary["expression_columns"] == ["NC1", "KD3"]


# ---------------------------------------------------------------------------------------------------------------- M3
def test_data_root_remaps_bundled_cell_files(tmp_path):
    from recipe.config import SINGLE_CELL_TRANSFER_CONFIG, with_single_cell_input_paths

    config = with_single_cell_input_paths(SINGLE_CELL_TRANSFER_CONFIG, data_root=tmp_path)
    root = tmp_path.resolve()
    assert config.bundled_cell_embeddings_npy == root / "single_cell" / "cell_embeddings.npy"
    assert config.bundled_cell_outputs_npy == root / "single_cell" / "cell_outputs.npy"
    assert config.bundled_prediction_csv.parent == root / "single_cell"


def test_phase_chain_warnings(tmp_path):
    from dataclasses import replace

    from recipe.config import SINGLE_CELL_TRANSFER_CONFIG
    from recipe.single_cell_riboseq_workflow import _phase_chain_warnings

    phase1 = tmp_path / "p1.pth"
    phase2 = tmp_path / "p2.pth"
    phase1.write_bytes(b"x")
    phase2.write_bytes(b"x")
    config = replace(SINGLE_CELL_TRANSFER_CONFIG, phase1_checkpoint=phase1, phase2_checkpoint=phase2)
    steps = ("phase0", "phase1", "phase2")
    kwargs = dict(steps=steps, use_bundled_cell_embeddings=False, config=config)
    assert _phase_chain_warnings(train_phase0=False, train_phase1=False, train_phase2=False, **kwargs) == []
    assert _phase_chain_warnings(train_phase0=True, train_phase1=True, train_phase2=True, **kwargs) == []
    only0 = _phase_chain_warnings(train_phase0=True, train_phase1=False, train_phase2=False, **kwargs)
    assert len(only0) == 2 and "phase 1 loads the existing checkpoint" in only0[0]
    bundled = _phase_chain_warnings(
        steps=steps, train_phase0=False, train_phase1=True, train_phase2=True, use_bundled_cell_embeddings=True,
        config=config,
    )
    assert len(bundled) == 1 and "bundled cell embeddings" in bundled[0]


# ------------------------------------------------------------------------------------------------------------- L1, L2
def test_legacy_phase1_split_seed_is_a_parameter():
    from recipe.single_cell_riboseq_workflow import _notebook_style_phase1_masks

    target = np.r_[np.zeros(20), np.arange(1, 101, dtype=float)]
    default = _notebook_style_phase1_masks(target)
    seed42 = _notebook_style_phase1_masks(target, split_seed=42)
    other = _notebook_style_phase1_masks(target, split_seed=7)
    assert all(torch.equal(a, b) for a, b in zip(default, seed42))
    assert not torch.equal(default[2], other[2])


def test_legacy_split_csv_checks(tmp_path):
    from recipe.single_cell_riboseq_workflow import _split_arrays_from_csv

    ids = np.array(["T0", "T1", "T2", "T3", "T4"])
    good = pd.DataFrame({"node_index": range(5), "transcript_id": ["T0.1", "T1", "T2", "T3", "T4"],
                         "split": ["train", "train", "val", "test", "unlabeled"]})
    good.to_csv(tmp_path / "good.csv", index=False)
    train, val, test, pool = _split_arrays_from_csv(tmp_path / "good.csv", 5, transcript_ids=ids)
    assert train.tolist() == [0, 1] and val.tolist() == [2] and test.tolist() == [3] and pool.tolist() == [4]

    good.assign(node_index=[0, 1, 2, 3, 3]).to_csv(tmp_path / "dup.csv", index=False)
    with pytest.raises(ValueError, match="duplicated"):
        _split_arrays_from_csv(tmp_path / "dup.csv", 5)
    good.assign(transcript_id=["T1", "T0", "T2", "T3", "T4"]).to_csv(tmp_path / "order.csv", index=False)
    with pytest.raises(ValueError, match="transcript order"):
        _split_arrays_from_csv(tmp_path / "order.csv", 5, transcript_ids=ids)
    good.assign(split=["train", "train", "train", "test", "unlabeled"]).to_csv(tmp_path / "noval.csv", index=False)
    with pytest.raises(ValueError, match="no val"):
        _split_arrays_from_csv(tmp_path / "noval.csv", 5)


# ---------------------------------------------------------------------------------------------------------------- L3
def test_target_median_from_train_rows():
    from recipe.bulk_regression import rescale_target_with_train_median

    raw = np.array([1.0, 2.0, 3.0, 100.0, 0.0])
    y, info = rescale_target_with_train_median(raw, np.array([0, 1, 2]))
    assert info["reference_median"] == 2.0 and info["reference_rows"] == "train"
    assert np.allclose(y.numpy().ravel(), np.log2(raw / 2.0 + 1.0))


# ---------------------------------------------------------------------------------------------------------------- L5
def test_run_fsc_epoch_uses_every_batch():
    from torch_geometric.data import Data
    from torch_geometric.loader import DataLoader

    from recipe.single_cell import run_fsc_epoch

    class Counter(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(2, 1)
            self.calls = 0

        def forward(self, x, edge_index):
            self.calls += 1
            return self.lin(x).view(-1)

    graphs = [
        Data(x=torch.randn(4, 2), edge_index=torch.zeros((2, 0), dtype=torch.long),
             rich_mask=torch.tensor([True, True, False, False]), gene_ids=torch.full((4,), gene, dtype=torch.long))
        for gene in range(3)
    ]
    model = Counter()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    loss, r2 = run_fsc_epoch(model, DataLoader(graphs, batch_size=1), torch.tensor([0.5, 1.0, 2.0]), "cpu", optimizer)
    assert model.calls == 3 and np.isfinite(loss) and np.isfinite(r2)


# ------------------------------------------------------------------------------------------------------------- H1, M4
def test_pipeline_runs_v2_by_default_and_legacy_on_request(tmp_path, monkeypatch):
    import recipe.pipeline as pipeline

    calls = {}
    monkeypatch.setattr(pipeline, "run_scriboseq_v2_module", lambda **kw: calls.setdefault("v2", kw) or {"v2": True})
    monkeypatch.setattr(pipeline, "run_single_cell_transfer", lambda **kw: calls.setdefault("legacy", kw) or {})

    pipeline.run_recipe_pipeline(modules=["D"], output_root=tmp_path / "out")
    assert "v2" in calls and "legacy" not in calls
    assert calls["v2"]["split_csv"] is None and calls["v2"]["output_dir"] == tmp_path / "out" / "module_d"

    with pytest.raises(ValueError, match="legacy"):
        pipeline.run_recipe_pipeline(modules=["D"], output_root=tmp_path / "out", use_bundled_cell_embeddings=True)

    pipeline.run_recipe_pipeline(modules=["D"], output_root=tmp_path / "out", scriboseq_model="legacy",
                                 legacy_split_seed=5)
    assert calls["legacy"]["legacy_split_seed"] == 5


def test_pipeline_scrnaseq_chains_phases_with_defaults(tmp_path, monkeypatch):
    import recipe.pipeline as pipeline

    calls = []
    monkeypatch.setattr(pipeline, "run_scrnaseq_phase0", lambda a: calls.append(("phase0", a)))
    monkeypatch.setattr(pipeline, "run_scrnaseq_phase12", lambda a: calls.append(("phase12", a)))
    monkeypatch.setattr(pipeline, "run_scrnaseq_phase3", lambda a: calls.append(("phase3", a)))
    kwargs = dict(
        modules=["D"], output_root=tmp_path / "out", single_cell_assay="scrnaseq",
        scrnaseq_bundle_dir=tmp_path / "bundle", scrnaseq_ppi_path=tmp_path / "ppi.npz",
        nanospins_truth_csv=tmp_path / "truth.csv", nanospins_mapping_xlsx=tmp_path / "map.xlsx",
    )
    with pytest.warns(RuntimeWarning, match="protein-split-csv"):
        pipeline.run_recipe_pipeline(**kwargs)
    assert [name for name, _ in calls] == ["phase0", "phase12", "phase3"]
    module_d = (tmp_path / "out" / "module_d").resolve()
    assert str(module_d / "phase0" / "best_model.pth") in calls[1][1]
    assert str(module_d / "phase2_hidden_cache") in calls[2][1]

    calls.clear()
    pipeline.run_recipe_pipeline(**kwargs, scrnaseq_protein_split_csv=tmp_path / "split.csv")
    assert all("--protein-split-csv" in args for _, args in calls)


def test_run_recipe_parser_defaults_to_v2():
    run_recipe = _load_script("scripts/run_recipe.py", "run_recipe_review")
    args = run_recipe.build_parser().parse_args(["--output-root", "x"])
    assert args.scriboseq_model == "v2" and args.legacy_split_seed == 42 and not args.allow_full_pickle


# ---------------------------------------------------------------------------------------------------------------- H2, L4
PHASE0 = _load_script("scripts/rnaseq/train_phase0_ensmusp_pseudobulk_raw_bulkprot.py", "scrna_phase0_review")


def test_scrnaseq_protein_split_and_alignment_checks(tmp_path):
    order = pd.Index(["P1", "P2", "P3"], name="protein_id")
    pd.DataFrame({"protein_id": ["P3", "P1", "P2"], "split": ["test", "train", "VAL"]}).to_csv(tmp_path / "s.csv", index=False)
    assert PHASE0.load_protein_split(tmp_path / "s.csv", order).tolist() == ["train", "val", "test"]
    pd.DataFrame({"protein_id": ["P1", "P2"], "split": ["train", "val"]}).to_csv(tmp_path / "short.csv", index=False)
    with pytest.raises(ValueError, match="missing"):
        PHASE0.load_protein_split(tmp_path / "short.csv", order)

    frame = pd.DataFrame({"protein_id": ["P1", "P3"], "C10": [1.0, 2.0]})
    with pytest.warns(RuntimeWarning, match="1 of 3 proteins"):
        aligned = PHASE0.align_to_order(frame, order, label="pseudobulk_raw")
    assert aligned["protein_id"].tolist() == ["P1", "P2", "P3"] and np.isnan(aligned["C10"].iloc[1])
    with pytest.raises(ValueError, match="missing"):
        PHASE0.align_to_order(frame, order, label="pseudobulk_raw", strict=True)
