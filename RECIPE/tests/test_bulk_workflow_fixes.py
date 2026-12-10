"""Regression tests for the PR #5 findings in the bulk workflow (M3, M4, M5, M7, M9, H3, L4, L5)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from recipe.bulk_data import load_ppi_matrix
from recipe.bulk_regression import _scale_values, inverse_scale_values
from recipe.bulk_workflow import (
    BulkSplitBundle,
    check_checkpoint_split,
    load_labeled_splits_from_csv,
    run_bulk_module,
    split_record,
)

SMOKE = Path(__file__).resolve().parents[1] / "examples" / "smoke_data"


def _smoke_inputs(tmp_path: Path) -> dict[str, str]:
    seq = pd.read_csv(SMOKE / "sequence_embeddings.csv")
    seq_npy = tmp_path / "seq.npy"
    np.save(seq_npy, seq.select_dtypes("number").to_numpy(dtype=np.float32))
    return {
        "reference_csv": str(SMOKE / "bulk_reference.csv"),
        "sequence_npy": str(seq_npy),
        "ppi_csv": str(SMOKE / "ppi_matrix.csv"),
    }


def _smoke_columns() -> dict[str, str]:
    ref = pd.read_csv(SMOKE / "bulk_reference.csv")
    cols = set(ref.columns)
    expression = "rKD2" if "rKD2" in cols else next(c for c in ref.columns if c.startswith("r"))
    target = "KD3" if "KD3" in cols else next(c for c in ref.columns if c.startswith("KD"))
    return {"expression_col": expression, "target_col": target}


def test_build_data_aliases_imports_data_root():
    # M9: alias_specs() raised NameError (DATA_ROOT was not imported)
    from recipe.data_construction import alias_specs

    assert alias_specs()


def test_inverse_scaling_round_trip():
    values = np.array([[0.0], [5.0], [210.0], [1000.0]], dtype=np.float32)
    for method in ("log_median", "standard", "maxabs", "none"):
        scaled, info = _scale_values(values, values, method)
        np.testing.assert_allclose(inverse_scale_values(scaled, info), values, rtol=1e-4, atol=1e-3)


def test_ppi_csv_with_and_without_header(tmp_path):
    # L5: a header-less adjacency matrix lost its first row
    values = np.array([[0, 1, 1], [1, 0, 0], [1, 0, 0]], dtype=np.float32)
    with_header = tmp_path / "with_header.csv"
    without_header = tmp_path / "without_header.csv"
    pd.DataFrame(values).to_csv(with_header, index=False)
    np.savetxt(without_header, values, delimiter=",", fmt="%g")
    np.testing.assert_array_equal(load_ppi_matrix(with_header).toarray(), values)
    np.testing.assert_array_equal(load_ppi_matrix(without_header).toarray(), values)


def test_split_csv_order_and_target_checks(tmp_path):
    # L4: split CSVs were checked only for their row count
    split = pd.DataFrame(
        {"node_index": [0, 1, 2, 3], "transcript_id": ["T1", "T2", "T3", "T4"], "split": ["train", "val", "test", "unlabeled"]}
    )
    path = tmp_path / "split.csv"
    split.to_csv(path, index=False)
    bundle = load_labeled_splits_from_csv(path, 4, transcript_ids=["T1.1", "T2.3", "T3", "T4"], target_values=np.array([1, 2, 3, 0]))
    assert bundle.test_idx.tolist() == [2]
    with pytest.raises(ValueError, match="transcript_id"):
        load_labeled_splits_from_csv(path, 4, transcript_ids=["T2", "T1", "T3", "T4"])
    with pytest.raises(ValueError, match="missing or zero target"):
        load_labeled_splits_from_csv(path, 4, target_values=np.array([1, 0, 3, 0]))


def test_checkpoint_split_check_reports_overlap():
    # H3: a checkpoint scored on a split it was trained on
    trained = BulkSplitBundle(torch.tensor([0, 1, 2]), torch.tensor([3]), torch.tensor([4]), torch.tensor([], dtype=torch.long))
    other = BulkSplitBundle(torch.tensor([2, 3, 4]), torch.tensor([1]), torch.tensor([0]), torch.tensor([], dtype=torch.long))
    assert check_checkpoint_split({"split": split_record(trained)}, trained)["status"] == "match"
    with pytest.warns(RuntimeWarning, match="not held-out"):
        report = check_checkpoint_split({"split": split_record(trained)}, other)
    assert report["status"] == "overlap" and report["test_nodes_in_checkpoint_training"] == 1
    assert check_checkpoint_split(None, trained)["status"] == "unverified"


def test_checkpoint_trained_on_all_proteins_is_flagged():
    # H3: bundled known-protein models were trained on every protein under NC
    splits = BulkSplitBundle(torch.tensor([0, 1, 2]), torch.tensor([3]), torch.tensor([4, 5]), torch.tensor([], dtype=torch.long))
    metadata = {"condition": "NC", "split": {"scheme": "all_nodes", "train_condition": "NC"}}
    with pytest.warns(RuntimeWarning, match="new condition"):
        report = check_checkpoint_split(metadata, splits, condition_name="KD")
    assert report["status"] == "condition_transfer" and report["test_nodes_in_checkpoint_training"] == 2
    with pytest.warns(RuntimeWarning, match="training-set fits"):
        assert check_checkpoint_split(metadata, splits, condition_name="nc")["status"] == "in_sample"


@pytest.mark.parametrize("species,seed", [("human", 12), ("mouse", 7)])
def test_bundled_known_checkpoints_record_their_training(species, seed):
    from recipe.assets import BULK_MODEL_DIR
    from recipe.utils import remap_legacy_rbulk_state_dict, state_fingerprint

    path = BULK_MODEL_DIR / f"{species}_known_seed{seed}.pth"
    if not path.exists() or path.stat().st_size < 1024:
        pytest.skip("bundled checkpoint not available (git-lfs)")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    metadata = payload["recipe_metadata"]
    assert metadata["split"]["scheme"] == "all_nodes" and metadata["split"]["train_condition"] == "NC"
    assert metadata["research_state_fingerprint"] == state_fingerprint(payload["state_dict"])
    assert metadata["state_fingerprint"] == state_fingerprint(remap_legacy_rbulk_state_dict(payload["state_dict"])[0])


def test_custom_inputs_require_train_or_checkpoint_and_outputs_share_scale(tmp_path):
    inputs = _smoke_inputs(tmp_path)
    columns = _smoke_columns()
    common = dict(species="mouse", task="known", condition_name="KD", device_name="cpu", use_pause=False, **inputs, **columns)

    # M4: custom data without --train / --checkpoint-path must not silently use the bundled mouse model
    with pytest.raises(ValueError, match="without --train"):
        run_bulk_module(output_dir=tmp_path / "no_train", **common)

    summary = run_bulk_module(output_dir=tmp_path / "trained", train=True, max_epochs=5, patience=5, **common)
    checkpoint = Path(summary["training"]["trained_checkpoint"])
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)  # M7: plain tensors + metadata
    assert payload["recipe_metadata"]["split"]["sha256"]

    # M5: prediction and target_scaled share the model space; prediction_original and target the raw space
    predictions = pd.read_csv(tmp_path / "trained" / "predictions.csv")
    assert {"prediction", "target_scaled", "prediction_original", "target"} <= set(predictions.columns)
    median = summary["scaling"]["y"]["reference_median"]
    np.testing.assert_allclose(
        predictions["target_scaled"], np.log2(predictions["target"] / median + 1.0), rtol=1e-4, atol=1e-5
    )
    np.testing.assert_allclose(
        predictions["prediction_original"], (2.0 ** predictions["prediction"] - 1.0) * median, rtol=1e-3, atol=1e-3
    )

    # reloading the trained checkpoint on the same split verifies the split (H3)
    reloaded = run_bulk_module(output_dir=tmp_path / "reloaded", checkpoint_path=checkpoint, **common)
    assert reloaded["training"]["split_check"]["status"] == "match"


def test_pipeline_does_not_reuse_stale_module_a_checkpoint(tmp_path, monkeypatch):
    # M3: Module C used any module_a/model.pth left in the output folder by an earlier run
    import recipe.pipeline as pipeline

    stale = tmp_path / "out" / "module_a" / "model.pth"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"stale")
    seen = {}

    def fake_ppi(**kwargs):
        seen["bulk_checkpoint_path"] = kwargs["bulk_checkpoint_path"]
        return {}

    monkeypatch.setattr(pipeline, "run_ppi_refinement", fake_ppi)
    pipeline.run_recipe_pipeline(modules=["C"], output_root=tmp_path / "out")
    assert seen["bulk_checkpoint_path"] is None

    monkeypatch.setattr(
        pipeline, "run_bulk_module", lambda **kwargs: {"training": {"trained_checkpoint": str(stale)}}
    )
    pipeline.run_recipe_pipeline(modules=["A", "C"], output_root=tmp_path / "out")
    assert seen["bulk_checkpoint_path"] == stale


def test_pipeline_trains_edge_classifier_for_new_module_a_model(tmp_path, monkeypatch):
    # H4: the bundled classifier does not fit a Module A model trained in this run
    import recipe.pipeline as pipeline

    seen = {}
    monkeypatch.setattr(pipeline, "run_ppi_refinement", lambda **kwargs: seen.update(kwargs) or {})
    pipeline.run_recipe_pipeline(modules=["C"], output_root=tmp_path / "out")
    assert seen["train_edge_classifier"] is False
    monkeypatch.setattr(
        pipeline, "run_bulk_module", lambda **kwargs: {"training": {"trained_checkpoint": str(tmp_path / "m.pth")}}
    )
    pipeline.run_recipe_pipeline(modules=["A", "C"], output_root=tmp_path / "out")
    assert seen["train_edge_classifier"] is True
