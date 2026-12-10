from __future__ import annotations

import numpy as np
import pytest
import torch

from recipe.ppi_inference import (
    EdgeMLP,
    LegacyProbabilityMLP,
    draw_negative_pairs,
    edge_probabilities,
    heldout_edge_evaluation,
    infer_candidate_edges,
    load_edge_classifier_checkpoint,
    pair_codes,
    remove_pairs_from_graph,
    removed_edge_mask,
    sample_negative_edges,
    save_edge_classifier,
    score_edge_index,
    split_edges_for_evaluation,
    train_edge_classifier,
)

CPU = torch.device("cpu")


def _random_graph(num_nodes: int, density: float, seed: int) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    upper = np.triu(rng.random((num_nodes, num_nodes)) < density, k=1)
    src, dst = np.nonzero(upper)
    return torch.as_tensor(np.stack((src, dst)), dtype=torch.long)


def test_negative_pairs_exclude_known_pairs_and_are_unbiased():
    # PR #5 M2: negatives contained known positives and were biased toward low node indices.
    num_nodes = 400
    positives = _random_graph(num_nodes, 0.10, seed=0)
    negatives = sample_negative_edges(positives, num_nodes, positives.size(1), seed=1)

    assert negatives.shape == positives.shape
    assert bool((negatives[0] < negatives[1]).all())
    known = set(pair_codes(positives, num_nodes).tolist())
    codes = pair_codes(negatives, num_nodes)
    assert not known.intersection(codes.tolist())
    assert len(set(codes.tolist())) == len(codes)
    # uniform over pairs i < j: the smaller endpoint has mean about n / 3 and reaches the top of the index range
    assert abs(float(negatives[0].float().mean()) - num_nodes / 3) < 15
    assert int(negatives[0].max()) > 350


def test_draw_negative_pairs_reverse_orientation_of_known_pair_is_rejected():
    known = np.sort(pair_codes(np.array([[0], [1]]), 3))
    pairs = draw_negative_pairs(500, 3, known, np.random.default_rng(0))
    assert set(map(tuple, pairs.tolist())) <= {(0, 2), (1, 2)}
    with pytest.raises(ValueError):
        draw_negative_pairs(3, 3, known, np.random.default_rng(0), unique=True)


def test_additive_encoding_gives_order_invariant_scores():
    torch.manual_seed(0)
    model = EdgeMLP(embedding_dim=8, pair_encoding="add")
    x1, x2 = torch.randn(50, 8), torch.randn(50, 8)
    assert torch.allclose(model(x1, x2), model(x2, x1))
    assert torch.allclose(edge_probabilities(model, x1, x2), edge_probabilities(model, x2, x1))


def test_first_release_concat_classifier_is_symmetrised(tmp_path):
    torch.manual_seed(0)
    legacy = LegacyProbabilityMLP()
    path = tmp_path / "legacy.pth"
    torch.save(legacy.state_dict(), path)
    with pytest.warns(RuntimeWarning, match="order-dependent"):
        model, info = load_edge_classifier_checkpoint(path, embedding_dim=32, device=CPU)
    assert info["pair_encoding"] == "concat"
    x1, x2 = torch.randn(20, 32), torch.randn(20, 32)
    expected = 0.5 * (torch.sigmoid(model(x1, x2)) + torch.sigmoid(model(x2, x1)))
    assert torch.allclose(edge_probabilities(model, x1, x2), expected)
    assert torch.allclose(edge_probabilities(model, x1, x2), edge_probabilities(model, x2, x1))


def test_edge_classifier_checkpoint_round_trip(tmp_path):
    torch.manual_seed(0)
    model = EdgeMLP(embedding_dim=16, pair_encoding="add")
    path = save_edge_classifier(model, tmp_path / "edge.pth", metadata={"seed": 3})
    # plain tensors and settings only: loadable with weights_only=True
    payload = torch.load(path, map_location="cpu", weights_only=True)
    assert payload["pair_encoding"] == "add"
    loaded, info = load_edge_classifier_checkpoint(path, embedding_dim=16, device=CPU)
    assert info["metadata"] == {"seed": 3}
    x1, x2 = torch.randn(10, 16), torch.randn(10, 16)
    assert torch.allclose(loaded(x1, x2), model(x1, x2))
    with pytest.raises(ValueError, match="expects 16-d"):
        load_edge_classifier_checkpoint(path, embedding_dim=8, device=CPU)


def _clustered_problem(num_nodes: int = 120, dim: int = 8, seed: int = 0):
    rng = np.random.default_rng(seed)
    cluster = rng.integers(0, 4, num_nodes)
    centres = rng.normal(size=(4, dim)) * 3
    embeddings = torch.as_tensor(centres[cluster] + rng.normal(size=(num_nodes, dim)) * 0.3, dtype=torch.float32)
    same = (cluster[:, None] == cluster[None, :]) & (rng.random((num_nodes, num_nodes)) < 0.5)
    src, dst = np.nonzero(np.triu(same, k=1))
    return embeddings, torch.as_tensor(np.stack((src, dst)), dtype=torch.long)


def test_training_holds_out_pairs_and_learns_the_structure():
    embeddings, positives = _clustered_problem()
    model, summary = train_edge_classifier(
        embeddings, positives, device=CPU, max_epochs=40, patience=10, batch_size=256, log_every=0, seed=0
    )
    val_pairs = summary.pop("_val_pairs")
    assert summary["pair_encoding"] == "add"
    assert len(val_pairs) == round(0.1 * positives.size(1))
    assert summary["train_positive_pairs"] + summary["val_positive_pairs"] == positives.size(1)
    assert summary["early_stopping_metrics"]["auroc"] > 0.9
    # determinism for a fixed seed
    model2, summary2 = train_edge_classifier(
        embeddings, positives, device=CPU, max_epochs=40, patience=10, batch_size=256, log_every=0, seed=0
    )
    assert summary2["best_epoch"] == summary["best_epoch"]
    assert np.array_equal(summary2.pop("_val_pairs"), val_pairs)


def test_all_pair_scan_covers_each_unordered_pair_once_and_matches_pair_scores():
    torch.manual_seed(0)
    embeddings = torch.randn(37, 8)
    model = EdgeMLP(embedding_dim=8)
    edges, scores, matrix = infer_candidate_edges(
        model, embeddings, CPU, threshold=-1.0, batch_size=50, export_score_matrix=True
    )
    assert edges.size(1) == 37 * 36 // 2
    assert bool((edges[0] < edges[1]).all())
    assert len(set(pair_codes(edges, 37).tolist())) == edges.size(1)
    assert torch.allclose(scores, score_edge_index(model, embeddings, edges, CPU))
    assert np.allclose(matrix, matrix.T)


def test_removal_uses_strict_lower_threshold():
    scores = torch.tensor([0.1, 0.2, 0.5, 0.99])
    assert removed_edge_mask(scores, 0.2).tolist() == [True, False, False, False]


def test_evaluation_split_is_disjoint_and_removed_from_graph():
    # M1: val/test pairs and their negatives are disjoint; the pairs are removed from the graph in both orientations
    embeddings, positives = _clustered_problem()
    n = embeddings.size(0)
    split = split_edges_for_evaluation(positives, n, val_fraction=0.1, test_fraction=0.1, seed=3)
    codes = {name: set(pair_codes(split[name].T, n).tolist()) for name in ("train_pairs", "val_pairs", "test_pairs", "val_negatives", "test_negatives")}
    names = list(codes)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            assert not codes[a] & codes[b], (a, b)
    assert not (codes["val_negatives"] | codes["test_negatives"]) & set(split["known_codes"].tolist())
    loops = torch.arange(n).repeat(2, 1)
    graph = torch.cat((positives, positives.flip(0), loops), dim=1)
    removed = np.concatenate((split["val_pairs"], split["test_pairs"]))
    reduced = remove_pairs_from_graph(graph, removed, n)
    remaining = set(pair_codes(reduced, n).tolist())
    assert not remaining & (codes["val_pairs"] | codes["test_pairs"])
    assert reduced.size(1) == graph.size(1) - 2 * len(removed)  # self loops kept


def test_heldout_evaluation_reports_test_metrics_and_degree_baseline():
    embeddings, positives = _clustered_problem()
    n = embeddings.size(0)
    split = split_edges_for_evaluation(positives, n, seed=1)
    graph = remove_pairs_from_graph(positives, np.concatenate((split["val_pairs"], split["test_pairs"])), n)
    report = heldout_edge_evaluation(embeddings, split, graph, CPU, max_epochs=30, patience=10, batch_size=256, log_every=0, seed=0)
    assert report["test_positive_pairs"] == len(split["test_pairs"]) > 0
    assert report["test_metrics"]["auroc"] > 0.9
    assert 0.0 <= report["degree_product_baseline_test_metrics"]["auroc"] <= 1.0
