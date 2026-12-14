"""Self-learning fixes (review PR #7, L1): validation-based model selection, honest name of the pseudo-label rule."""
import warnings

import torch
import torch.nn as nn

from recipe.self_learning import run_self_learning, select_pseudo_label_indices


class _Linear(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.lin = nn.Linear(d, 1)

    def forward(self, data):
        return self.lin(data.x), None


class _Data:
    def __init__(self, x):
        self.x = x


def _problem(seed=0, n=200, d=5):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, d, generator=g)
    y = (x @ torch.randn(d, 1, generator=g)).view(-1) + 0.1 * torch.randn(n, generator=g)
    idx = torch.randperm(n, generator=g)
    return _Data(x), y, idx[:60], idx[60:90], idx[90:120], idx[120:]


def test_select_on_val_never_worse_than_incoming_model():
    data, y, tr, va, te, pool = _problem()
    torch.manual_seed(0)
    model = _Linear(data.x.shape[1])
    _, _, summary = run_self_learning(model, data, y, tr, va, pool, te, batch_size=20, max_rounds=3, lr=0.05, patience=20,
                                      max_epochs=300, selection_strategy="magnitude", select_on_val=True)
    r2 = summary["val_r2_by_round"]
    assert summary["select_on_val"] and summary["selected_round"] in r2
    assert abs(summary["val_metrics"]["r2"] - max(r2.values())) < 1e-6
    assert summary["val_metrics"]["r2"] >= r2["incoming"] - 1e-9


def test_first_release_behaviour_is_available():
    data, y, tr, va, te, pool = _problem(1)
    _, _, summary = run_self_learning(_Linear(data.x.shape[1]), data, y, tr, va, pool, te, batch_size=20, max_rounds=2, lr=0.05,
                                      patience=20, max_epochs=200, select_on_val=False)
    assert summary["selected_round"] == "last"


def test_confidence_is_an_alias_of_magnitude():
    out = torch.tensor([0.1, -5.0, 2.0, 0.3])
    pool = torch.arange(4)
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        a, _ = select_pseudo_label_indices(out, pool, 2, strategy="confidence")
    b, _ = select_pseudo_label_indices(out, pool, 2, strategy="magnitude")
    assert torch.equal(a, b) and set(b.tolist()) == {1, 2}
