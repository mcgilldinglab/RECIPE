"""Shared statistics for the revision analyses: every reported number comes with a test and a P value.

Conventions (R3C9): the statistical unit is the protein (or the biological sample/donor where available), never the random
seed. Seeds are averaged inside each bootstrap resample, and method comparisons are paired on identical proteins.
"""
from __future__ import annotations

import math
from typing import Callable, Sequence

import numpy as np
from scipy.stats import fisher_exact, hypergeom, mannwhitneyu, pearsonr, spearmanr, wilcoxon


def _metric(kind: str) -> Callable[[np.ndarray, np.ndarray], float]:
    return {
        "pearson": lambda y, p: float(pearsonr(y, p)[0]),
        "spearman": lambda y, p: float(spearmanr(y, p)[0]),
        "mae": lambda y, p: float(np.mean(np.abs(p - y))),
        "bias": lambda y, p: float(np.mean(p - y)),
    }[kind]


def corr_test(y, p, method: str = "pearson") -> dict:
    """Correlation with its two-sided P value (t-test for Pearson; Spearman's test for Spearman)."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    r, pv = (pearsonr if method == "pearson" else spearmanr)(y, p)
    return {"n": int(len(y)), method: float(r), "p": float(pv)}


def paired_bootstrap(groups: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]], kind: str = "pearson", n_boot: int = 2000,
                     seed: int = 0) -> dict:
    """Difference metric(a) − metric(b) on identical proteins, protein-level bootstrap.

    groups: one (y_true, pred_a, pred_b) triple per data split / seed; within each resample every group is resampled over its
    proteins and the per-group differences are averaged, so seeds act as repeated evaluations, not replicates.
    Returns the point estimate, 95% percentile CI and a two-sided bootstrap P (2 × the smaller tail of the sign).
    """
    f = _metric(kind)
    rng = np.random.default_rng(seed)
    groups = [(np.asarray(y, float), np.asarray(a, float), np.asarray(b, float)) for y, a, b in groups]
    point = float(np.mean([f(y, a) - f(y, b) for y, a, b in groups]))
    boots = np.empty(n_boot)
    for k in range(n_boot):
        d = []
        for y, a, b in groups:
            i = rng.integers(0, len(y), len(y))
            d.append(f(y[i], a[i]) - f(y[i], b[i]))
        boots[k] = np.mean(d)
    p = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
    return {"metric": kind, "diff": point, "ci_low": float(np.percentile(boots, 2.5)), "ci_high": float(np.percentile(boots, 97.5)),
            "p_boot": float(max(p, 1 / n_boot)), "p_is_bound": bool(p < 1 / n_boot), "n_boot": n_boot,
            "n_per_group": [int(len(g[0])) for g in groups]}


def paired_abs_error_test(y, a, b) -> dict:
    """Two-sided Wilcoxon signed-rank test of per-protein |error| of method a vs method b (one split)."""
    y, a, b = (np.asarray(v, float) for v in (y, a, b))
    ea, eb = np.abs(a - y), np.abs(b - y)
    res = wilcoxon(ea, eb)
    return {"n": int(len(y)), "median_abs_err_a": float(np.median(ea)), "median_abs_err_b": float(np.median(eb)),
            "p_wilcoxon": float(res.pvalue)}


def auroc_test(scores_pos, scores_neg) -> dict:
    """AUROC with the Mann–Whitney P value against AUROC = 0.5 (two-sided)."""
    u, p = mannwhitneyu(scores_pos, scores_neg, alternative="two-sided")
    return {"auroc": float(u / (len(scores_pos) * len(scores_neg))), "p_mannwhitney": float(p),
            "n_pos": int(len(scores_pos)), "n_neg": int(len(scores_neg))}


def overlap_test(n_universe: int, n_a: int, n_b: int, n_overlap: int) -> dict:
    """One-sided hypergeometric enrichment of an overlap (log-space, no underflow) + fold enrichment."""
    log10p = float(hypergeom.logsf(n_overlap - 1, n_universe, n_a, n_b) / math.log(10)) if n_overlap > 0 else 0.0
    exp = n_a * n_b / n_universe
    return {"overlap": int(n_overlap), "expected": float(exp), "fold": float(n_overlap / exp) if exp else float("nan"),
            "log10_p_hypergeom": log10p, "p_hypergeom": float(10 ** log10p) if log10p > -300 else 0.0}


def rate_test(k1: int, n1: int, k2: int, n2: int) -> dict:
    """Fisher's exact test of two proportions (e.g. evidence rate in new edges vs control pairs)."""
    odds, p = fisher_exact([[k1, n1 - k1], [k2, n2 - k2]])
    return {"rate_1": k1 / n1, "rate_2": k2 / n2, "odds_ratio": float(odds), "p_fisher": float(p)}


def fmt_p(p: float, log10p: float | None = None, bound: bool = False) -> str:
    """'P = 3.2 × 10⁻⁵' style label; uses log10p when P underflows; 'P < 1/n_boot' for bootstrap bounds."""
    sup = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
    if log10p is not None and (p == 0 or p < 1e-300):
        e = math.floor(log10p)
        m = 10 ** (log10p - e)
        return f"P = {m:.1f} × 10{str(e).translate(sup)}"
    if p == 0:
        return "P < 10⁻³⁰⁰"
    prefix = "P < " if bound else "P = "
    if p >= 1e-3:
        return f"{prefix}{p:.3f}" if p < 0.1 else f"{prefix}{p:.2f}"
    e = math.floor(math.log10(p))
    return f"{prefix}{p / 10 ** e:.1f} × 10{str(e).translate(sup)}"
