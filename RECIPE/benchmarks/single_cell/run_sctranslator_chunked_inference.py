#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import r2_score
from sklearn.metrics.pairwise import cosine_similarity


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run chunked scTranslator inference and aggregate notebook-style metrics."
    )
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--base-checkpoint",
        type=Path,
        default=None,
        help="Full pretrained model required when --checkpoint contains only a state dictionary.",
    )
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--enc-max-seq-len", type=int, default=20000)
    parser.add_argument("--dec-max-seq-len", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--test-batch-size", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument(
        "--allow-full-pickle",
        action="store_true",
        help="Allow unpickling checkpoints that store a whole model object (weights_only=False can run arbitrary code). "
        "Required for the scTranslator releases, which store full models; use only for trusted files.",
    )
    return parser.parse_args()


def _extract_state_dict(payload: object) -> dict[str, torch.Tensor] | None:
    if not isinstance(payload, dict):
        return None
    for key in ("model_state_dict", "state_dict"):
        value = payload.get(key)
        if isinstance(value, dict) and all(isinstance(item, torch.Tensor) for item in value.values()):
            return value
    if payload and all(isinstance(item, torch.Tensor) for item in payload.values()):
        return payload
    return None


def _torch_load(path: Path, allow_full_pickle: bool = False) -> object:
    """``weights_only=True`` first; scTranslator releases store full model objects, which need unpickling. That
    fallback can run arbitrary code, so it requires ``allow_full_pickle`` (``--allow-full-pickle``; trusted files only)."""
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except (pickle.UnpicklingError, RuntimeError, AttributeError) as error:
        if not allow_full_pickle:
            raise pickle.UnpicklingError(
                f"{path} stores a pickled Python object, not plain tensors; unpickling it can run arbitrary code. "
                "If you trust this file, pass --allow-full-pickle."
            ) from error
        warnings.warn(
            f"{path} is not a plain state dict; unpickling it as a full model object. Only load trusted files.",
            RuntimeWarning,
            stacklevel=2,
        )
        return torch.load(path, map_location="cpu", weights_only=False)


def load_sctranslator_model(
    checkpoint: Path,
    base_checkpoint: Path | None,
    device: torch.device,
    allow_full_pickle: bool = False,
) -> torch.nn.Module:
    payload = _torch_load(checkpoint, allow_full_pickle=allow_full_pickle)
    if isinstance(payload, torch.nn.Module):
        return payload.to(device)

    state_dict = _extract_state_dict(payload)
    if state_dict is None:
        raise TypeError(f"Unsupported scTranslator checkpoint payload: {checkpoint}")
    if base_checkpoint is None:
        raise ValueError("--base-checkpoint is required when --checkpoint contains only model weights.")

    base_payload = _torch_load(base_checkpoint, allow_full_pickle=allow_full_pickle)
    if isinstance(base_payload, torch.nn.Module):
        model = base_payload
    elif isinstance(base_payload, dict) and isinstance(base_payload.get("model"), torch.nn.Module):
        model = base_payload["model"]
    else:
        raise TypeError(f"Base checkpoint must contain a complete model object: {base_checkpoint}")

    if state_dict and all(key.startswith("module.") for key in state_dict):
        state_dict = {key[len("module.") :]: value for key, value in state_dict.items()}
    model.load_state_dict(state_dict, strict=True)
    return model.to(device)


TRAIN_GENE_GROUP = "train_genes"
TEST_GENE_GROUP = "test_genes"


def find_chunk_pairs(data_dir: Path) -> dict[str, list[tuple[Path, Path]]]:
    """Chunk pairs (RNA, protein) exported by prepare_single_cell_sctranslator_data.py, by gene group:
    ``X_testcell_traingene_adata*`` (test cells x genes whose targets were used for fine-tuning) and
    ``X_testcell_testgene_adata_*`` (test cells x held-out genes)."""
    groups: dict[str, list[tuple[Path, Path]]] = {TRAIN_GENE_GROUP: [], TEST_GENE_GROUP: []}
    for rna_path in sorted(data_dir.glob("X_testcell_traingene_adata*.h5ad")):
        suffix = rna_path.stem.replace("X_testcell_traingene_adata", "")
        pro_path = data_dir / f"y_testcell_traingene_adata{suffix}.h5ad"
        if pro_path.exists():
            groups[TRAIN_GENE_GROUP].append((rna_path, pro_path))
    for rna_path in sorted(data_dir.glob("X_testcell_testgene_adata_*.h5ad")):
        suffix = rna_path.stem.replace("X_testcell_testgene_adata_", "")
        pro_path = data_dir / f"y_testcell_testgene_adata_{suffix}.h5ad"
        if pro_path.exists():
            groups[TEST_GENE_GROUP].append((rna_path, pro_path))
    return groups


def summarize_gene_means(truth: pd.Series, pred: pd.Series) -> dict[str, float]:
    """Metrics between per-gene mean truth and mean prediction (one value per gene)."""
    return {
        "count": int(len(truth)),
        "r2": float(r2_score(truth, pred)),
        "pearson_r": float(pearsonr(truth, pred)[0]),
        "spearman_r": float(spearmanr(truth, pred)[0]),
        "cosine_similarity": float(cosine_similarity(pred.values.reshape(1, -1), truth.values.reshape(1, -1))[0, 0]),
    }


def build_summary(group_means: dict[str, tuple[pd.Series, pd.Series]], seed: int) -> dict[str, object]:
    """Headline metrics on the held-out (test) genes only; training-gene metrics are reported separately under
    ``train_gene_metrics`` because those genes' targets were used to fine-tune the model."""
    if TEST_GENE_GROUP not in group_means:
        raise ValueError(
            "No test-gene chunks (X_testcell_testgene_adata_*.h5ad) found; the headline metric is computed on held-out "
            "genes only. Export them with prepare_single_cell_sctranslator_data.py --export-test-test-gene-chunks."
        )
    truth, pred = group_means[TEST_GENE_GROUP]
    summary: dict[str, object] = {
        **summarize_gene_means(truth, pred),
        "gene_group": TEST_GENE_GROUP,
        "seed": seed,
    }
    if TRAIN_GENE_GROUP in group_means:
        summary["train_gene_metrics"] = {
            **summarize_gene_means(*group_means[TRAIN_GENE_GROUP]),
            "note": "test cells x training genes; these genes' targets were used for fine-tuning (not held out)",
        }
    return summary


def main() -> None:
    import scanpy as sc

    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    model_dir = args.repo_root / "code" / "model"
    if str(model_dir) not in sys.path:
        sys.path.append(str(model_dir))
    from utils import SCDataset, fix_SCDataset, setup_seed, test  # type: ignore

    setup_seed(args.seed)
    setup_seed(args.seed + args.repeat)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = load_sctranslator_model(args.checkpoint, args.base_checkpoint, device, allow_full_pickle=args.allow_full_pickle)

    pair_groups = find_chunk_pairs(args.data_dir)
    if not any(pair_groups.values()):
        raise ValueError(f"No matching chunk pairs found in {args.data_dir}")

    rows = []
    means: dict[str, tuple[list[pd.Series], list[pd.Series]]] = {}
    for group, data_pairs in pair_groups.items():
        for rna_path, pro_path in data_pairs:
            rna_adata = sc.read_h5ad(rna_path)
            pro_adata = sc.read_h5ad(pro_path)
            dataset = fix_SCDataset(rna_adata, pro_adata, args.enc_max_seq_len, args.dec_max_seq_len)
            loader = torch.utils.data.DataLoader(
                dataset,
                batch_size=args.test_batch_size,
                shuffle=False,
                num_workers=0,
                pin_memory=torch.cuda.is_available(),
                drop_last=False,
            )
            test_loss, test_ccc, y_hat, y_true = test(model, device, loader)
            pred_df = pd.DataFrame(y_hat, columns=pro_adata.var.index.tolist())
            true_df = pd.DataFrame(y_true, columns=pro_adata.var.index.tolist())
            mean_pred = pred_df.mean(axis=0)
            mean_true = true_df.mean(axis=0)
            rows.append(
                {
                    "chunk": rna_path.name,
                    "gene_group": group,
                    **summarize_gene_means(mean_true, mean_pred),
                    "loss": float(test_loss),
                    "ccc": float(test_ccc),
                }
            )
            truths, preds = means.setdefault(group, ([], []))
            truths.append(mean_true)
            preds.append(mean_pred)

    group_means = {group: (pd.concat(t, axis=0), pd.concat(p, axis=0)) for group, (t, p) in means.items()}
    summary = build_summary(group_means, seed=args.seed)

    pd.DataFrame(rows).to_csv(args.output_dir / "chunk_metrics.csv", index=False)
    pd.concat(
        [
            pd.DataFrame({"gene": truth.index, "truth": truth.to_numpy(), "pred": pred.to_numpy(), "gene_group": group})
            for group, (truth, pred) in group_means.items()
        ],
        ignore_index=True,
    ).to_csv(args.output_dir / "combined_gene_means.csv", index=False)
    with open(args.output_dir / "summary_metrics.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
