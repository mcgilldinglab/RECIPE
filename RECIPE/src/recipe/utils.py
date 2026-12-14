from __future__ import annotations

import hashlib
import json
import os
import pickle
import random
import warnings
from pathlib import Path
from typing import Any, Mapping, Optional, Union

import numpy as np
import torch
from sklearn.metrics import r2_score


def set_seed(seed: int, deterministic: bool = True) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":16:8")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        try:
            torch.use_deterministic_algorithms(True)
        except Exception:
            pass
        torch.backends.cudnn.enabled = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def resolve_device(device_name: Optional[str] = None) -> torch.device:
    if device_name and device_name != "auto":
        return torch.device(device_name)
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def ensure_parent_dir(path: Union[str, Path]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def safe_r2(y_true: Any, y_pred: Any) -> float:
    y_true_np = np.asarray(y_true).reshape(-1)
    y_pred_np = np.asarray(y_pred).reshape(-1)
    if y_true_np.size < 2:
        return float("nan")
    if np.allclose(y_true_np, y_true_np[0]):
        return float("nan")
    return float(r2_score(y_true_np, y_pred_np))


def json_sanitize(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_sanitize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_sanitize(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_sanitize(value.tolist())
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        value = float(value)
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    return value


def remap_legacy_rbulk_state_dict(state_dict: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
    remapped: dict[str, Any] = {}
    renamed_keys: dict[str, str] = {}

    for key, value in state_dict.items():
        new_key = key
        if key.startswith("fc_paired."):
            new_key = f"fc_pause.{key[len('fc_paired.'):]}"
        elif key.startswith("encoder."):
            new_key = f"sequence_encoder.{key[len('encoder.'):]}"
        elif key.startswith("fc."):
            new_key = f"fusion.{key[len('fc.'):]}"
        elif key == "regressor.weight":
            new_key = "regressor.0.weight"
        elif key == "regressor.bias":
            new_key = "regressor.0.bias"

        remapped[new_key] = value
        if new_key != key:
            renamed_keys[key] = new_key

    return remapped, renamed_keys


def save_json(path: Union[str, Path], payload: dict[str, Any]) -> None:
    output_path = ensure_parent_dir(path)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(json_sanitize(payload), handle, indent=2, ensure_ascii=False, allow_nan=False)


def bundled_model_roots() -> list[Path]:
    """Directories whose checkpoints ship with RECIPE (the package ``models/`` folder and the configured model root)."""
    from .assets import MODEL_ROOT, REPO_ROOT

    roots = []
    for root in (REPO_ROOT / "models", MODEL_ROOT):
        resolved = Path(root).expanduser().resolve()
        if resolved not in roots:
            roots.append(resolved)
    return roots


def is_bundled_checkpoint(path: Union[str, Path]) -> bool:
    """True when ``path`` lies inside one of :func:`bundled_model_roots`."""
    resolved = Path(path).expanduser().resolve()
    for root in bundled_model_roots():
        try:
            resolved.relative_to(root)
            return True
        except ValueError:
            continue
    return False


def full_pickle_allowed(path: Union[str, Path], allow_full_pickle: bool = False) -> bool:
    """Full unpickling (``weights_only=False``) can run arbitrary code. It is allowed for the checkpoints bundled with
    RECIPE, and for any other file only when the caller opts in (``allow_full_pickle=True`` / ``--allow-full-pickle``)."""
    return bool(allow_full_pickle) or is_bundled_checkpoint(path)


def full_pickle_refused_message(path: Union[str, Path]) -> str:
    return (
        f"{path} is not a plain tensor checkpoint (loading it with weights_only=True failed); it stores a pickled Python "
        "object, and unpickling can run arbitrary code. Only files inside the bundled models directory are unpickled "
        "automatically. If you trust this file, pass allow_full_pickle=True (command line: --allow-full-pickle)."
    )


def load_torch_checkpoint(path: Union[str, Path], map_location: Any = "cpu", allow_full_pickle: bool = False) -> Any:
    """Load tensors only (``weights_only=True``). A checkpoint that stores a whole pickled object is unpickled
    (``weights_only=False``, with a warning) only when it is bundled with RECIPE or ``allow_full_pickle`` is True;
    otherwise a ``pickle.UnpicklingError`` explains how to opt in."""
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except (pickle.UnpicklingError, RuntimeError, AttributeError) as error:
        if not full_pickle_allowed(path, allow_full_pickle):
            raise pickle.UnpicklingError(full_pickle_refused_message(path)) from error
        warnings.warn(
            f"{path} is not a plain state dict; unpickling it as a full model object. Only load trusted files.",
            RuntimeWarning,
            stacklevel=3,
        )
        return torch.load(path, map_location=map_location, weights_only=False)


def state_fingerprint(state_dict: Mapping[str, Any]) -> str:
    """Short sha256 over the parameter names and values of a state dict (independent of file format)."""
    digest = hashlib.sha256()
    for key in sorted(state_dict):
        value = state_dict[key]
        digest.update(str(key).encode())
        if isinstance(value, torch.Tensor):
            digest.update(value.detach().cpu().contiguous().numpy().tobytes())
        else:
            digest.update(repr(value).encode())
    return digest.hexdigest()[:16]
