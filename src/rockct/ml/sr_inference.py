"""Inference helpers for locally trained RockCT SR models."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from rockct.ml.sr_models import build_torch_sr_model
from rockct.segmentation import normalize_percentile
from rockct.superresolution import interpolate_volume


def _import_torch_inference() -> Any:
    try:
        import torch
    except ModuleNotFoundError as error:  # pragma: no cover - optional dependency
        raise RuntimeError(
            "PyTorch is required for `rockct sr-infer`. Install it with "
            "`python -m pip install -e '.[ml]'` first."
        ) from error
    return torch


def _select_device(torch: Any, requested: str) -> Any:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _context_indices(center: int, count: int, upper: int) -> list[int]:
    radius = count // 2
    return [min(max(center + offset, 0), upper - 1) for offset in range(-radius, radius + 1)]


def infer_sr_volume(
    low_resolution: np.ndarray,
    checkpoint_path: str | Path,
    *,
    target_shape: tuple[int, int, int] | None = None,
    device: str = "auto",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply a locally trained 2D/2.5D SR model to a full LR volume."""

    torch = _import_torch_inference()
    selected_device = _select_device(torch, device)
    checkpoint = torch.load(
        checkpoint_path,
        map_location=selected_device,
        weights_only=False,
    )
    model_key = checkpoint["model_key"]
    model_kwargs = dict(checkpoint["model_kwargs"])
    model = build_torch_sr_model(model_key, **model_kwargs).to(selected_device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    low = normalize_percentile(np.asarray(low_resolution))
    context = int(model_kwargs.get("in_channels", 1))
    scale_xy = int(model_kwargs.get("scale", 1))
    predicted_slices: list[np.ndarray] = []
    with torch.no_grad():
        for z_index in range(low.shape[0]):
            indices = _context_indices(z_index, context, low.shape[0])
            patch = low[indices].astype(np.float32)
            tensor = torch.from_numpy(patch[None, ...]).to(selected_device)
            prediction = model(tensor).detach().cpu().numpy()[0, 0]
            predicted_slices.append(prediction.astype(np.float32))

    candidate = np.stack(predicted_slices, axis=0)
    default_shape = (low.shape[0], low.shape[1] * scale_xy, low.shape[2] * scale_xy)
    if candidate.shape != default_shape:
        candidate = interpolate_volume(candidate, default_shape, order=1)
    if target_shape is not None and tuple(target_shape) != candidate.shape:
        candidate = interpolate_volume(
            candidate,
            tuple(int(value) for value in target_shape),
            order=1,
        )

    report = {
        "checkpoint": str(checkpoint_path),
        "model_key": model_key,
        "model_kwargs": model_kwargs,
        "input_shape_zyx": list(np.asarray(low_resolution).shape),
        "output_shape_zyx": list(candidate.shape),
        "device": str(selected_device),
        "normalization": "input percentile-normalized to [0, 1]; output is float32 [model scale]",
        "warning": (
            "This inference path applies a 2D/2.5D model slice-by-slice. "
            "Validate Z-continuity and topology before interpreting cracks."
        ),
    }
    return candidate.astype(np.float32), report
