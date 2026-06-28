"""Auditable interpolation and comparison baselines for super-resolution."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from skimage.transform import resize

from rockct.segmentation import normalize_percentile


@dataclass(frozen=True)
class ImageComparison:
    mean_absolute_error: float
    root_mean_squared_error: float
    peak_signal_to_noise_ratio_db: float
    structural_similarity: float
    normalization: str = "independent 0.5th-99.5th percentile scaling"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def interpolate_volume(
    volume: np.ndarray,
    target_shape: tuple[int, int, int],
    *,
    order: int = 3,
) -> np.ndarray:
    """Resize a ZYX volume with linear (1) or cubic (3) interpolation."""

    if len(target_shape) != 3 or any(length <= 0 for length in target_shape):
        raise ValueError("target_shape must contain three positive dimensions")
    if order not in {1, 3}:
        raise ValueError("interpolation order must be 1 (linear) or 3 (cubic)")
    return resize(
        np.asarray(volume),
        output_shape=target_shape,
        order=order,
        mode="reflect",
        anti_aliasing=False,
        preserve_range=True,
    ).astype(np.float32)


def compare_images(reference: np.ndarray, candidate: np.ndarray) -> ImageComparison:
    """Compare matching volumes after independent robust normalization."""

    if reference.shape != candidate.shape:
        raise ValueError("reference and candidate must have matching shapes")
    reference_normalized = normalize_percentile(reference)
    candidate_normalized = normalize_percentile(candidate)
    residual = candidate_normalized - reference_normalized
    mean_squared_error = float(np.mean(residual**2))
    psnr = (
        float("inf")
        if mean_squared_error == 0.0
        else float(
            peak_signal_noise_ratio(reference_normalized, candidate_normalized, data_range=1.0)
        )
    )
    return ImageComparison(
        mean_absolute_error=float(np.mean(np.abs(residual))),
        root_mean_squared_error=float(np.sqrt(mean_squared_error)),
        peak_signal_to_noise_ratio_db=psnr,
        structural_similarity=float(
            structural_similarity(reference_normalized, candidate_normalized, data_range=1.0)
        ),
    )


def compare_binary_masks(reference: np.ndarray, candidate: np.ndarray) -> dict[str, float]:
    """Calculate overlap metrics for two matching binary masks."""

    first = np.asarray(reference, dtype=bool)
    second = np.asarray(candidate, dtype=bool)
    if first.shape != second.shape:
        raise ValueError("reference and candidate masks must have matching shapes")
    intersection = int(np.count_nonzero(first & second))
    first_count = int(np.count_nonzero(first))
    second_count = int(np.count_nonzero(second))
    union = int(np.count_nonzero(first | second))
    denominator = first_count + second_count
    return {
        "dice": 2.0 * intersection / denominator if denominator else 1.0,
        "intersection_over_union": intersection / union if union else 1.0,
        "reference_void_voxels": float(first_count),
        "candidate_void_voxels": float(second_count),
    }
