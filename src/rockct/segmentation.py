"""Conservative baseline segmentation for rock and void phases."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu


@dataclass(frozen=True)
class SegmentationResult:
    void_mask: np.ndarray
    sample_mask: np.ndarray
    threshold_normalized: float
    normalization_percentiles: tuple[float, float]
    void_is_dark: bool
    mask_mode: str


def normalize_percentile(
    volume: np.ndarray,
    percentiles: tuple[float, float] = (0.5, 99.5),
) -> np.ndarray:
    """Clip robust percentiles and return float32 values in [0, 1]."""

    low_percentile, high_percentile = percentiles
    if not 0 <= low_percentile < high_percentile <= 100:
        raise ValueError("normalization percentiles must satisfy 0 <= low < high <= 100")
    finite = np.asarray(volume)[np.isfinite(volume)]
    if finite.size == 0:
        raise ValueError("volume contains no finite values")
    low, high = np.percentile(finite, [low_percentile, high_percentile])
    if high <= low:
        raise ValueError("volume has no usable intensity range after percentile clipping")
    normalized = (np.asarray(volume, dtype=np.float32) - np.float32(low)) / np.float32(high - low)
    return np.clip(normalized, 0.0, 1.0)


def _largest_component(mask: np.ndarray) -> np.ndarray:
    labels, count = ndi.label(mask)
    if count == 0:
        return np.zeros_like(mask, dtype=bool)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return labels == int(np.argmax(sizes))


def estimate_sample_mask(
    normalized: np.ndarray, solid_threshold: float | None = None
) -> np.ndarray:
    """Estimate a specimen cross-section independently in every Z slice.

    This is intended for approximately cylindrical specimens surrounded by
    air. Every result must still be visually inspected.
    """

    threshold = float(threshold_otsu(normalized)) if solid_threshold is None else solid_threshold
    solid_seed = normalized > threshold
    sample_mask = np.zeros_like(solid_seed, dtype=bool)
    structure = ndi.generate_binary_structure(2, 2)
    for z_index, seed_slice in enumerate(solid_seed):
        closed = ndi.binary_closing(seed_slice, structure=structure, iterations=3)
        component = _largest_component(closed)
        if component.any():
            sample_mask[z_index] = ndi.binary_fill_holes(component)

    # Smooth only along Z enough to suppress a single failed slice while
    # preserving the measured lateral boundary.
    sample_mask = ndi.binary_closing(
        sample_mask,
        structure=np.ones((3, 1, 1), dtype=bool),
        iterations=1,
    )
    if not sample_mask.any():
        raise ValueError("automatic sample-mask estimation found no specimen")
    return sample_mask


def segment_void(
    volume: np.ndarray,
    *,
    threshold: float | None = None,
    void_is_dark: bool = True,
    mask_mode: str = "auto",
    normalization_percentiles: tuple[float, float] = (0.5, 99.5),
) -> SegmentationResult:
    """Segment one greyscale volume into sample and binary void masks.

    ``threshold`` is expressed on the normalized [0, 1] scale. If omitted,
    Otsu's method is applied to greyscale values inside the sample mask.
    """

    normalized = normalize_percentile(volume, normalization_percentiles)
    if mask_mode == "auto":
        sample_mask = estimate_sample_mask(normalized)
    elif mask_mode == "full":
        sample_mask = np.ones(normalized.shape, dtype=bool)
    else:
        raise ValueError("mask_mode must be 'auto' or 'full'")

    sample_values = normalized[sample_mask]
    if sample_values.size == 0:
        raise ValueError("sample mask contains no voxels")
    selected_threshold = (
        float(threshold_otsu(sample_values)) if threshold is None else float(threshold)
    )
    if not 0.0 <= selected_threshold <= 1.0:
        raise ValueError("threshold must lie on the normalized [0, 1] scale")

    phase = normalized <= selected_threshold if void_is_dark else normalized >= selected_threshold
    void_mask = np.asarray(phase & sample_mask, dtype=bool)
    return SegmentationResult(
        void_mask=void_mask,
        sample_mask=sample_mask,
        threshold_normalized=selected_threshold,
        normalization_percentiles=normalization_percentiles,
        void_is_dark=void_is_dark,
        mask_mode=mask_mode,
    )
