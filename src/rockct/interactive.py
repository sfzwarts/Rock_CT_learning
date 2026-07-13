"""Optional napari-based interactive volume comparison."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from rockct.segmentation import normalize_percentile, segment_void
from rockct.superresolution import interpolate_volume


@dataclass(frozen=True)
class InteractiveComparisonData:
    low_resolution_display: np.ndarray
    upscaled: np.ndarray
    reference: np.ndarray
    absolute_error: np.ndarray
    void_comparison_labels: np.ndarray | None


def prepare_interactive_comparison(
    low_resolution: np.ndarray,
    upscaled: np.ndarray,
    reference: np.ndarray,
    *,
    include_segmentation: bool = True,
    mask_mode: str = "full",
) -> InteractiveComparisonData:
    """Align, normalize, and optionally segment volumes for an interactive viewer."""

    candidate = np.asarray(upscaled)
    truth = np.asarray(reference)
    low = np.asarray(low_resolution)
    if candidate.ndim != 3 or truth.ndim != 3 or candidate.shape != truth.shape:
        raise ValueError("upscaled and reference inputs must be matching 3D volumes")
    if low.ndim != 3:
        raise ValueError("low_resolution must be a 3D volume")

    low_display = normalize_percentile(interpolate_volume(low, truth.shape, order=1))
    candidate_display = normalize_percentile(candidate)
    truth_display = normalize_percentile(truth)
    absolute_error = np.abs(candidate_display - truth_display)

    comparison_labels: np.ndarray | None = None
    if include_segmentation:
        candidate_segmentation = segment_void(candidate, mask_mode=mask_mode)
        truth_segmentation = segment_void(truth, mask_mode=mask_mode)
        common_sample = candidate_segmentation.sample_mask & truth_segmentation.sample_mask
        candidate_void = candidate_segmentation.void_mask & common_sample
        truth_void = truth_segmentation.void_mask & common_sample
        comparison_labels = np.zeros(truth.shape, dtype=np.uint8)
        comparison_labels[truth_void & candidate_void] = 1
        comparison_labels[truth_void & ~candidate_void] = 2
        comparison_labels[candidate_void & ~truth_void] = 3

    return InteractiveComparisonData(
        low_resolution_display=low_display,
        upscaled=candidate_display,
        reference=truth_display,
        absolute_error=absolute_error,
        void_comparison_labels=comparison_labels,
    )


def populate_napari_viewer(
    viewer: Any,
    data: InteractiveComparisonData,
    *,
    scale_zyx: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> None:
    """Add RockCT comparison layers to an existing napari viewer."""

    scale = tuple(float(value) for value in scale_zyx)
    if len(scale) != 3 or any(value <= 0 for value in scale):
        raise ValueError("scale_zyx must contain three positive values")

    viewer.add_image(
        data.reference,
        name="HR reference",
        colormap="gray",
        contrast_limits=(0.0, 1.0),
        scale=scale,
    )
    viewer.add_image(
        data.upscaled,
        name="Upscaled candidate",
        colormap="gray",
        contrast_limits=(0.0, 1.0),
        scale=scale,
        visible=False,
    )
    viewer.add_image(
        data.low_resolution_display,
        name="LR (linear display)",
        colormap="gray",
        contrast_limits=(0.0, 1.0),
        scale=scale,
        visible=False,
    )
    error_limit = max(float(np.percentile(data.absolute_error, 99.0)), 1e-6)
    viewer.add_image(
        data.absolute_error,
        name="Absolute normalized error",
        colormap="inferno",
        contrast_limits=(0.0, error_limit),
        scale=scale,
        visible=False,
    )
    if data.void_comparison_labels is not None:
        viewer.add_labels(
            data.void_comparison_labels,
            name="Void comparison: 1=both, 2=missed, 3=extra",
            scale=scale,
            opacity=0.55,
            visible=False,
        )

    viewer.dims.set_current_step(0, data.reference.shape[0] // 2)
    viewer.dims.ndisplay = 2


def launch_napari_comparison(
    data: InteractiveComparisonData,
    *,
    scale_zyx: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> None:
    """Open the blocking napari event loop with RockCT comparison layers."""

    try:
        import napari
    except ImportError as error:
        raise RuntimeError(
            "napari is not installed; run: python -m pip install -e '.[viz]'"
        ) from error

    viewer = napari.Viewer(title="RockCT — LR / SR / HR comparison")
    populate_napari_viewer(viewer, data, scale_zyx=scale_zyx)
    napari.run()
