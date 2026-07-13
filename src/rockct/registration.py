"""Registration helpers for paired and time-lapse CT volumes."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy import ndimage as ndi
from skimage.registration import phase_cross_correlation

from rockct.segmentation import normalize_percentile
from rockct.superresolution import interpolate_volume


@dataclass(frozen=True)
class RegistrationResult:
    shift_zyx_voxels: tuple[float, float, float]
    error: float
    phase_difference: float
    fixed_shape_zyx: tuple[int, int, int]
    moving_shape_zyx: tuple[int, int, int]
    note: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def estimate_translation(
    fixed: np.ndarray,
    moving: np.ndarray,
    *,
    upsample_factor: int = 10,
) -> RegistrationResult:
    """Estimate a translation that maps ``moving`` onto ``fixed``.

    Both inputs must already be sampled on the same voxel grid. Use
    ``register_pair_to_high_grid`` when LR and HR data differ in voxel size.
    """

    fixed_array = np.asarray(fixed)
    moving_array = np.asarray(moving)
    if fixed_array.shape != moving_array.shape or fixed_array.ndim != 3:
        raise ValueError("fixed and moving volumes must be matching 3D arrays")
    shift, error, phase = phase_cross_correlation(
        normalize_percentile(fixed_array),
        normalize_percentile(moving_array),
        upsample_factor=int(upsample_factor),
    )
    return RegistrationResult(
        shift_zyx_voxels=tuple(float(value) for value in shift),
        error=float(error),
        phase_difference=float(phase),
        fixed_shape_zyx=tuple(int(value) for value in fixed_array.shape),
        moving_shape_zyx=tuple(int(value) for value in moving_array.shape),
        note="Shift is the translation to apply to the moving image in fixed-grid voxels.",
    )


def apply_translation(
    volume: np.ndarray,
    shift_zyx: tuple[float, float, float],
    *,
    order: int = 1,
) -> np.ndarray:
    """Apply a sub-voxel translation to a 3D volume."""

    if len(shift_zyx) != 3:
        raise ValueError("shift_zyx must contain three values")
    if order not in {0, 1, 3}:
        raise ValueError("order must be 0, 1, or 3")
    translated = ndi.shift(
        np.asarray(volume),
        shift=tuple(float(value) for value in shift_zyx),
        order=order,
        mode="nearest",
        prefilter=order > 1,
    )
    return translated.astype(np.asarray(volume).dtype, copy=False)


def register_pair_to_high_grid(
    low_resolution: np.ndarray,
    high_resolution: np.ndarray,
    *,
    upsample_factor: int = 10,
    shift_order: int = 1,
) -> tuple[np.ndarray, np.ndarray, RegistrationResult]:
    """Resample LR to the HR grid and rigidly translate HR onto it.

    Returns ``(low_on_high_grid, registered_high, registration_report)``.
    The output is a preparation step, not a substitute for visually checking
    that the paired scans truly cover the same physical region.
    """

    high = np.asarray(high_resolution)
    if high.ndim != 3:
        raise ValueError("high_resolution must be a 3D volume")
    low_on_high_grid = interpolate_volume(
        np.asarray(low_resolution),
        tuple(int(value) for value in high.shape),
        order=1,
    )
    registration = estimate_translation(
        low_on_high_grid,
        high,
        upsample_factor=upsample_factor,
    )
    registered_high = apply_translation(
        high,
        registration.shift_zyx_voxels,
        order=shift_order,
    )
    return low_on_high_grid.astype(np.float32), registered_high, registration

