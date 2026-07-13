"""Reproducible synthetic volumes for smoke tests and tutorials."""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi


def make_synthetic_rock(
    shape: tuple[int, int, int] = (64, 96, 96),
    *,
    seed: int = 7,
) -> tuple[np.ndarray, np.ndarray]:
    """Create uint16 greyscale rock with pores and a connected thin crack."""

    if len(shape) != 3 or any(length < 16 for length in shape):
        raise ValueError("shape must contain three dimensions of at least 16 voxels")
    rng = np.random.default_rng(seed)
    zz, yy, xx = np.indices(shape)
    void = np.zeros(shape, dtype=bool)

    minimum = min(shape)
    for _ in range(14):
        center = np.array([rng.integers(6, length - 6) for length in shape])
        minimum_radius = max(1.5, minimum * 0.035)
        maximum_radius = max(minimum_radius + 0.5, minimum * 0.09)
        radius = float(rng.uniform(minimum_radius, maximum_radius))
        distance_squared = (zz - center[0]) ** 2 + (yy - center[1]) ** 2 + (xx - center[2]) ** 2
        void |= distance_squared <= radius**2

    # A slightly curved, sheet-like void represents an opened fracture and
    # intentionally intersects some of the equant pores.
    crack_center = shape[2] * 0.48 + 0.12 * (yy - shape[1] / 2)
    crack = (
        (np.abs(xx - crack_center) <= 1.25)
        & (zz > shape[0] * 0.15)
        & (zz < shape[0] * 0.85)
        & (yy > shape[1] * 0.15)
        & (yy < shape[1] * 0.85)
    )
    void |= crack

    greyscale = np.full(shape, 42_000.0, dtype=np.float32)
    # Low-frequency solid texture gives future registration tests something
    # to correlate without changing the true phase mask.
    texture = ndi.gaussian_filter(rng.normal(0.0, 1.0, size=shape), sigma=3.0)
    texture /= max(float(texture.std()), 1e-6)
    greyscale += texture.astype(np.float32) * 2_500.0
    greyscale[void] = 5_000.0
    greyscale += rng.normal(0.0, 900.0, size=shape).astype(np.float32)
    return np.clip(greyscale, 0, np.iinfo(np.uint16).max).astype(np.uint16), void


def downsample_mean(volume: np.ndarray, scale: int = 2) -> np.ndarray:
    """Block-average a 3D array by an integer isotropic scale."""

    if scale < 2:
        raise ValueError("scale must be at least 2")
    array = np.asarray(volume)
    trimmed_shape = tuple((length // scale) * scale for length in array.shape)
    trimmed = array[tuple(slice(0, length) for length in trimmed_shape)]
    z, y, x = trimmed.shape
    reduced = trimmed.reshape(
        z // scale,
        scale,
        y // scale,
        scale,
        x // scale,
        scale,
    ).mean(axis=(1, 3, 5))
    return np.rint(reduced).astype(array.dtype)
