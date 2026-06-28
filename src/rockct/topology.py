"""Topology and baseline morphology for binary 3D void space."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import asdict, dataclass
from itertools import product
from typing import Any

import numpy as np
from scipy import ndimage as ndi
from skimage.measure import euler_number


@dataclass(frozen=True)
class MorphologyMetrics:
    sample_voxels: int
    void_voxels: int
    porosity: float
    sample_volume_um3: float
    void_volume_um3: float
    internal_interface_area_um2: float
    specific_interface_area_per_mm: float
    euler_characteristic: int
    euler_density_per_mm3: float
    beta_0_components: int
    beta_1_tunnels: int
    beta_2_cavities: int
    largest_component_fraction: float
    percolates_z: bool
    percolates_y: bool
    percolates_x: bool
    void_connectivity: int = 26
    background_connectivity: int = 6

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _boundary_labels(labels: np.ndarray) -> set[int]:
    faces = (
        labels[0, :, :],
        labels[-1, :, :],
        labels[:, 0, :],
        labels[:, -1, :],
        labels[:, :, 0],
        labels[:, :, -1],
    )
    values = np.unique(np.concatenate([face.ravel() for face in faces]))
    return {int(value) for value in values if value != 0}


def _internal_interface_area(
    void: np.ndarray,
    sample: np.ndarray,
    spacing_zyx: tuple[float, float, float],
) -> float:
    area = 0.0
    for axis in range(3):
        left = [slice(None)] * 3
        right = [slice(None)] * 3
        left[axis] = slice(None, -1)
        right[axis] = slice(1, None)
        left_index = tuple(left)
        right_index = tuple(right)
        valid = sample[left_index] & sample[right_index]
        transitions = (void[left_index] != void[right_index]) & valid
        face_area = float(np.prod([spacing_zyx[i] for i in range(3) if i != axis]))
        area += float(np.count_nonzero(transitions)) * face_area
    return area


def _axis_percolates(void: np.ndarray, sample: np.ndarray, axis: int) -> bool:
    occupied = np.argwhere(sample)
    if occupied.size == 0:
        return False
    lower = int(occupied[:, axis].min())
    upper = int(occupied[:, axis].max())
    low_slice = [slice(None)] * 3
    high_slice = [slice(None)] * 3
    low_slice[axis] = lower
    high_slice[axis] = upper

    labels, _ = ndi.label(void, structure=ndi.generate_binary_structure(3, 3))
    low_labels = set(int(value) for value in np.unique(labels[tuple(low_slice)]) if value != 0)
    high_labels = set(int(value) for value in np.unique(labels[tuple(high_slice)]) if value != 0)
    return bool(low_labels & high_labels)


def compute_morphology(
    void_mask: np.ndarray,
    sample_mask: np.ndarray | None = None,
    *,
    voxel_size_um: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> MorphologyMetrics:
    """Calculate physical and topological metrics for a binary void phase.

    Digital-topology conventions use 26-neighbour void connectivity and its
    dual 6-neighbour background connectivity.
    """

    void = np.asarray(void_mask, dtype=bool)
    if void.ndim != 3:
        raise ValueError("void_mask must be a 3D array")
    sample = (
        np.ones(void.shape, dtype=bool)
        if sample_mask is None
        else np.asarray(sample_mask, dtype=bool)
    )
    if sample.shape != void.shape:
        raise ValueError("sample_mask and void_mask must have the same shape")
    void = void & sample

    sample_voxels = int(np.count_nonzero(sample))
    void_voxels = int(np.count_nonzero(void))
    if sample_voxels == 0:
        raise ValueError("sample_mask contains no voxels")

    spacing = tuple(float(value) for value in voxel_size_um)
    if len(spacing) != 3 or any(value <= 0 for value in spacing):
        raise ValueError("voxel_size_um must contain three positive values")
    voxel_volume = float(np.prod(spacing))
    sample_volume = sample_voxels * voxel_volume
    void_volume = void_voxels * voxel_volume

    void_structure = ndi.generate_binary_structure(3, 3)
    labels, beta_0 = ndi.label(void, structure=void_structure)
    sizes = np.bincount(labels.ravel())
    largest_fraction = (
        float(sizes[1:].max()) / void_voxels if void_voxels > 0 and sizes.size > 1 else 0.0
    )

    chi = int(euler_number(void, connectivity=3)) if void_voxels else 0

    # Cavities in the void phase are complement components that cannot reach
    # the array boundary. Six-connectivity is dual to 26-connected void.
    background = ~void
    background_labels, background_count = ndi.label(
        background,
        structure=ndi.generate_binary_structure(3, 1),
    )
    boundary = _boundary_labels(background_labels)
    beta_2 = int(background_count - len(boundary))
    beta_1 = int(beta_0 + beta_2 - chi)
    if beta_1 < 0:
        raise RuntimeError("inconsistent digital topology produced a negative beta_1")

    interface_area = _internal_interface_area(void, sample, spacing)
    specific_area = interface_area / sample_volume * 1000.0
    volume_mm3 = sample_volume / 1_000_000_000.0
    euler_density = float(chi / volume_mm3) if volume_mm3 > 0 else 0.0

    return MorphologyMetrics(
        sample_voxels=sample_voxels,
        void_voxels=void_voxels,
        porosity=void_voxels / sample_voxels,
        sample_volume_um3=sample_volume,
        void_volume_um3=void_volume,
        internal_interface_area_um2=interface_area,
        specific_interface_area_per_mm=specific_area,
        euler_characteristic=chi,
        euler_density_per_mm3=euler_density,
        beta_0_components=int(beta_0),
        beta_1_tunnels=beta_1,
        beta_2_cavities=beta_2,
        largest_component_fraction=largest_fraction,
        percolates_z=_axis_percolates(void, sample, 0),
        percolates_y=_axis_percolates(void, sample, 1),
        percolates_x=_axis_percolates(void, sample, 2),
    )


def _starts(length: int, window: int, stride: int) -> list[int]:
    if window <= 0 or stride <= 0:
        raise ValueError("window and stride values must be positive")
    if window >= length:
        return [0]
    starts = list(range(0, length - window + 1, stride))
    final = length - window
    if starts[-1] != final:
        starts.append(final)
    return starts


def iter_local_morphology(
    void_mask: np.ndarray,
    sample_mask: np.ndarray,
    *,
    voxel_size_um: tuple[float, float, float],
    window_zyx: tuple[int, int, int],
    stride_zyx: tuple[int, int, int] | None = None,
) -> Iterator[dict[str, Any]]:
    """Yield morphology records for sliding or tiled 3D windows."""

    void = np.asarray(void_mask, dtype=bool)
    sample = np.asarray(sample_mask, dtype=bool)
    if void.shape != sample.shape or void.ndim != 3:
        raise ValueError("void_mask and sample_mask must be matching 3D arrays")
    window = tuple(int(value) for value in window_zyx)
    stride = window if stride_zyx is None else tuple(int(value) for value in stride_zyx)
    if len(window) != 3 or len(stride) != 3:
        raise ValueError("window_zyx and stride_zyx must contain three values")

    starts_by_axis = [
        _starts(length, size, step)
        for length, size, step in zip(void.shape, window, stride, strict=True)
    ]
    for z, y, x in product(*starts_by_axis):
        stops = tuple(
            min(start + size, length)
            for start, size, length in zip((z, y, x), window, void.shape, strict=True)
        )
        slices = tuple(slice(start, stop) for start, stop in zip((z, y, x), stops, strict=True))
        local_sample = sample[slices]
        if not local_sample.any():
            continue
        metrics = compute_morphology(
            void[slices],
            local_sample,
            voxel_size_um=voxel_size_um,
        )
        record: dict[str, Any] = {
            "z_start": z,
            "y_start": y,
            "x_start": x,
            "z_stop": stops[0],
            "y_stop": stops[1],
            "x_stop": stops[2],
            "z_origin_um": z * voxel_size_um[0],
            "y_origin_um": y * voxel_size_um[1],
            "x_origin_um": x * voxel_size_um[2],
        }
        record.update(metrics.to_dict())
        yield record
