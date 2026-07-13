"""Paired LR/HR patch preparation for learned super-resolution."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from rockct.metadata import ScanMetadata
from rockct.segmentation import normalize_percentile


@dataclass(frozen=True)
class PatchDatasetReport:
    output_dir: str
    patch_count: int
    scale_zyx: tuple[int, int, int]
    patch_size_hr_yx: tuple[int, int]
    stride_hr_yx: tuple[int, int]
    context_slices: int
    low_shape_zyx: tuple[int, int, int]
    high_shape_zyx: tuple[int, int, int]
    common_high_shape_zyx: tuple[int, int, int]
    note: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def estimate_integer_scale(
    low_metadata: ScanMetadata,
    high_metadata: ScanMetadata,
    *,
    tolerance: float = 0.05,
) -> tuple[int, int, int]:
    """Estimate integer LR/HR scale from voxel sizes in Z, Y, X order."""

    ratios = np.asarray(low_metadata.voxel_size_um) / np.asarray(high_metadata.voxel_size_um)
    rounded = np.rint(ratios).astype(int)
    if np.any(rounded < 1):
        raise ValueError("low-resolution voxel size must be >= high-resolution voxel size")
    if not np.allclose(ratios, rounded, rtol=tolerance, atol=tolerance):
        raise ValueError(
            "voxel-size ratios are not close to integer scale factors; "
            f"got {ratios.tolist()}, rounded to {rounded.tolist()}"
        )
    return tuple(int(value) for value in rounded)


def _pair_starts(length: int, patch: int, stride: int) -> list[int]:
    if patch <= 0 or stride <= 0:
        raise ValueError("patch and stride values must be positive")
    if patch > length:
        return []
    starts = list(range(0, length - patch + 1, stride))
    if starts and starts[-1] != length - patch:
        starts.append(length - patch)
    return starts


def _context_indices(center: int, count: int, upper: int) -> list[int]:
    radius = count // 2
    return [min(max(center + offset, 0), upper - 1) for offset in range(-radius, radius + 1)]


def _validate_context_slices(context_slices: int) -> int:
    value = int(context_slices)
    if value < 1 or value % 2 == 0:
        raise ValueError("context_slices must be a positive odd integer")
    return value


def write_paired_patch_dataset(
    low_resolution: np.ndarray,
    high_resolution: np.ndarray,
    output_dir: str | Path,
    *,
    scale_zyx: tuple[int, int, int],
    patch_size_hr_yx: tuple[int, int] = (64, 64),
    stride_hr_yx: tuple[int, int] | None = None,
    z_stride_hr: int | None = None,
    context_slices: int = 1,
    max_patches: int | None = None,
    seed: int = 7,
) -> PatchDatasetReport:
    """Write normalized 2D/2.5D LR->HR patch pairs as ``.npz`` files.

    Each patch file stores:

    - ``lr`` with shape ``(context_slices, low_y, low_x)``
    - ``hr`` with shape ``(1, high_y, high_x)``

    The model therefore learns XY super-resolution. Z is represented by
    neighbouring LR slices as channels when ``context_slices > 1``.
    """

    low = np.asarray(low_resolution)
    high = np.asarray(high_resolution)
    if low.ndim != 3 or high.ndim != 3:
        raise ValueError("low_resolution and high_resolution must be 3D volumes")
    scale = tuple(int(value) for value in scale_zyx)
    if len(scale) != 3 or any(value < 1 for value in scale):
        raise ValueError("scale_zyx must contain three positive integers")
    patch_y, patch_x = (int(value) for value in patch_size_hr_yx)
    if patch_y % scale[1] or patch_x % scale[2]:
        raise ValueError("HR patch Y/X sizes must be divisible by Y/X scale factors")
    stride = patch_size_hr_yx if stride_hr_yx is None else tuple(int(v) for v in stride_hr_yx)
    if len(stride) != 2 or stride[0] <= 0 or stride[1] <= 0:
        raise ValueError("stride_hr_yx must contain two positive values")
    z_stride = int(z_stride_hr or scale[0])
    if z_stride <= 0:
        raise ValueError("z_stride_hr must be positive")
    context = _validate_context_slices(context_slices)

    common_high_shape = tuple(
        int(min(high.shape[axis], low.shape[axis] * scale[axis])) for axis in range(3)
    )
    if common_high_shape[1] < patch_y or common_high_shape[2] < patch_x:
        raise ValueError("common high-resolution field of view is smaller than one patch")

    high_slices = tuple(slice(0, length) for length in common_high_shape)
    high_norm = normalize_percentile(high[high_slices])
    common_low_shape = tuple(common_high_shape[axis] // scale[axis] for axis in range(3))
    low_norm = normalize_percentile(
        low[: common_low_shape[0], : common_low_shape[1], : common_low_shape[2]]
    )

    y_starts = _pair_starts(common_high_shape[1], patch_y, stride[0])
    x_starts = _pair_starts(common_high_shape[2], patch_x, stride[1])
    z_starts = list(range(0, common_high_shape[0], z_stride))
    candidates = [(z, y, x) for z in z_starts for y in y_starts for x in x_starts]
    if max_patches is not None and max_patches > 0 and len(candidates) > max_patches:
        rng = np.random.default_rng(seed)
        selection = rng.choice(len(candidates), size=int(max_patches), replace=False)
        candidates = [candidates[int(index)] for index in sorted(selection)]

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    lr_patch_y = patch_y // scale[1]
    lr_patch_x = patch_x // scale[2]
    for index, (z_hr, y_hr, x_hr) in enumerate(candidates):
        z_lr = min(z_hr // scale[0], low_norm.shape[0] - 1)
        y_lr = y_hr // scale[1]
        x_lr = x_hr // scale[2]
        context_z = _context_indices(z_lr, context, low_norm.shape[0])
        lr_patch = low_norm[
            context_z,
            y_lr : y_lr + lr_patch_y,
            x_lr : x_lr + lr_patch_x,
        ].astype(np.float32)
        hr_patch = high_norm[
            z_hr : z_hr + 1,
            y_hr : y_hr + patch_y,
            x_hr : x_hr + patch_x,
        ].astype(np.float32)
        if lr_patch.shape != (context, lr_patch_y, lr_patch_x) or hr_patch.shape != (
            1,
            patch_y,
            patch_x,
        ):
            continue
        patch_path = destination / f"patch_{index:06d}.npz"
        np.savez_compressed(
            patch_path,
            lr=lr_patch,
            hr=hr_patch,
            zyx_hr=np.asarray((z_hr, y_hr, x_hr), dtype=np.int32),
            zyx_lr=np.asarray((z_lr, y_lr, x_lr), dtype=np.int32),
        )
        records.append(
            {
                "patch": patch_path.name,
                "z_hr": z_hr,
                "y_hr": y_hr,
                "x_hr": x_hr,
                "z_lr": z_lr,
                "y_lr": y_lr,
                "x_lr": x_lr,
            }
        )

    manifest = destination / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = ["patch", "z_hr", "y_hr", "x_hr", "z_lr", "y_lr", "x_lr"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    return PatchDatasetReport(
        output_dir=str(destination),
        patch_count=len(records),
        scale_zyx=scale,
        patch_size_hr_yx=(patch_y, patch_x),
        stride_hr_yx=(int(stride[0]), int(stride[1])),
        context_slices=context,
        low_shape_zyx=tuple(int(value) for value in low.shape),
        high_shape_zyx=tuple(int(value) for value in high.shape),
        common_high_shape_zyx=common_high_shape,
        note=(
            "Patch intensities are robustly normalized to [0, 1]. "
            "Split train/validation by specimen or spatial block for serious studies."
        ),
    )
