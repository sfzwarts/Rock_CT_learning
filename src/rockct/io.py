"""Input/output helpers for reconstructed greyscale volumes."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import tifffile

TIFF_SUFFIXES = {".tif", ".tiff"}


def _natural_key(path: Path) -> list[int | str]:
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", path.name)]


def discover_tiff_slices(path: str | Path) -> list[Path]:
    source = Path(path)
    if not source.is_dir():
        raise ValueError(f"Expected a directory of TIFF slices: {source}")
    files = [
        item for item in source.iterdir() if item.is_file() and item.suffix.lower() in TIFF_SUFFIXES
    ]
    files.sort(key=_natural_key)
    if not files:
        raise ValueError(f"No TIFF slices found in {source}")
    return files


def _validate_volume(volume: np.ndarray, source: Path) -> np.ndarray:
    array = np.asarray(volume)
    if array.ndim == 2:
        array = array[np.newaxis, ...]
    if array.ndim != 3:
        raise ValueError(
            f"Expected one greyscale ZYX volume, got shape {array.shape} from {source}"
        )
    if not np.issubdtype(array.dtype, np.number):
        raise ValueError(f"Expected numeric greyscale data, got dtype {array.dtype} from {source}")
    if 0 in array.shape:
        raise ValueError(f"Volume has an empty axis: {array.shape}")
    return array


def load_volume(path: str | Path) -> np.ndarray:
    """Load a ZYX volume from TIFF, a directory of TIFF slices, or NumPy."""

    source = Path(path)
    if source.is_dir():
        slices = discover_tiff_slices(source)
        first = np.asarray(tifffile.imread(slices[0]))
        if first.ndim != 2:
            raise ValueError(f"Directory inputs must contain 2D TIFF slices: {slices[0]}")
        volume = np.empty((len(slices), *first.shape), dtype=first.dtype)
        volume[0] = first
        for index, slice_path in enumerate(slices[1:], start=1):
            image = np.asarray(tifffile.imread(slice_path))
            if image.shape != first.shape or image.dtype != first.dtype:
                raise ValueError(
                    "All TIFF slices must have identical shape and dtype; "
                    f"expected {first.shape}/{first.dtype}, got {image.shape}/{image.dtype} "
                    f"at {slice_path}"
                )
            volume[index] = image
        return _validate_volume(volume, source)

    if not source.is_file():
        raise FileNotFoundError(source)
    if source.suffix.lower() in TIFF_SUFFIXES:
        return _validate_volume(np.asarray(tifffile.imread(source)), source)
    if source.suffix.lower() == ".npy":
        return _validate_volume(np.load(source, allow_pickle=False), source)
    raise ValueError(f"Unsupported volume format: {source.suffix or source}")


def save_tiff_volume(path: str | Path, volume: np.ndarray) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    array = _validate_volume(np.asarray(volume), destination)
    tifffile.imwrite(destination, array, photometric="minisblack", metadata={"axes": "ZYX"})
