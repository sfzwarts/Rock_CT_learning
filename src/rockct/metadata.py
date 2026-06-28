"""Small, explicit metadata model for reconstructed CT volumes."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


def _positive_triplet(
    values: tuple[float, float, float] | list[float],
) -> tuple[float, float, float]:
    if len(values) != 3:
        raise ValueError("voxel_size_um must contain exactly three values in Z, Y, X order")
    triplet = tuple(float(value) for value in values)
    if any(value <= 0 for value in triplet):
        raise ValueError("voxel_size_um values must all be positive")
    return triplet  # type: ignore[return-value]


@dataclass(frozen=True)
class ScanMetadata:
    """Physical and acquisition metadata for one reconstructed volume.

    Only ``sample_id`` and ``voxel_size_um`` are compulsory. Unknown values
    remain ``None`` rather than being guessed.
    """

    sample_id: str
    voxel_size_um: tuple[float, float, float]
    scan_id: str | None = None
    timepoint: str | None = None
    load_value: float | None = None
    load_unit: str | None = None
    rock_type: str | None = None
    scanner: str | None = None
    exposure_ms: float | None = None
    tube_voltage_kv: float | None = None
    tube_current_ua: float | None = None
    projection_count: int | None = None
    reconstruction_method: str | None = None
    notes: str | None = None
    schema_version: str = "0.1"

    def __post_init__(self) -> None:
        if not self.sample_id.strip():
            raise ValueError("sample_id cannot be empty")
        object.__setattr__(self, "voxel_size_um", _positive_triplet(self.voxel_size_um))
        if self.projection_count is not None and self.projection_count <= 0:
            raise ValueError("projection_count must be positive when provided")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ScanMetadata:
        values = dict(data)
        values["voxel_size_um"] = _positive_triplet(values["voxel_size_um"])
        return cls(**values)

    @classmethod
    def from_json(cls, path: str | Path) -> ScanMetadata:
        source = Path(path)
        with source.open(encoding="utf-8") as handle:
            data = json.load(handle)
        if not isinstance(data, dict):
            raise ValueError(f"Metadata must be a JSON object: {source}")
        return cls.from_dict(data)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["voxel_size_um"] = list(self.voxel_size_um)
        return data

    def to_json(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, indent=2)
            handle.write("\n")

    def physical_extent_um(self, shape_zyx: tuple[int, int, int]) -> tuple[float, float, float]:
        if len(shape_zyx) != 3:
            raise ValueError("shape_zyx must be a 3D shape")
        return tuple(
            float(length) * spacing
            for length, spacing in zip(shape_zyx, self.voxel_size_um, strict=True)
        )  # type: ignore[return-value]
