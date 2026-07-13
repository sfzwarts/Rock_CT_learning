"""Crack-candidate tracking from aligned binary void/crack masks.

The baseline here is deliberately conservative:

1. If the user provides crack masks, track those directly.
2. If the user provides only void masks, treat *newly opened void space* as the
   crack-initiation/propagation signal and accumulate it through time.

This does not replace a trained pore/crack classifier. It gives us a usable
physics-facing scaffold now, while leaving a clean hand-off point for a U-Net
or other classifier trained on manually labelled cracks later.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy import ndimage as ndi

from rockct.topology import compute_morphology


@dataclass(frozen=True)
class CrackTrackingResult:
    track_label_volumes: tuple[np.ndarray, ...]
    object_records: tuple[dict[str, Any], ...]
    event_records: tuple[dict[str, Any], ...]
    global_records: tuple[dict[str, Any], ...]
    options: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "object_count": len(self.object_records),
            "timepoint_count": len(self.track_label_volumes),
            "options": self.options,
            "objects": list(self.object_records),
            "events": list(self.event_records),
            "global_morphology": list(self.global_records),
        }


@dataclass(frozen=True)
class ComponentShape:
    voxel_count: int
    bbox_start_zyx: tuple[int, int, int]
    bbox_stop_zyx: tuple[int, int, int]
    bbox_lengths_voxels_zyx: tuple[int, int, int]
    centroid_voxels_zyx: tuple[float, float, float]
    elongation_bbox: float
    principal_length_voxels: float
    principal_width_voxels: float
    principal_thickness_voxels: float
    thinness_ratio: float
    planarity_proxy: float
    linearity_proxy: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _structure() -> np.ndarray:
    return ndi.generate_binary_structure(3, 3)


def _as_bool_volume(volume: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(volume, dtype=bool)
    if array.ndim != 3:
        raise ValueError(f"{name} must be a 3D volume")
    if 0 in array.shape:
        raise ValueError(f"{name} contains an empty axis")
    return array


def _validate_sequence(
    volumes: list[np.ndarray] | tuple[np.ndarray, ...],
) -> tuple[np.ndarray, ...]:
    if len(volumes) < 1:
        raise ValueError("at least one timepoint is required")
    masks = tuple(_as_bool_volume(volume, "void mask") for volume in volumes)
    shape = masks[0].shape
    if any(mask.shape != shape for mask in masks):
        raise ValueError("all timepoint masks must have the same shape; register/crop them first")
    return masks


def _dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return np.asarray(mask, dtype=bool)
    return ndi.binary_dilation(mask, structure=_structure(), iterations=int(radius))


def _remove_small_components(mask: np.ndarray, min_voxels: int) -> np.ndarray:
    binary = np.asarray(mask, dtype=bool)
    if min_voxels <= 1:
        return binary
    labels, count = ndi.label(binary, structure=_structure())
    if count == 0:
        return np.zeros_like(binary, dtype=bool)
    sizes = np.bincount(labels.ravel())
    keep = np.flatnonzero(sizes >= int(min_voxels))
    keep = keep[keep != 0]
    if keep.size == 0:
        return np.zeros_like(binary, dtype=bool)
    return np.isin(labels, keep)


def _component_shape(labels: np.ndarray, label: int) -> ComponentShape:
    coords = np.argwhere(labels == label)
    if coords.size == 0:
        raise ValueError(f"label {label} is not present")
    starts = tuple(int(value) for value in coords.min(axis=0))
    stops = tuple(int(value) + 1 for value in coords.max(axis=0))
    lengths = tuple(stop - start for start, stop in zip(starts, stops, strict=True))
    centroid = tuple(float(value) for value in coords.mean(axis=0))
    minimum_length = max(1, min(lengths))
    elongation = float(max(lengths) / minimum_length)
    centered = coords.astype(float) - np.asarray(centroid)
    if coords.shape[0] > 1:
        eigenvalues = np.linalg.eigvalsh(np.cov(centered, rowvar=False))
        eigenvalues = np.sort(np.clip(eigenvalues, 0.0, None))[::-1]
    else:
        eigenvalues = np.zeros(3, dtype=float)
    # Four standard deviations gives an intuitive full-width proxy for a
    # roughly ellipsoidal component, while preserving relative shape.
    principal = 4.0 * np.sqrt(eigenvalues)
    principal_length = float(max(principal[0], 1e-9))
    principal_width = float(principal[1])
    principal_thickness = float(principal[2])
    thinness_ratio = float(principal_thickness / principal_length)
    planarity = float((principal_width - principal_thickness) / principal_length)
    linearity = float((principal_length - principal_width) / principal_length)
    return ComponentShape(
        voxel_count=int(coords.shape[0]),
        bbox_start_zyx=starts,
        bbox_stop_zyx=stops,
        bbox_lengths_voxels_zyx=lengths,
        centroid_voxels_zyx=centroid,
        elongation_bbox=elongation,
        principal_length_voxels=principal_length,
        principal_width_voxels=principal_width,
        principal_thickness_voxels=principal_thickness,
        thinness_ratio=thinness_ratio,
        planarity_proxy=planarity,
        linearity_proxy=linearity,
    )


def crack_like_components(
    void_mask: np.ndarray,
    sample_mask: np.ndarray | None = None,
    *,
    min_voxels: int = 8,
    min_elongation: float = 3.0,
) -> np.ndarray:
    """Return a simple shape-based initial crack guess.

    This is only meant for the first timepoint when no previous scan exists.
    In porous rocks, connected pore networks can make shape-only crack
    discrimination unreliable; supervised pore/crack labels are preferable.
    """

    void = _as_bool_volume(void_mask, "void_mask")
    sample = np.ones(void.shape, dtype=bool) if sample_mask is None else _as_bool_volume(
        sample_mask,
        "sample_mask",
    )
    if sample.shape != void.shape:
        raise ValueError("sample_mask must match void_mask")
    labels, count = ndi.label(void & sample, structure=_structure())
    keep = np.zeros(count + 1, dtype=bool)
    for label in range(1, count + 1):
        shape = _component_shape(labels, label)
        keep[label] = (
            shape.voxel_count >= int(min_voxels)
            and shape.elongation_bbox >= float(min_elongation)
        )
    return keep[labels]


def newly_opened_void(
    previous_void: np.ndarray,
    current_void: np.ndarray,
    *,
    boundary_tolerance_voxels: int = 0,
    min_new_voxels: int = 4,
) -> np.ndarray:
    """Return new void space between two aligned timepoints."""

    previous = _as_bool_volume(previous_void, "previous_void")
    current = _as_bool_volume(current_void, "current_void")
    if previous.shape != current.shape:
        raise ValueError("previous_void and current_void must have matching shapes")
    stable_previous = _dilate(previous, boundary_tolerance_voxels)
    growth = current & ~stable_previous
    return _remove_small_components(growth, min_new_voxels)


def _linked_track_ids(
    previous_track_labels: np.ndarray | None,
    component: np.ndarray,
    *,
    link_radius_voxels: int,
) -> tuple[int, ...]:
    if previous_track_labels is None:
        return ()
    search_region = _dilate(component, link_radius_voxels)
    values = np.unique(previous_track_labels[search_region])
    return tuple(sorted(int(value) for value in values if value != 0))


def _status_for_component(
    linked_ids: tuple[int, ...],
    *,
    has_new_growth: bool,
) -> str:
    if not linked_ids:
        return "new"
    if len(linked_ids) > 1:
        return "merged"
    return "growing" if has_new_growth else "continuing"


def _component_record(
    *,
    labels: np.ndarray,
    label: int,
    time_index: int,
    track_id: int,
    linked_previous_track_ids: tuple[int, ...],
    status: str,
    growth_mask: np.ndarray,
    sample_mask: np.ndarray,
    voxel_size_um: tuple[float, float, float],
) -> dict[str, Any]:
    component = labels == label
    shape = _component_shape(labels, label)
    starts = shape.bbox_start_zyx
    stops = shape.bbox_stop_zyx
    slices = tuple(slice(start, stop) for start, stop in zip(starts, stops, strict=True))
    local_component = component[slices]
    local_sample = sample_mask[slices]
    morphology = compute_morphology(
        local_component,
        local_sample,
        voxel_size_um=voxel_size_um,
    )
    centroid_um = tuple(
        shape.centroid_voxels_zyx[axis] * voxel_size_um[axis] for axis in range(3)
    )
    record: dict[str, Any] = {
        "time_index": int(time_index),
        "track_id": int(track_id),
        "component_label": int(label),
        "status": status,
        "linked_previous_track_ids": ";".join(str(value) for value in linked_previous_track_ids),
        "new_void_voxels": int(np.count_nonzero(component & growth_mask)),
        "centroid_um_zyx": ";".join(f"{value:.6g}" for value in centroid_um),
    }
    record.update(shape.to_dict())
    record.update(morphology.to_dict())
    return record


def _mark_split_records(records: list[dict[str, Any]]) -> None:
    by_previous = Counter()
    for record in records:
        linked = [
            int(value)
            for value in str(record["linked_previous_track_ids"]).split(";")
            if value
        ]
        if len(linked) == 1:
            by_previous[linked[0]] += 1
    split_previous_ids = {track_id for track_id, count in by_previous.items() if count > 1}
    for record in records:
        linked = [
            int(value)
            for value in str(record["linked_previous_track_ids"]).split(";")
            if value
        ]
        if len(linked) == 1 and linked[0] in split_previous_ids:
            record["status"] = "split"


def _event_type(record: dict[str, Any]) -> str:
    status = str(record["status"])
    time_index = int(record["time_index"])
    if status == "merged":
        return "crack_coalescence"
    if status == "split":
        return "crack_branching_or_split"
    if status == "growing":
        return "crack_propagation"
    if status == "new" and time_index > 0:
        return "crack_initiation"
    if status == "new":
        return "initial_crack_candidate"
    return "stable_crack_candidate"


def _evidence_score(record: dict[str, Any]) -> tuple[float, str]:
    temporal = int(record["time_index"] > 0 and record["new_void_voxels"] > 0)
    sheet_like = int(
        float(record["thinness_ratio"]) <= 0.35 or float(record["elongation_bbox"]) >= 3.0
    )
    coherent = int(record["voxel_count"] >= 8)
    topological = int(
        bool(record["percolates_z"])
        or bool(record["percolates_y"])
        or bool(record["percolates_x"])
        or int(record["beta_1_tunnels"]) > 0
    )
    score = (temporal + sheet_like + coherent + topological) / 4.0
    evidence = []
    if temporal:
        evidence.append("temporal_growth")
    if sheet_like:
        evidence.append("sheet_like_geometry")
    if coherent:
        evidence.append("spatially_coherent_component")
    if topological:
        evidence.append("connectivity_or_tunnel_evidence")
    if not evidence:
        evidence.append("weak_evidence")
    return score, ";".join(evidence)


def _annotate_event_records(records: list[dict[str, Any]]) -> tuple[dict[str, Any], ...]:
    """Add event IDs, deltas, and human-readable interpretation fields."""

    previous_by_track: dict[int, dict[str, Any]] = {}
    annotated: list[dict[str, Any]] = []
    sorted_records = sorted(
        records,
        key=lambda item: (int(item["time_index"]), int(item["track_id"])),
    )
    for source in sorted_records:
        record = dict(source)
        track_id = int(record["track_id"])
        time_index = int(record["time_index"])
        previous = previous_by_track.get(track_id)
        for field in (
            "void_voxels",
            "internal_interface_area_um2",
            "euler_characteristic",
            "beta_0_components",
            "beta_1_tunnels",
            "beta_2_cavities",
        ):
            previous_value = previous[field] if previous is not None else 0
            record[f"delta_{field}"] = record[field] - previous_value
        record["event_id"] = f"t{time_index:03d}_track{track_id:05d}"
        record["event_type"] = _event_type(record)
        score, evidence = _evidence_score(record)
        record["evidence_score_proxy"] = score
        record["evidence_terms"] = evidence
        record["interpretation"] = (
            f"{record['event_type']} for track {track_id}; evidence={evidence}. "
            "This is an interpretable rule-based identifier, not calibrated ML probability."
        )
        previous_by_track[track_id] = record
        annotated.append(record)
    return tuple(annotated)


def trace_cracks(
    masks: list[np.ndarray] | tuple[np.ndarray, ...],
    *,
    sample_mask: np.ndarray | None = None,
    voxel_size_um: tuple[float, float, float] = (1.0, 1.0, 1.0),
    input_kind: str = "void",
    min_crack_voxels: int = 8,
    min_new_voxels: int = 4,
    min_initial_elongation: float = 3.0,
    link_radius_voxels: int = 1,
    boundary_tolerance_voxels: int = 0,
) -> CrackTrackingResult:
    """Track crack candidates through an aligned time sequence.

    Parameters
    ----------
    masks:
        Chronological binary volumes. Use void masks for ``input_kind='void'``
        or already classified crack masks for ``input_kind='crack'``.
    input_kind:
        ``'void'`` accumulates newly opened void space. ``'crack'`` tracks
        provided crack masks directly.
    """

    volumes = _validate_sequence(masks)
    sample = np.ones(volumes[0].shape, dtype=bool) if sample_mask is None else _as_bool_volume(
        sample_mask,
        "sample_mask",
    )
    if sample.shape != volumes[0].shape:
        raise ValueError("sample_mask must match the timepoint masks")
    spacing = tuple(float(value) for value in voxel_size_um)
    if len(spacing) != 3 or any(value <= 0 for value in spacing):
        raise ValueError("voxel_size_um must contain three positive values")
    if input_kind not in {"void", "crack"}:
        raise ValueError("input_kind must be 'void' or 'crack'")

    next_track_id = 1
    previous_track_labels: np.ndarray | None = None
    previous_void: np.ndarray | None = None
    track_label_volumes: list[np.ndarray] = []
    object_records: list[dict[str, Any]] = []
    global_records: list[dict[str, Any]] = []

    for time_index, raw_mask in enumerate(volumes):
        current = raw_mask & sample
        if input_kind == "crack":
            crack_candidates = _remove_small_components(current, min_crack_voxels)
            growth = crack_candidates if previous_track_labels is None else (
                crack_candidates & ~(previous_track_labels > 0)
            )
        elif previous_void is None:
            crack_candidates = crack_like_components(
                current,
                sample,
                min_voxels=min_crack_voxels,
                min_elongation=min_initial_elongation,
            )
            growth = crack_candidates
        else:
            growth = newly_opened_void(
                previous_void,
                current,
                boundary_tolerance_voxels=boundary_tolerance_voxels,
                min_new_voxels=min_new_voxels,
            )
            persisted = (previous_track_labels > 0) & current
            crack_candidates = _remove_small_components(
                persisted | growth,
                min_crack_voxels,
            )

        labels, count = ndi.label(crack_candidates, structure=_structure())
        track_labels = np.zeros(current.shape, dtype=np.uint32)
        time_records: list[dict[str, Any]] = []
        label_to_track_id: dict[int, int] = {}

        for label in range(1, count + 1):
            component = labels == label
            linked_ids = _linked_track_ids(
                previous_track_labels,
                component,
                link_radius_voxels=link_radius_voxels,
            )
            if linked_ids:
                track_id = linked_ids[0]
            else:
                track_id = next_track_id
                next_track_id += 1
            label_to_track_id[label] = track_id
            status = _status_for_component(
                linked_ids,
                has_new_growth=bool(np.any(component & growth)),
            )
            time_records.append(
                _component_record(
                    labels=labels,
                    label=label,
                    time_index=time_index,
                    track_id=track_id,
                    linked_previous_track_ids=linked_ids,
                    status=status,
                    growth_mask=growth,
                    sample_mask=sample,
                    voxel_size_um=spacing,
                )
            )

        _mark_split_records(time_records)
        for label, track_id in label_to_track_id.items():
            track_labels[labels == label] = track_id

        global_record: dict[str, Any] = {"time_index": int(time_index)}
        global_record.update(compute_morphology(current, sample, voxel_size_um=spacing).to_dict())
        global_record["crack_candidate_voxels"] = int(np.count_nonzero(crack_candidates))
        global_record["new_void_voxels"] = int(np.count_nonzero(growth))
        global_record["tracked_crack_count"] = int(count)

        object_records.extend(time_records)
        global_records.append(global_record)
        track_label_volumes.append(track_labels)
        previous_track_labels = track_labels
        previous_void = current

    event_records = _annotate_event_records(object_records)

    return CrackTrackingResult(
        track_label_volumes=tuple(track_label_volumes),
        object_records=event_records,
        event_records=event_records,
        global_records=tuple(global_records),
        options={
            "input_kind": input_kind,
            "min_crack_voxels": int(min_crack_voxels),
            "min_new_voxels": int(min_new_voxels),
            "min_initial_elongation": float(min_initial_elongation),
            "link_radius_voxels": int(link_radius_voxels),
            "boundary_tolerance_voxels": int(boundary_tolerance_voxels),
            "connectivity": "26-neighbour crack/void connectivity",
        },
    )
