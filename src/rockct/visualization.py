"""Dependency-light static visualizations for volumetric comparisons."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from rockct.superresolution import interpolate_volume


def _normalize(volume: np.ndarray) -> np.ndarray:
    finite = np.asarray(volume)[np.isfinite(volume)]
    if finite.size == 0:
        raise ValueError("cannot display a volume without finite values")
    low, high = np.percentile(finite, [0.5, 99.5])
    if high <= low:
        return np.zeros(volume.shape, dtype=np.float32)
    normalized = (np.asarray(volume, dtype=np.float32) - low) / (high - low)
    return np.clip(normalized, 0.0, 1.0)


def _orthogonal_slices(
    volume: np.ndarray,
    positions_zyx: tuple[int, int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    z, y, x = positions_zyx
    return volume[z, :, :], volume[:, y, :], volume[:, :, x]


def _greyscale_image(values: np.ndarray) -> Image.Image:
    pixels = np.rint(np.clip(values, 0.0, 1.0) * 255.0).astype(np.uint8)
    return Image.fromarray(pixels, mode="L").convert("RGB")


def _error_image(values: np.ndarray, scale: float) -> Image.Image:
    normalized = np.clip(values / max(scale, 1e-8), 0.0, 1.0)
    red = np.rint(255.0 * normalized).astype(np.uint8)
    green = np.rint(255.0 * np.clip(2.0 * normalized - 0.5, 0.0, 1.0)).astype(np.uint8)
    blue = np.rint(80.0 * np.clip(1.0 - 3.0 * normalized, 0.0, 1.0)).astype(np.uint8)
    return Image.fromarray(np.stack([red, green, blue], axis=-1), mode="RGB")


def _fit_panel(image: Image.Image, width: int, height: int) -> Image.Image:
    scale = min(width / image.width, height / image.height)
    resized = image.resize(
        (max(1, round(image.width * scale)), max(1, round(image.height * scale))),
        resample=Image.Resampling.BILINEAR,
    )
    panel = Image.new("RGB", (width, height), "black")
    panel.paste(resized, ((width - resized.width) // 2, (height - resized.height) // 2))
    return panel


def render_sr_comparison(
    low_resolution: np.ndarray,
    upscaled: np.ndarray,
    reference: np.ndarray,
    output: str | Path,
    *,
    positions_zyx: tuple[int, int, int] | None = None,
) -> Path:
    """Render corresponding orthogonal LR/SR/HR slices and an error heatmap."""

    candidate = np.asarray(upscaled)
    truth = np.asarray(reference)
    if candidate.ndim != 3 or truth.ndim != 3 or candidate.shape != truth.shape:
        raise ValueError("upscaled and reference inputs must be matching 3D volumes")
    low = np.asarray(low_resolution)
    if low.ndim != 3:
        raise ValueError("low_resolution must be a 3D volume")

    positions = (
        tuple(length // 2 for length in truth.shape)
        if positions_zyx is None
        else tuple(int(value) for value in positions_zyx)
    )
    if len(positions) != 3 or any(
        position < 0 or position >= length
        for position, length in zip(positions, truth.shape, strict=True)
    ):
        raise ValueError(f"slice positions must lie inside target shape {truth.shape}")

    low_display = interpolate_volume(low, truth.shape, order=1)
    low_normalized = _normalize(low_display)
    candidate_normalized = _normalize(candidate)
    truth_normalized = _normalize(truth)
    absolute_error = np.abs(candidate_normalized - truth_normalized)
    nonzero_error = absolute_error[absolute_error > 0]
    error_scale = float(np.percentile(nonzero_error, 99.0)) if nonzero_error.size else 1.0

    columns = (
        _orthogonal_slices(low_normalized, positions),
        _orthogonal_slices(candidate_normalized, positions),
        _orthogonal_slices(truth_normalized, positions),
        _orthogonal_slices(absolute_error, positions),
    )
    titles = (
        "Low resolution (linear display)",
        "Upscaled candidate",
        "High-resolution reference",
        "Absolute normalized error",
    )
    row_labels = (
        f"Axial Z={positions[0]}",
        f"Coronal Y={positions[1]}",
        f"Sagittal X={positions[2]}",
    )

    label_width = 130
    panel_width = 320
    panel_height = 250
    header_height = 48
    canvas = Image.new(
        "RGB",
        (label_width + panel_width * len(columns), header_height + panel_height * 3),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 15)
    except OSError:
        font = ImageFont.load_default()

    for column_index, title in enumerate(titles):
        x = label_width + column_index * panel_width + 8
        draw.text((x, 16), title, fill="black", font=font)
    for row_index, row_label in enumerate(row_labels):
        y = header_height + row_index * panel_height
        draw.text((8, y + 12), row_label, fill="black", font=font)
        for column_index, column_slices in enumerate(columns):
            values = column_slices[row_index]
            image = (
                _error_image(values, error_scale)
                if column_index == len(columns) - 1
                else _greyscale_image(values)
            )
            panel = _fit_panel(image, panel_width, panel_height)
            canvas.paste(panel, (label_width + column_index * panel_width, y))

    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(destination)
    return destination
