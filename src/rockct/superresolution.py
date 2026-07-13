"""Auditable super-resolution baselines, registry entries, and comparisons."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from skimage.transform import resize

from rockct.segmentation import normalize_percentile


@dataclass(frozen=True)
class ImageComparison:
    mean_absolute_error: float
    root_mean_squared_error: float
    peak_signal_to_noise_ratio_db: float
    structural_similarity: float
    normalization: str = "independent 0.5th-99.5th percentile scaling"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MethodReference:
    title: str
    url: str
    note: str = ""

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass(frozen=True)
class SuperResolutionMethod:
    """Description of a super-resolution option known to RockCT.

    The registry intentionally separates "known research option" from "fully
    implemented local backend". That keeps early scientific comparisons honest:
    a method can be listed, documented, and planned without pretending that an
    untrained natural-image checkpoint is valid for quantitative rock CT.
    """

    key: str
    display_name: str
    family: str
    local_status: str
    dimensionality: str
    needs_training: bool
    scientific_use: str
    cautions: str
    references: tuple[MethodReference, ...]

    def to_dict(self) -> dict[str, Any]:
        values = asdict(self)
        values["references"] = [reference.to_dict() for reference in self.references]
        return values


def available_superresolution_methods() -> tuple[SuperResolutionMethod, ...]:
    """Return the SR methods that RockCT knows how to discuss or run.

    ``local_status`` values:

    - ``implemented``: can run with the core dependencies.
    - ``torch_scaffold``: local PyTorch architecture exists, but a trained
      checkpoint is still required.
    - ``external_adapter``: documented target backend; validation hooks are in
      place but model-specific inference is intentionally not vendored.
    """

    return (
        SuperResolutionMethod(
            key="linear",
            display_name="Linear interpolation",
            family="deterministic interpolation",
            local_status="implemented",
            dimensionality="3D",
            needs_training=False,
            scientific_use=(
                "Fast control experiment. It changes voxel spacing but does not "
                "recover missing measured texture."
            ),
            cautions="Use as the lower bound, not as scientific super-resolution.",
            references=(),
        ),
        SuperResolutionMethod(
            key="cubic",
            display_name="Cubic interpolation",
            family="deterministic interpolation",
            local_status="implemented",
            dimensionality="3D",
            needs_training=False,
            scientific_use=(
                "Smooth baseline for paired LR/HR validation and visual comparison."
            ),
            cautions="Can sharpen/blur edges numerically without adding real information.",
            references=(),
        ),
        SuperResolutionMethod(
            key="unet2d",
            display_name="2D/2.5D U-Net super-resolution scaffold",
            family="convolutional encoder-decoder",
            local_status="torch_scaffold",
            dimensionality="2D slices or 2.5D slice stacks",
            needs_training=True,
            scientific_use=(
                "Small-data image-to-image baseline; useful when paired HR/LR "
                "patches are limited and uncertainty must be inspected."
            ),
            cautions=(
                "Slice-wise inference can create Z-direction flicker unless trained "
                "with neighbouring-slice context or checked against 3D metrics."
            ),
            references=(
                MethodReference(
                    "U-Net: Convolutional Networks for Biomedical Image Segmentation",
                    "https://arxiv.org/abs/1505.04597",
                    "Original encoder-decoder with skip connections.",
                ),
                MethodReference(
                    (
                        "Discrimination of pores and cracks in iron ore pellets "
                        "using deep learning neural networks"
                    ),
                    "https://doi.org/10.1590/0370-44672019730119",
                    "MicroCT pore/crack U-Net workflow used as the crack-classifier template.",
                ),
            ),
        ),
        SuperResolutionMethod(
            key="edsr2d",
            display_name="2D EDSR-style residual CNN scaffold",
            family="residual convolutional SR",
            local_status="torch_scaffold",
            dimensionality="2D slices; optional Z interpolation after XY SR",
            needs_training=True,
            scientific_use=(
                "Strong conservative learned SR baseline for paired rock CT patches."
            ),
            cautions=(
                "Less generative than diffusion/GAN methods, but still must be "
                "validated against segmentation and topology, not only PSNR."
            ),
            references=(
                MethodReference(
                    "Enhanced Deep Residual Networks for Single Image Super-Resolution",
                    "https://openaccess.thecvf.com/content_cvpr_2017_workshops/w12/html/Lim_Enhanced_Deep_Residual_CVPR_2017_paper.html",
                    "EDSR architecture family.",
                ),
                MethodReference(
                    (
                        "Super Resolution Convolutional Neural Network Models "
                        "for Enhancing Resolution of Rock Micro-CT Images"
                    ),
                    "https://arxiv.org/abs/1904.07470",
                    "Rock micro-CT SRCNN/SRResNet/EDSR/WDSR comparison.",
                ),
                MethodReference(
                    (
                        "Deep learning of multi-resolution X-Ray micro-CT images "
                        "for multi-scale modelling"
                    ),
                    "https://arxiv.org/abs/2111.01270",
                    "3D EDSR-style digital-rock workflow.",
                ),
            ),
        ),
        SuperResolutionMethod(
            key="swinir",
            display_name="SwinIR",
            family="shifted-window transformer",
            local_status="external_adapter",
            dimensionality="2D; 2.5D/3D extension requires research work",
            needs_training=True,
            scientific_use=(
                "High-quality non-generative transformer baseline for image restoration."
            ),
            cautions=(
                "Natural-image checkpoints are not valid quantitative rock CT models; "
                "train or fine-tune on CT-like degradations."
            ),
            references=(
                MethodReference(
                    "SwinIR: Image Restoration Using Swin Transformer",
                    "https://arxiv.org/abs/2108.10257",
                    "Residual Swin Transformer blocks for SR, denoising, and artifacts.",
                ),
            ),
        ),
        SuperResolutionMethod(
            key="hat",
            display_name="HAT / Hybrid Attention Transformer",
            family="hybrid attention transformer",
            local_status="external_adapter",
            dimensionality="2D; 2.5D/3D extension requires research work",
            needs_training=True,
            scientific_use=(
                "Stronger transformer candidate when SwinIR underuses larger context."
            ),
            cautions=(
                "More capacity increases overfitting and hallucination risk on small "
                "paired CT datasets."
            ),
            references=(
                MethodReference(
                    "Activating More Pixels in Image Super-Resolution Transformer",
                    "https://arxiv.org/abs/2205.04437",
                    "Introduces HAT with channel attention and overlapping cross-window attention.",
                ),
                MethodReference(
                    "HAT: Hybrid Attention Transformer for Image Restoration",
                    "https://arxiv.org/abs/2309.05239",
                    "Extended image-restoration version of HAT.",
                ),
            ),
        ),
        SuperResolutionMethod(
            key="dreamsr",
            display_name="DreamSR",
            family="diffusion transformer SR",
            local_status="external_adapter",
            dimensionality="2D patches; not physically validated for 3D CT",
            needs_training=True,
            scientific_use=(
                "Research benchmark for perceptual SR once conservative models are "
                "already validated."
            ),
            cautions=(
                "Diffusion priors can synthesize plausible but false cracks; do not "
                "use for quantitative topology without strict paired validation."
            ),
            references=(
                MethodReference(
                    (
                        "DreamSR: Towards Ultra-High-Resolution Image Super-Resolution "
                        "via a Receptive-Field Enhanced Diffusion Transformer"
                    ),
                    "https://arxiv.org/abs/2605.15682",
                    (
                        "Recent diffusion-transformer SR method targeting "
                        "ultra-high-resolution images."
                    ),
                ),
            ),
        ),
        SuperResolutionMethod(
            key="teasr",
            display_name="TEASR",
            family="any-step diffusion SR",
            local_status="external_adapter",
            dimensionality="2D patches; not physically validated for 3D CT",
            needs_training=True,
            scientific_use=(
                "Speed/quality trade-off benchmark for diffusion SR."
            ),
            cautions=(
                "Designed for real-world image SR; scientific use needs CT-specific "
                "degradation models and topology uncertainty."
            ),
            references=(
                MethodReference(
                    (
                        "TEASR: Training-Efficient Any-Step Diffusion Transformer "
                        "for Real-World Image Super-Resolution"
                    ),
                    "https://arxiv.org/abs/2606.16188",
                    "Recent any-step diffusion framework for Real-ISR.",
                ),
            ),
        ),
        SuperResolutionMethod(
            key="tsd-sr",
            display_name="TSD-SR",
            family="one-step distilled diffusion SR",
            local_status="external_adapter",
            dimensionality="2D patches; not physically validated for 3D CT",
            needs_training=True,
            scientific_use=(
                "Fast diffusion-style candidate for perceptual comparison."
            ),
            cautions=(
                "One-step diffusion can be attractive computationally but still carries "
                "generative hallucination risk."
            ),
            references=(
                MethodReference(
                    (
                        "TSD-SR: One-Step Diffusion with Target Score Distillation "
                        "for Real-World Image Super-Resolution"
                    ),
                    "https://arxiv.org/abs/2411.18263",
                    "One-step Real-ISR diffusion distillation method.",
                ),
            ),
        ),
    )


def get_superresolution_method(key: str) -> SuperResolutionMethod:
    normalized = key.lower().replace("_", "-")
    aliases = {
        "unet": "unet2d",
        "u-net": "unet2d",
        "edsr": "edsr2d",
        "tsdsr": "tsd-sr",
        "tsd_sr": "tsd-sr",
    }
    normalized = aliases.get(normalized, normalized)
    for method in available_superresolution_methods():
        if method.key == normalized:
            return method
    known = ", ".join(method.key for method in available_superresolution_methods())
    raise ValueError(f"unknown SR method '{key}'. Known methods: {known}")


def interpolate_volume(
    volume: np.ndarray,
    target_shape: tuple[int, int, int],
    *,
    order: int = 3,
) -> np.ndarray:
    """Resize a ZYX volume with linear (1) or cubic (3) interpolation."""

    if len(target_shape) != 3 or any(length <= 0 for length in target_shape):
        raise ValueError("target_shape must contain three positive dimensions")
    if order not in {1, 3}:
        raise ValueError("interpolation order must be 1 (linear) or 3 (cubic)")
    return resize(
        np.asarray(volume),
        output_shape=target_shape,
        order=order,
        mode="reflect",
        anti_aliasing=False,
        preserve_range=True,
    ).astype(np.float32)


def compare_images(reference: np.ndarray, candidate: np.ndarray) -> ImageComparison:
    """Compare matching volumes after independent robust normalization."""

    if reference.shape != candidate.shape:
        raise ValueError("reference and candidate must have matching shapes")
    reference_normalized = normalize_percentile(reference)
    candidate_normalized = normalize_percentile(candidate)
    residual = candidate_normalized - reference_normalized
    mean_squared_error = float(np.mean(residual**2))
    psnr = (
        float("inf")
        if mean_squared_error == 0.0
        else float(
            peak_signal_noise_ratio(reference_normalized, candidate_normalized, data_range=1.0)
        )
    )
    return ImageComparison(
        mean_absolute_error=float(np.mean(np.abs(residual))),
        root_mean_squared_error=float(np.sqrt(mean_squared_error)),
        peak_signal_to_noise_ratio_db=psnr,
        structural_similarity=float(
            structural_similarity(reference_normalized, candidate_normalized, data_range=1.0)
        ),
    )


def compare_binary_masks(reference: np.ndarray, candidate: np.ndarray) -> dict[str, float]:
    """Calculate overlap metrics for two matching binary masks."""

    first = np.asarray(reference, dtype=bool)
    second = np.asarray(candidate, dtype=bool)
    if first.shape != second.shape:
        raise ValueError("reference and candidate masks must have matching shapes")
    intersection = int(np.count_nonzero(first & second))
    first_count = int(np.count_nonzero(first))
    second_count = int(np.count_nonzero(second))
    union = int(np.count_nonzero(first | second))
    denominator = first_count + second_count
    return {
        "dice": 2.0 * intersection / denominator if denominator else 1.0,
        "intersection_over_union": intersection / union if union else 1.0,
        "reference_void_voxels": float(first_count),
        "candidate_void_voxels": float(second_count),
    }
