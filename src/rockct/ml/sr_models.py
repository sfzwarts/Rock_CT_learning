"""Small optional PyTorch SR architectures used by the RockCT model scaffold.

These models are deliberately modest. They are not meant to compete with large
SwinIR/HAT/diffusion checkpoints; they are local baselines that can be trained
on paired LR/HR CT patches before comparing against heavier external methods.
"""

from __future__ import annotations

from typing import Any


def _import_torch() -> tuple[Any, Any]:
    try:
        import torch
        from torch import nn
    except ModuleNotFoundError as error:  # pragma: no cover - depends on optional extra
        raise RuntimeError(
            "PyTorch is required for learned SR models. Install it with "
            "`python -m pip install -e '.[ml]'` in the project environment."
        ) from error
    return torch, nn


def _conv_block(nn: Any, channels_in: int, channels_out: int) -> Any:
    return nn.Sequential(
        nn.Conv2d(channels_in, channels_out, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),
        nn.Conv2d(channels_out, channels_out, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),
    )


def build_unet_sr2d(
    *,
    scale: int = 2,
    in_channels: int = 1,
    out_channels: int = 1,
    features: int = 32,
    levels: int = 3,
) -> Any:
    """Build a compact 2D U-Net that predicts an upscaled image.

    ``in_channels`` can be larger than one for 2.5D use, where neighbouring
    slices are stacked as channels and the model predicts the centre HR slice.
    """

    torch, nn = _import_torch()
    if scale < 1 or int(scale) != scale:
        raise ValueError("scale must be a positive integer")
    if levels < 1:
        raise ValueError("levels must be at least 1")

    class UNetSR2D(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            encoder_channels = [features * 2**index for index in range(levels)]
            self.down_blocks = nn.ModuleList()
            previous = in_channels
            for channels in encoder_channels:
                self.down_blocks.append(_conv_block(nn, previous, channels))
                previous = channels
            self.pool = nn.MaxPool2d(2)

            self.bottleneck = _conv_block(nn, previous, previous * 2)
            decoder_channels = list(reversed(encoder_channels))
            self.up_blocks = nn.ModuleList()
            self.up_convs = nn.ModuleList()
            previous = previous * 2
            for channels in decoder_channels:
                self.up_convs.append(
                    nn.ConvTranspose2d(previous, channels, kernel_size=2, stride=2)
                )
                self.up_blocks.append(_conv_block(nn, channels * 2, channels))
                previous = channels

            self.reconstruction = nn.Sequential(
                nn.Conv2d(previous, out_channels * scale * scale, kernel_size=3, padding=1),
                nn.PixelShuffle(scale),
            )

        def forward(self, image: Any) -> Any:
            skips = []
            value = image
            for block in self.down_blocks:
                value = block(value)
                skips.append(value)
                value = self.pool(value)
            value = self.bottleneck(value)
            for upsample, block, skip in zip(
                self.up_convs,
                self.up_blocks,
                reversed(skips),
                strict=True,
            ):
                value = upsample(value)
                if value.shape[-2:] != skip.shape[-2:]:
                    value = torch.nn.functional.interpolate(
                        value,
                        size=skip.shape[-2:],
                        mode="bilinear",
                        align_corners=False,
                    )
                value = block(torch.cat([skip, value], dim=1))
            return self.reconstruction(value)

    return UNetSR2D()


def build_edsr2d(
    *,
    scale: int = 2,
    in_channels: int = 1,
    out_channels: int = 1,
    features: int = 64,
    residual_blocks: int = 8,
    residual_scale: float = 0.1,
) -> Any:
    """Build a compact EDSR-style 2D residual SR network."""

    _, nn = _import_torch()
    if scale < 1 or int(scale) != scale:
        raise ValueError("scale must be a positive integer")
    if residual_blocks < 1:
        raise ValueError("residual_blocks must be at least 1")

    class ResidualBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.body = nn.Sequential(
                nn.Conv2d(features, features, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(features, features, kernel_size=3, padding=1),
            )

        def forward(self, image: Any) -> Any:
            return image + self.body(image) * residual_scale

    class EDSR2D(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.head = nn.Conv2d(in_channels, features, kernel_size=3, padding=1)
            self.body = nn.Sequential(*(ResidualBlock() for _ in range(residual_blocks)))
            self.body_tail = nn.Conv2d(features, features, kernel_size=3, padding=1)
            self.tail = nn.Sequential(
                nn.Conv2d(features, out_channels * scale * scale, kernel_size=3, padding=1),
                nn.PixelShuffle(scale),
            )

        def forward(self, image: Any) -> Any:
            shallow = self.head(image)
            features_value = shallow + self.body_tail(self.body(shallow))
            return self.tail(features_value)

    return EDSR2D()


def build_torch_sr_model(method: str, **kwargs: Any) -> Any:
    """Build a local torch SR model by registry key."""

    normalized = method.lower().replace("_", "-")
    if normalized in {"unet", "u-net", "unet2d"}:
        return build_unet_sr2d(**kwargs)
    if normalized in {"edsr", "edsr2d"}:
        return build_edsr2d(**kwargs)
    raise NotImplementedError(
        f"{method!r} is registered as an external SR backend. "
        "Use `rockct sr-methods` to inspect its status and references."
    )
