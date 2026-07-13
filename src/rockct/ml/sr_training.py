"""Training loop for small local RockCT super-resolution baselines."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from rockct.ml.sr_models import build_torch_sr_model


def _import_torch_training() -> tuple[Any, Any, Any]:
    try:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, Dataset
    except ModuleNotFoundError as error:  # pragma: no cover - optional dependency
        raise RuntimeError(
            "PyTorch is required for `rockct train-sr`. Install it with "
            "`python -m pip install -e '.[ml]'` first."
        ) from error
    return torch, nn, (DataLoader, Dataset)


def _select_device(torch: Any, requested: str) -> Any:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class _PatchDatasetBase:
    pass


def _make_patch_dataset_class(torch: Any, dataset_base: Any) -> type[Any]:
    class PatchDataset(dataset_base):
        def __init__(self, files: list[Path]) -> None:
            self.files = files

        def __len__(self) -> int:
            return len(self.files)

        def __getitem__(self, index: int) -> tuple[Any, Any]:
            data = np.load(self.files[index])
            lr = torch.from_numpy(data["lr"].astype(np.float32))
            hr = torch.from_numpy(data["hr"].astype(np.float32))
            return lr, hr

    return PatchDataset


def _split_files(
    files: list[Path],
    *,
    validation_fraction: float,
) -> tuple[list[Path], list[Path]]:
    if not files:
        raise ValueError("no patch_*.npz files found")
    if not 0.0 <= validation_fraction < 1.0:
        raise ValueError("validation_fraction must satisfy 0 <= value < 1")
    validation_count = int(round(len(files) * validation_fraction))
    if validation_fraction > 0 and validation_count == 0 and len(files) > 1:
        validation_count = 1
    if validation_count == 0:
        return files, []
    return files[:-validation_count], files[-validation_count:]


def train_sr_from_patches(
    patches_dir: str | Path,
    output_dir: str | Path,
    *,
    model_key: str = "edsr2d",
    scale: int = 2,
    epochs: int = 5,
    batch_size: int = 4,
    learning_rate: float = 1e-4,
    validation_fraction: float = 0.2,
    features: int = 32,
    residual_blocks: int = 4,
    device: str = "auto",
    limit_patches: int | None = None,
) -> dict[str, Any]:
    """Train a compact 2D SR model from patch ``.npz`` files."""

    torch, nn, data_classes = _import_torch_training()
    data_loader_class, dataset_base = data_classes
    files = sorted(Path(patches_dir).glob("patch_*.npz"))
    if limit_patches is not None and limit_patches > 0:
        files = files[: int(limit_patches)]
    train_files, validation_files = _split_files(
        files,
        validation_fraction=validation_fraction,
    )
    if not train_files:
        raise ValueError("training split is empty; reduce --validation-fraction")

    first = np.load(train_files[0])
    in_channels = int(first["lr"].shape[0])
    model_kwargs: dict[str, Any] = {
        "scale": int(scale),
        "in_channels": in_channels,
        "out_channels": 1,
        "features": int(features),
    }
    if model_key.lower().replace("_", "-") in {"edsr", "edsr2d"}:
        model_kwargs["residual_blocks"] = int(residual_blocks)

    selected_device = _select_device(torch, device)
    model = build_torch_sr_model(model_key, **model_kwargs).to(selected_device)
    patch_dataset_class = _make_patch_dataset_class(torch, dataset_base)
    train_loader = data_loader_class(
        patch_dataset_class(train_files),
        batch_size=int(batch_size),
        shuffle=True,
    )
    validation_loader = (
        data_loader_class(patch_dataset_class(validation_files), batch_size=int(batch_size))
        if validation_files
        else None
    )
    loss_function = nn.L1Loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=float(learning_rate))

    history: list[dict[str, float]] = []
    for epoch in range(1, int(epochs) + 1):
        model.train()
        train_losses = []
        for lr_batch, hr_batch in train_loader:
            lr_batch = lr_batch.to(selected_device)
            hr_batch = hr_batch.to(selected_device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(lr_batch)
            loss = loss_function(prediction, hr_batch)
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))

        validation_loss = float("nan")
        if validation_loader is not None:
            model.eval()
            validation_losses = []
            with torch.no_grad():
                for lr_batch, hr_batch in validation_loader:
                    prediction = model(lr_batch.to(selected_device))
                    loss = loss_function(prediction, hr_batch.to(selected_device))
                    validation_losses.append(float(loss.detach().cpu()))
            validation_loss = (
                float(np.mean(validation_losses)) if validation_losses else float("nan")
            )

        history.append(
            {
                "epoch": float(epoch),
                "train_l1": float(np.mean(train_losses)),
                "validation_l1": validation_loss,
            }
        )

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_key": model_key,
        "model_kwargs": model_kwargs,
        "state_dict": model.state_dict(),
        "history": history,
        "normalization": "patch datasets are percentile-normalized to [0, 1]",
    }
    checkpoint_path = destination / "model.pt"
    torch.save(checkpoint, checkpoint_path)
    report = {
        "checkpoint": str(checkpoint_path),
        "model_key": model_key,
        "model_kwargs": model_kwargs,
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "learning_rate": float(learning_rate),
        "device": str(selected_device),
        "train_patch_count": len(train_files),
        "validation_patch_count": len(validation_files),
        "history": history,
        "warning": (
            "This is a local baseline training loop. Scientific use requires "
            "specimen-level splits, uncertainty, and validation against HR topology."
        ),
    }
    with (destination / "training_report.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    return report
