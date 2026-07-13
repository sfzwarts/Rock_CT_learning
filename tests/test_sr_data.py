import csv
import json

import numpy as np

from rockct.metadata import ScanMetadata
from rockct.sr_data import estimate_integer_scale, write_paired_patch_dataset
from rockct.synthetic import downsample_mean, make_synthetic_rock


def test_estimate_integer_scale_from_metadata():
    low = ScanMetadata(sample_id="s", voxel_size_um=(4.0, 4.0, 4.0))
    high = ScanMetadata(sample_id="s", voxel_size_um=(2.0, 2.0, 2.0))

    assert estimate_integer_scale(low, high) == (2, 2, 2)


def test_write_paired_patch_dataset(tmp_path):
    high, _ = make_synthetic_rock((32, 32, 32), seed=11)
    low = downsample_mean(high, scale=2)

    report = write_paired_patch_dataset(
        low,
        high,
        tmp_path,
        scale_zyx=(2, 2, 2),
        patch_size_hr_yx=(16, 16),
        stride_hr_yx=(16, 16),
        z_stride_hr=8,
        context_slices=3,
        max_patches=5,
    )

    patch_files = sorted(tmp_path.glob("patch_*.npz"))
    assert report.patch_count == 5
    assert len(patch_files) == 5
    first = np.load(patch_files[0])
    assert first["lr"].shape == (3, 8, 8)
    assert first["hr"].shape == (1, 16, 16)

    with (tmp_path / "manifest.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 5

    # The report is intended to be JSON-serializable for CLI provenance files.
    json.dumps(report.to_dict())

