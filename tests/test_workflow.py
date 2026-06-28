import json

import numpy as np

from rockct.cli import main
from rockct.io import load_volume, save_tiff_volume
from rockct.metadata import ScanMetadata
from rockct.segmentation import segment_void
from rockct.synthetic import make_synthetic_rock


def test_tiff_and_segmentation_baseline(tmp_path):
    volume, truth = make_synthetic_rock((32, 48, 48), seed=3)
    path = tmp_path / "volume.tif"
    save_tiff_volume(path, volume)

    loaded = load_volume(path)
    result = segment_void(loaded, mask_mode="full")
    intersection = np.count_nonzero(result.void_mask & truth)
    union = np.count_nonzero(result.void_mask | truth)

    assert loaded.shape == volume.shape
    assert intersection / union > 0.95


def test_cli_analyze_writes_auditable_outputs(tmp_path):
    volume, _ = make_synthetic_rock((32, 48, 48), seed=4)
    input_path = tmp_path / "volume.tif"
    metadata_path = tmp_path / "metadata.json"
    output_path = tmp_path / "results"
    save_tiff_volume(input_path, volume)
    ScanMetadata(sample_id="test", voxel_size_um=(2.0, 2.0, 2.0)).to_json(metadata_path)

    try:
        main(
            [
                "analyze",
                str(input_path),
                "--metadata",
                str(metadata_path),
                "--output",
                str(output_path),
                "--mask-mode",
                "full",
                "--local-window",
                "16",
                "24",
                "24",
            ]
        )
    except SystemExit as exit_info:
        assert exit_info.code == 0

    report = json.loads((output_path / "analysis.json").read_text())
    assert report["metadata"]["sample_id"] == "test"
    assert 0.0 < report["metrics"]["porosity"] < 1.0
    assert (output_path / "void_mask.tif").exists()
    assert (output_path / "sample_mask.tif").exists()
    assert (output_path / "local_metrics.csv").exists()
