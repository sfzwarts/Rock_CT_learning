from rockct.metadata import ScanMetadata


def test_metadata_round_trip(tmp_path):
    metadata = ScanMetadata(
        sample_id="sample-a",
        voxel_size_um=(2.0, 2.5, 3.0),
        scanner="test scanner",
        projection_count=1200,
    )
    path = tmp_path / "metadata.json"
    metadata.to_json(path)

    loaded = ScanMetadata.from_json(path)

    assert loaded == metadata
    assert loaded.physical_extent_um((10, 20, 30)) == (20.0, 50.0, 90.0)


def test_metadata_rejects_invalid_spacing():
    try:
        ScanMetadata(sample_id="bad", voxel_size_um=(1.0, 0.0, 1.0))
    except ValueError as error:
        assert "positive" in str(error)
    else:
        raise AssertionError("invalid spacing was accepted")
