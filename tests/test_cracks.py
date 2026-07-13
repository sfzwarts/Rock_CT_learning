import numpy as np

from rockct.cracks import newly_opened_void, trace_cracks


def _sheet(shape, *, z0, z1, y0, y1, x):
    mask = np.zeros(shape, dtype=bool)
    mask[z0:z1, y0:y1, x] = True
    return mask


def test_newly_opened_void_finds_growth_only():
    previous = np.zeros((12, 12, 12), dtype=bool)
    current = previous.copy()
    previous[3:8, 3:8, 5] = True
    current[3:8, 3:10, 5] = True

    growth = newly_opened_void(previous, current, min_new_voxels=1)

    assert int(growth.sum()) == 10
    assert not growth[4, 4, 5]
    assert growth[4, 8, 5]


def test_trace_cracks_keeps_track_id_when_sheet_propagates():
    shape = (24, 24, 24)
    first = _sheet(shape, z0=5, z1=18, y0=5, y1=14, x=11)
    second = first | _sheet(shape, z0=5, z1=18, y0=14, y1=19, x=11)
    third = second | _sheet(shape, z0=5, z1=18, y0=3, y1=7, x=4)

    result = trace_cracks(
        [first, second, third],
        input_kind="void",
        min_crack_voxels=4,
        min_new_voxels=4,
        min_initial_elongation=3.0,
        voxel_size_um=(2.0, 2.0, 2.0),
    )

    records = list(result.object_records)
    first_track = records[0]["track_id"]
    growing_records = [record for record in records if record["status"] == "growing"]
    all_track_ids = {record["track_id"] for record in records}

    assert result.track_label_volumes[0].max() == first_track
    assert any(record["track_id"] == first_track for record in growing_records)
    assert len(all_track_ids) == 2
    assert result.global_records[2]["new_void_voxels"] > 0
    assert records[0]["beta_0_components"] == 1
    assert {record["event_type"] for record in records} >= {
        "initial_crack_candidate",
        "crack_propagation",
    }
    assert all("event_id" in record for record in result.event_records)
    assert any("temporal_growth" in record["evidence_terms"] for record in records)


def test_trace_cracks_can_track_preclassified_crack_masks():
    shape = (16, 16, 16)
    first = _sheet(shape, z0=3, z1=12, y0=3, y1=10, x=7)
    second = first | _sheet(shape, z0=3, z1=12, y0=10, y1=12, x=7)

    result = trace_cracks(
        [first, second],
        input_kind="crack",
        min_crack_voxels=4,
        voxel_size_um=(1.0, 1.0, 1.0),
    )

    assert len({record["track_id"] for record in result.object_records}) == 1
    assert result.object_records[-1]["status"] == "growing"
    assert result.object_records[-1]["event_type"] == "crack_propagation"
