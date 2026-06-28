import numpy as np

from rockct.topology import compute_morphology


def test_single_component_has_expected_topology():
    zz, yy, xx = np.indices((31, 31, 31))
    sphere = (zz - 15) ** 2 + (yy - 15) ** 2 + (xx - 15) ** 2 <= 6**2

    metrics = compute_morphology(sphere, voxel_size_um=(2.0, 2.0, 2.0))

    assert metrics.beta_0_components == 1
    assert metrics.beta_1_tunnels == 0
    assert metrics.beta_2_cavities == 0
    assert metrics.euler_characteristic == 1
    assert metrics.void_volume_um3 == int(sphere.sum()) * 8.0


def test_torus_contains_one_tunnel():
    zz, yy, xx = np.indices((41, 41, 41), dtype=float)
    radial = np.sqrt((xx - 20) ** 2 + (yy - 20) ** 2)
    torus = (radial - 10) ** 2 + (zz - 20) ** 2 <= 3.5**2

    metrics = compute_morphology(torus)

    assert metrics.beta_0_components == 1
    assert metrics.beta_1_tunnels == 1
    assert metrics.beta_2_cavities == 0
    assert metrics.euler_characteristic == 0
