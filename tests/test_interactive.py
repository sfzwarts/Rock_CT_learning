import numpy as np

from rockct.interactive import prepare_interactive_comparison
from rockct.superresolution import interpolate_volume
from rockct.synthetic import downsample_mean, make_synthetic_rock


def test_prepare_interactive_comparison():
    reference, _ = make_synthetic_rock((16, 24, 24), seed=8)
    low_resolution = downsample_mean(reference, scale=2)
    candidate = interpolate_volume(low_resolution, reference.shape, order=3)

    result = prepare_interactive_comparison(low_resolution, candidate, reference)

    assert result.reference.shape == reference.shape
    assert result.upscaled.shape == reference.shape
    assert result.low_resolution_display.shape == reference.shape
    assert result.absolute_error.shape == reference.shape
    assert result.void_comparison_labels is not None
    assert set(np.unique(result.void_comparison_labels)) <= {0, 1, 2, 3}
