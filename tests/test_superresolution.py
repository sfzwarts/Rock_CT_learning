import numpy as np

from rockct.superresolution import compare_binary_masks, compare_images, interpolate_volume


def test_interpolation_reaches_target_shape():
    source = np.arange(8**3, dtype=np.float32).reshape(8, 8, 8)

    result = interpolate_volume(source, (16, 16, 16), order=3)

    assert result.shape == (16, 16, 16)
    assert result.dtype == np.float32


def test_identical_comparisons_are_perfect():
    zz, yy, xx = np.indices((16, 16, 16))
    image = (zz + yy + xx).astype(np.float32)
    mask = image > 20

    image_metrics = compare_images(image, image)
    mask_metrics = compare_binary_masks(mask, mask)

    assert np.isinf(image_metrics.peak_signal_to_noise_ratio_db)
    assert image_metrics.structural_similarity == 1.0
    assert mask_metrics["dice"] == 1.0
    assert mask_metrics["intersection_over_union"] == 1.0
