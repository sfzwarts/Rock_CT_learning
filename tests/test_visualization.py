from PIL import Image

from rockct.superresolution import interpolate_volume
from rockct.synthetic import downsample_mean, make_synthetic_rock
from rockct.visualization import render_sr_comparison


def test_render_sr_comparison(tmp_path):
    reference, _ = make_synthetic_rock((16, 24, 24), seed=5)
    low_resolution = downsample_mean(reference, scale=2)
    candidate = interpolate_volume(low_resolution, reference.shape, order=3)
    output = tmp_path / "comparison.png"

    result = render_sr_comparison(low_resolution, candidate, reference, output)

    assert result == output
    with Image.open(output) as image:
        assert image.width > image.height
        assert image.mode == "RGB"
