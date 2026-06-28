# RockCT

RockCT is an early-stage, open-source framework for studying how rock
microstructures evolve in time-resolved X-ray CT experiments. The initial
milestone is deliberately narrow: load a 3D TIFF volume, separate solid and
void, and quantify the resulting pore topology in physical units.

The longer-term pipeline is:

1. Physically validated low-dose restoration and 3D super-resolution.
2. Deformation-aware crack initiation and propagation tracking.
3. Mineral-aware failure analysis using CT and, where available, SEM-EDS or
   micro-XRF.

Uncertainty and acquisition provenance are cross-cutting requirements, not
features to bolt on at the end.

## What works now

- Load one multipage TIFF, a naturally sorted directory of TIFF slices, or a
  NumPy `.npy` volume.
- Record scanner and physical voxel metadata in a small JSON sidecar.
- Normalize greyscale values robustly.
- Estimate the sample boundary or use an already cropped region of interest.
- Segment dark or bright void using an Otsu or user-specified threshold.
- Calculate porosity, connected components, Euler characteristic, Betti
  numbers, voxel-interface area, percolation, and local window metrics.
- Generate a paired synthetic high/low-resolution dataset for testing.
- Upsample a low-resolution volume with a cubic baseline and compare greyscale,
  void overlap, and topology against a registered high-resolution reference.

This is a baseline, not yet a validated crack detector. In particular, the
voxel-face surface estimator is intentionally named a proxy: an isotropic
Minkowski-functional estimator and integral mean curvature still need to be
added and validated.

## Installation on macOS

Python 3.11–3.14 is supported. From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
```

Optional interfaces should be installed only when needed:

```bash
python -m pip install -e '.[viz]'        # napari viewer
python -m pip install -e '.[ml]'         # PyTorch
python -m pip install -e '.[large-data]' # OME-Zarr and Dask
```

Do not install all of these on day one. The small baseline keeps environment
problems separate from scientific problems.

## Five-minute local demonstration

```bash
rockct demo --output demo_data
rockct inspect demo_data/reference_hr.tif
rockct analyze demo_data/reference_hr.tif \
  --metadata demo_data/reference_hr.json \
  --output outputs/demo_hr \
  --mask-mode full \
  --local-window 32 32 32

rockct sr-baseline demo_data/reference_lr.tif \
  --metadata demo_data/reference_lr.json \
  --reference demo_data/reference_hr.tif \
  --reference-metadata demo_data/reference_hr.json \
  --output outputs/sr_baseline
```

The analysis writes:

- `void_mask.tif`: binary pore/void mask.
- `sample_mask.tif`: region used as the physical sample.
- `analysis.json`: metadata, threshold, global topology, and morphology.
- `local_metrics.csv`: optional block-wise topology measurements.

The SR baseline writes `sr_cubic.tif`, its derived metadata, and a
`comparison.json` containing image, segmentation, and physical comparisons.

Run `rockct --help` or `rockct analyze --help` for all options.

## Using real data

Place local data under `data/raw/`; Git ignores that directory so large or
confidential scans cannot accidentally be committed. A useful layout is:

```text
data/raw/
  sample_001/
    reference_hr/
      slice_0000.tif
      slice_0001.tif
    reference_lr/
      slice_0000.tif
      slice_0001.tif
    load_000/
    load_001/
    metadata/
```

Create a metadata sidecar:

```bash
rockct metadata-template \
  --sample-id sample_001 \
  --voxel-size 2.5 2.5 2.5 \
  --output data/raw/sample_001/metadata/reference_hr.json
```

Axis order is always `Z Y X`, and voxel size is specified in micrometres.
Never infer physical voxel spacing from the TIFF dimensions.

For a cylindrical core surrounded by air, use `--mask-mode auto`. If the
volume has already been cropped so every voxel belongs to the specimen, use
`--mask-mode full`. Always inspect the resulting `sample_mask.tif` before
interpreting the numbers.

## Scientific conventions

- `True` in a void mask means pore or crack space.
- Void connectivity defaults to 26-neighbour connectivity in 3D, paired with
  6-neighbour background connectivity.
- The Euler characteristic is computed as
  `chi = beta_0 - beta_1 + beta_2`.
- `beta_0` counts void components, `beta_1` tunnels, and `beta_2` cavities.
- Exterior air is excluded by the sample mask.
- Internal void/solid interface area excludes the external sample boundary.
- Results should be compared across threshold and model samples; a single
  binary mask is not a complete uncertainty analysis.

## Repository map

```text
src/rockct/
  cli.py           command-line entry points
  io.py            TIFF and NumPy volume I/O
  metadata.py      acquisition metadata schema
  segmentation.py  normalization, sample masking, binary segmentation
  synthetic.py     reproducible HR/LR test volumes
  superresolution.py interpolation and paired-image validation baselines
  topology.py      global and local morphology/topology
tests/              known-geometry and workflow tests
```

The next milestone will add paired HR/LR registration, learned restoration,
specimen-level dataset splits, and a small 2.5D/3D super-resolution training
pipeline. See [`docs/ROADMAP.md`](docs/ROADMAP.md) for the staged research and
implementation plan.
