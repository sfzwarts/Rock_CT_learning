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

## Documentation map

- [Framework guide](docs/FRAMEWORK.md): full overview of capabilities,
  workflows, outputs, and how to start different investigations.
- [Roadmap](docs/ROADMAP.md): staged research plan and what is still missing.
- [Data guide](data/README.md): suggested local data layout and metadata notes.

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
- List super-resolution model options, including local baselines and external
  research adapters for U-Net, EDSR-style CNNs, SwinIR, HAT, DreamSR, TEASR,
  and TSD-SR.
- Track crack-candidate objects through aligned binary timepoints and export
  per-crack Betti numbers plus global morphology through time.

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

rockct make-comparison \
  --low demo_data/reference_lr.tif \
  --upscaled outputs/sr_baseline/sr_cubic.tif \
  --reference demo_data/reference_hr.tif \
  --output outputs/sr_baseline/comparison_slices.png

rockct view-comparison \
  --low demo_data/reference_lr.tif \
  --upscaled outputs/sr_baseline/sr_cubic.tif \
  --reference demo_data/reference_hr.tif \
  --metadata demo_data/reference_hr.json

rockct sr-methods
```

The analysis writes:

- `void_mask.tif`: binary pore/void mask.
- `sample_mask.tif`: region used as the physical sample.
- `analysis.json`: metadata, threshold, global topology, and morphology.
- `local_metrics.csv`: optional block-wise topology measurements.

The SR baseline writes `sr_cubic.tif`, its derived metadata, and a
`comparison.json` containing image, segmentation, and physical comparisons.
The `make-comparison` command creates corresponding axial, coronal, and
sagittal views without requiring a GUI.

The optional napari viewer opens five aligned layers: HR reference, upscaled
candidate, linearly displayed LR, absolute error, and a void-comparison label
map. Toggle layers with the eye icons, use the bottom slider to move through Z,
and click the 2D/3D button to render the volume. In the void-comparison layer,
label 1 occurs in both segmentations, 2 is missed by the candidate, and 3 is
extra in the candidate.

## Super-resolution model options

Run:

```bash
rockct sr-methods
rockct sr-methods --json
```

RockCT separates three things that are often mixed together too early:

1. The model architecture.
2. The degradation model used to create or match LR/HR pairs.
3. The validation target, especially void topology and crack statistics.

The current package can run 3D linear/cubic interpolation immediately. It also
contains optional PyTorch scaffolds for compact 2D/2.5D U-Net and EDSR-style
models, but those need trained CT-specific checkpoints before their output has
scientific meaning. Larger models are registered as external adapters so they
can be compared later without vendoring huge research repositories.

| Method | Working idea | Why it may help | Main risk |
| --- | --- | --- | --- |
| Linear/cubic interpolation | Deterministic resizing in 3D. | Fast lower bound and sanity check. | Adds samples, not information. |
| U-Net | Encoder-decoder with skip connections; can be trained slice-wise or with neighbouring slices as channels. | Good small-data image-to-image baseline; also fits the pore/crack classifier idea. | Slice-wise output can flicker along Z if not trained/validated in 3D. |
| EDSR-style CNN | Residual CNN learns the HR-LR correction. | Strong conservative SR baseline for paired rock CT. | Optimizing PSNR can still miss topology. |
| SwinIR | Transformer blocks attend inside shifted windows. | Good non-generative restoration benchmark. | Needs CT-specific training; natural-image weights are not enough. |
| HAT | Hybrid channel attention plus window attention and overlapping cross-window attention. | Stronger context use than basic window transformers. | More capacity can overfit small paired datasets. |
| DreamSR / TEASR / TSD-SR | Diffusion or distilled-diffusion real-image SR. | Useful later as perceptual/generative benchmarks. | Highest hallucination risk for cracks and pores. |

For rock CT, the order I would trust is: interpolation baseline -> EDSR/U-Net
trained on your paired LR/HR scans -> SwinIR/HAT if we have enough patches ->
diffusion-style methods only after topology validation is already strict.

### 2D, 2.5D, or 3D?

Most SR papers are 2D. For a 3D CT volume there are three practical levels:

- 2D: super-resolve every slice independently. This is easiest and cheap, but
  may create discontinuities between slices.
- 2.5D: feed neighbouring slices as input channels and predict the centre HR
  slice. This is usually the best first compromise on a laptop.
- 3D: use 3D convolutions or 3D attention. This best respects cracks as volumes,
  but memory and paired-data requirements grow quickly.

So yes: we can extend 2D recognition into 3D, but we should do it explicitly
and validate Z-continuity, not silently pretend a stack of independent 2D
predictions is a true 3D model.

Relevant starting references:

- Ronneberger et al., [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597).
- Bezerra et al., [Discrimination of pores and cracks in iron ore pellets using deep learning neural networks](https://doi.org/10.1590/0370-44672019730119).
- Wang et al., [Super Resolution Convolutional Neural Network Models for Enhancing Resolution of Rock Micro-CT Images](https://arxiv.org/abs/1904.07470).
- Wang et al., [Boosting Resolution and Recovering Texture of micro-CT Images with Deep Learning](https://arxiv.org/abs/1907.07131).
- Jackson et al., [Deep learning of multi-resolution X-Ray micro-CT images for multi-scale modelling](https://arxiv.org/abs/2111.01270).
- Liang et al., [SwinIR: Image Restoration Using Swin Transformer](https://arxiv.org/abs/2108.10257).
- Chen et al., [Activating More Pixels in Image Super-Resolution Transformer](https://arxiv.org/abs/2205.04437) and [HAT: Hybrid Attention Transformer for Image Restoration](https://arxiv.org/abs/2309.05239).
- Dong et al., [DreamSR](https://arxiv.org/abs/2605.15682), Gao et al., [TEASR](https://arxiv.org/abs/2606.16188), and Dong et al., [TSD-SR](https://arxiv.org/abs/2411.18263).

## Crack tracking

The crack tracker works on aligned binary timepoints. You can give it either:

- void masks, where `True` means pore or crack space; or
- already-classified crack masks from manual labels or a trained model.

For void masks, the current baseline defines crack-candidate growth as newly
opened void space:

```text
new void at t = void(t) and not void(t-1)
tracked crack at t = surviving previous crack labels + new void growth
```

Each connected crack candidate receives a persistent track ID. The output
contains per-object volume, centroid, bounding box, Euler characteristic, Betti
numbers, and interface metrics, plus global morphology for the whole void mask
at every timepoint.

Example:

```bash
rockct trace-cracks \
  outputs/load_000/void_mask.tif \
  outputs/load_001/void_mask.tif \
  outputs/load_002/void_mask.tif \
  --metadata data/raw/sample_001/metadata/reference_hr.json \
  --output outputs/crack_tracking \
  --input-kind void
```

This writes:

- `crack_tracks_t000.tif`, `crack_tracks_t001.tif`, ...: label volumes where
  each integer is a persistent crack ID.
- `crack_objects.csv`: per-crack measurements at every timepoint.
- `global_morphology.csv`: whole-sample porosity, Euler characteristic, Betti
  numbers, and interface metrics through time.
- `crack_tracking.json`: provenance, parameters, warnings, and all records.

The attached Bezerra et al. paper is important because it shows the limitation
clearly: pores and cracks can have the same CT intensity, so intensity
thresholding alone cannot tell them apart. Their solution was to segment the
void region, manually label representative pores and cracks on a small number
of slices, and train a U-Net to classify the discontinuities. RockCT's current
tracker gives us the time-evolution scaffold; the next step is to replace or
augment the growth heuristic with a trained pore/crack probability map.

Run `rockct --help` or `rockct analyze --help` for all options.

## Starting a real investigation

For a first real dataset, do not start by training the biggest model. Start by
making the data comparable and auditable.

### 1. Prepare a paired LR/HR super-resolution dataset

Use this when you have the same sample scanned at low and high resolution.

```bash
rockct prepare-sr-pair \
  --low data/raw/sample_001/reference_lr.tif \
  --low-metadata data/raw/sample_001/metadata/reference_lr.json \
  --high data/raw/sample_001/reference_hr.tif \
  --high-metadata data/raw/sample_001/metadata/reference_hr.json \
  --output data/interim/sample_001/sr_pair
```

This writes:

- `low_on_high_grid.tif`: LR scan resampled onto the HR grid for checking.
- `registered_hr.tif`: HR scan rigidly translated onto the LR frame.
- `pair_registration.json`: estimated translation and provenance.

Then extract ML-ready patches:

```bash
rockct prepare-sr-patches \
  --low data/raw/sample_001/reference_lr.tif \
  --low-metadata data/raw/sample_001/metadata/reference_lr.json \
  --high data/interim/sample_001/sr_pair/registered_hr.tif \
  --high-metadata data/interim/sample_001/sr_pair/registered_hr.json \
  --output data/processed/sample_001/sr_patches \
  --patch-size 128 128 \
  --stride 64 64 \
  --context-slices 3
```

`--context-slices 3` is the first 2.5D option: the model sees the current LR
slice plus one neighbour above and below, then predicts the centre HR slice.

### 2. Train a first local SR model

Install the ML extra only when you are ready to train:

```bash
python -m pip install -e '.[ml]'
```

Then train a compact baseline:

```bash
rockct train-sr \
  --patches data/processed/sample_001/sr_patches \
  --output checkpoints/sample_001_edsr \
  --model edsr2d \
  --scale 2 \
  --epochs 20 \
  --batch-size 4
```

For a first laptop run, use fewer patches and epochs. For serious results,
split by specimen or spatial block; do not randomly mix neighbouring patches
from the same region into both training and validation.

### 3. Apply and validate the trained SR model

```bash
rockct sr-infer \
  data/raw/sample_001/reference_lr.tif \
  --checkpoint checkpoints/sample_001_edsr/model.pt \
  --reference data/interim/sample_001/sr_pair/registered_hr.tif \
  --output outputs/sample_001/sr_edsr

rockct validate-sr \
  --candidate outputs/sample_001/sr_edsr/sr_learned.tif \
  --reference data/interim/sample_001/sr_pair/registered_hr.tif \
  --metadata data/interim/sample_001/sr_pair/registered_hr.json \
  --output outputs/sample_001/sr_edsr_validation
```

Validation reports image metrics, binary void overlap, porosity, Euler
characteristic, Betti numbers, and interface area for candidate versus HR.
That is the important bit: SR is only useful if it preserves physically relevant
structure, not merely if it looks sharp.

### 4. Trace cracks through time

First segment each loading stage:

```bash
rockct analyze data/raw/sample_001/load_000.tif \
  --metadata data/raw/sample_001/metadata/load_000.json \
  --output outputs/sample_001/load_000 \
  --mask-mode full
```

Repeat for `load_001`, `load_002`, and so on. Then trace:

```bash
rockct trace-cracks \
  outputs/sample_001/load_000/void_mask.tif \
  outputs/sample_001/load_001/void_mask.tif \
  outputs/sample_001/load_002/void_mask.tif \
  --metadata data/raw/sample_001/metadata/load_000.json \
  --output outputs/sample_001/crack_tracking \
  --input-kind void
```

The key file is `crack_objects.csv`. Each row has:

- `event_id`: stable identifier such as `t003_track00007`.
- `event_type`: `crack_initiation`, `crack_propagation`,
  `crack_coalescence`, `crack_branching_or_split`, or stable/initial labels.
- `evidence_terms`: temporal growth, sheet-like geometry, spatial coherence,
  and topology/connectivity evidence.
- `delta_void_voxels`, `delta_euler_characteristic`, `delta_beta_0_components`,
  `delta_beta_1_tunnels`, and `delta_beta_2_cavities`.

These are rule-based interpretability identifiers, not calibrated ML
probabilities yet. The crack-identification review in
`MicroCT_crack_identification_review.docx` supports this multi-evidence
approach: attenuation alone usually gives void space, while defensible crack
interpretation needs temporal growth, sheet-like geometry, continuity, and
ideally deformation/DVC evidence. A future supervised crack model should use
channels such as current scan, reference scan, registered difference, sheetness,
void mask, and optional DVC strain/decorrelation maps.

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
  registration.py  rigid registration for paired scans
  segmentation.py  normalization, sample masking, binary segmentation
  sr_data.py       paired LR/HR patch extraction for learned SR
  synthetic.py     reproducible HR/LR test volumes
  cracks.py        crack-candidate tracking and per-crack topology
  superresolution.py interpolation and paired-image validation baselines
  ml/              optional learned SR model scaffolds
  topology.py      global and local morphology/topology
  visualization.py static orthogonal slice comparisons
tests/              known-geometry and workflow tests
```

The next milestone will add paired HR/LR registration, learned restoration,
specimen-level dataset splits, and a small 2.5D/3D super-resolution training
pipeline. See [`docs/ROADMAP.md`](docs/ROADMAP.md) for the staged research and
implementation plan.
