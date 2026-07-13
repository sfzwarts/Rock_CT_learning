# RockCT framework guide

RockCT is a research framework for turning rock micro-CT image stacks into
interpretable measurements of microstructural evolution. The core idea is not
only to make sharper images or prettier segmentations, but to preserve a chain
of evidence:

```text
scan metadata
  -> registered greyscale volumes
  -> rock/void or crack masks
  -> super-resolution/restoration candidates
  -> physical and topological measurements
  -> crack/event identifiers through time
  -> validation and uncertainty reports
```

The framework is intentionally conservative. A result should be inspectable as
images, reproducible as files, and explainable as measurements.

## Current capabilities

| Area | What works now | Main outputs |
| --- | --- | --- |
| Data loading | Multipage TIFF, directories of TIFF slices, and NumPy `.npy` volumes. | Loaded ZYX volumes. |
| Metadata | JSON sidecars for sample ID, scan ID, voxel size, scanner notes, load step, and acquisition settings. | `*.json` metadata files. |
| Segmentation | Robust greyscale normalization, sample-mask estimation, Otsu or fixed-threshold void segmentation. | `void_mask.tif`, `sample_mask.tif`, `analysis.json`. |
| Morphology and topology | Porosity, void volume, voxel-interface area, Euler characteristic, Betti numbers, percolation, and local window metrics. | `analysis.json`, `local_metrics.csv`. |
| SR baselines | 3D linear/cubic interpolation and validation against paired HR data. | `sr_cubic.tif`, `comparison.json`, `sr_validation.json`. |
| Learned SR scaffold | LR/HR registration, paired patch extraction, compact 2D/2.5D U-Net and EDSR-style training/inference. | `patch_*.npz`, `model.pt`, `sr_learned.tif`. |
| SR model registry | Descriptions of interpolation, U-Net, EDSR, SwinIR, HAT, DreamSR, TEASR, and TSD-SR. | `rockct sr-methods`. |
| Visualization | Static orthogonal comparison PNGs and optional napari layer viewer. | `comparison_slices.png`, interactive viewer. |
| Crack tracking | Track crack candidates or pre-classified crack masks through aligned timepoints. | `crack_tracks_t*.tif`, `crack_objects.csv`, `global_morphology.csv`. |
| Event identifiers | Rule-based labels for initiation, propagation, coalescence, branching/splitting, and stable candidates. | `event_id`, `event_type`, `evidence_terms` columns. |

## What RockCT does not claim yet

These are deliberate boundaries, not failures:

- It does not yet provide calibrated mineral segmentation.
- It does not yet include a validated trained crack classifier.
- It does not yet perform full deformation-aware DVC.
- The current surface-area estimator is a voxel-face proxy, not a fully
  validated isotropic Minkowski-functional estimator.
- Diffusion-style SR methods are documented as future adapters, not trusted
  quantitative crack-measurement tools.

In other words: the framework can already help you investigate, but every ML
result should still be compared against classical baselines, HR references,
manual labels, or repeat scans where possible.

## The main workflows

### 1. Inspect and analyze one CT volume

Use this when you have a single scan and want void segmentation plus physical
measurements.

```bash
rockct inspect data/raw/sample_001/reference_hr.tif \
  --metadata data/raw/sample_001/metadata/reference_hr.json

rockct analyze data/raw/sample_001/reference_hr.tif \
  --metadata data/raw/sample_001/metadata/reference_hr.json \
  --output outputs/sample_001/reference_hr \
  --mask-mode full \
  --local-window 64 64 64
```

Read first:

- `outputs/sample_001/reference_hr/analysis.json`
- `outputs/sample_001/reference_hr/void_mask.tif`
- `outputs/sample_001/reference_hr/local_metrics.csv`

Use napari or another image viewer to check the masks before trusting the
numbers.

### 2. Compare low-resolution and high-resolution scans

Use this when you have the same sample scanned at LR and HR.

```bash
rockct sr-baseline data/raw/sample_001/reference_lr.tif \
  --metadata data/raw/sample_001/metadata/reference_lr.json \
  --reference data/raw/sample_001/reference_hr.tif \
  --reference-metadata data/raw/sample_001/metadata/reference_hr.json \
  --output outputs/sample_001/sr_baseline

rockct make-comparison \
  --low data/raw/sample_001/reference_lr.tif \
  --upscaled outputs/sample_001/sr_baseline/sr_cubic.tif \
  --reference data/raw/sample_001/reference_hr.tif \
  --output outputs/sample_001/sr_baseline/comparison_slices.png
```

Read first:

- `comparison_slices.png`
- `comparison.json`

This tells you how much the simple interpolation baseline already changes
image similarity, void overlap, porosity, Euler characteristic, and Betti
numbers.

### 3. Prepare data for learned super-resolution

Use this before training any neural network. The goal is to create matching
LR/HR patch pairs.

```bash
rockct prepare-sr-pair \
  --low data/raw/sample_001/reference_lr.tif \
  --low-metadata data/raw/sample_001/metadata/reference_lr.json \
  --high data/raw/sample_001/reference_hr.tif \
  --high-metadata data/raw/sample_001/metadata/reference_hr.json \
  --output data/interim/sample_001/sr_pair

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

Read first:

- `data/interim/sample_001/sr_pair/pair_registration.json`
- `data/processed/sample_001/sr_patches/patch_dataset.json`
- a few `patch_*.npz` files, if you want to sanity-check patch shapes.

The `--context-slices 3` option is the first 2.5D mode: the model sees
neighbouring LR slices as channels and predicts the centre HR slice.

### 4. Train and apply a first SR model

Install PyTorch only when you are ready to train:

```bash
python -m pip install -e '.[ml]'
```

If PyTorch has trouble with Python 3.14 on macOS, create a Python 3.12 virtual
environment for ML experiments.

```bash
rockct train-sr \
  --patches data/processed/sample_001/sr_patches \
  --output checkpoints/sample_001_edsr \
  --model edsr2d \
  --scale 2 \
  --epochs 20 \
  --batch-size 4

rockct sr-infer data/raw/sample_001/reference_lr.tif \
  --checkpoint checkpoints/sample_001_edsr/model.pt \
  --reference data/interim/sample_001/sr_pair/registered_hr.tif \
  --output outputs/sample_001/sr_edsr

rockct validate-sr \
  --candidate outputs/sample_001/sr_edsr/sr_learned.tif \
  --reference data/interim/sample_001/sr_pair/registered_hr.tif \
  --metadata data/interim/sample_001/sr_pair/registered_hr.json \
  --output outputs/sample_001/sr_edsr_validation
```

Read first:

- `checkpoints/sample_001_edsr/training_report.json`
- `outputs/sample_001/sr_edsr/sr_inference.json`
- `outputs/sample_001/sr_edsr_validation/sr_validation.json`

For serious training, split by specimen or spatial block. Do not randomly mix
nearby patches from the same region into both training and validation.

### 5. Trace crack initiation and propagation through time

Use this when you have aligned timepoints from loading or deformation
experiments.

First segment each timepoint:

```bash
rockct analyze data/raw/sample_001/load_000.tif \
  --metadata data/raw/sample_001/metadata/load_000.json \
  --output outputs/sample_001/load_000 \
  --mask-mode full
```

Repeat for every load step. Then track:

```bash
rockct trace-cracks \
  outputs/sample_001/load_000/void_mask.tif \
  outputs/sample_001/load_001/void_mask.tif \
  outputs/sample_001/load_002/void_mask.tif \
  --metadata data/raw/sample_001/metadata/load_000.json \
  --output outputs/sample_001/crack_tracking \
  --input-kind void
```

Read first:

- `outputs/sample_001/crack_tracking/crack_objects.csv`
- `outputs/sample_001/crack_tracking/global_morphology.csv`
- `outputs/sample_001/crack_tracking/crack_tracks_t000.tif`
- `outputs/sample_001/crack_tracking/crack_tracking.json`

The `crack_objects.csv` file is the most useful “what happened?” table. It
contains:

- `event_id`: stable identifier, for example `t003_track00007`.
- `event_type`: initiation, propagation, coalescence, branching/splitting, or
  stable/initial candidate.
- `evidence_terms`: temporal growth, sheet-like geometry, spatial coherence,
  and topology/connectivity evidence.
- `delta_void_voxels`, `delta_euler_characteristic`, `delta_beta_0_components`,
  `delta_beta_1_tunnels`, and `delta_beta_2_cavities`.

The current event labels are rule-based identifiers. They are meant to guide
inspection and measurement, not replace validation.

## How to choose what to do first

| Goal | Start with | Then do |
| --- | --- | --- |
| “Can RockCT read my data?” | `rockct inspect` | Create metadata sidecars. |
| “Can I segment pores/voids?” | `rockct analyze` | Inspect `void_mask.tif` and tune threshold/mask mode. |
| “Is SR even useful?” | `rockct sr-baseline` | Compare topology against HR before ML. |
| “Can I train SR?” | `prepare-sr-pair`, `prepare-sr-patches` | `train-sr`, then `validate-sr`. |
| “Where do cracks grow?” | Segment timepoints, then `trace-cracks` | Inspect `crack_tracks_t*.tif` and `crack_objects.csv`. |
| “Can ML identify crack mechanisms?” | Build event tables and manual labels | Train a future pore/crack classifier. |
| “Can I visualize all of this?” | `make-comparison` or `view-comparison` | Load masks/labels in napari. |

## Recommended data layout

```text
data/raw/
  sample_001/
    reference_hr.tif
    reference_lr.tif
    load_000.tif
    load_001.tif
    metadata/
      reference_hr.json
      reference_lr.json
      load_000.json
      load_001.json

data/interim/
  sample_001/
    sr_pair/

data/processed/
  sample_001/
    sr_patches/

outputs/
  sample_001/
    sr_baseline/
    sr_edsr/
    sr_edsr_validation/
    load_000/
    load_001/
    crack_tracking/

checkpoints/
  sample_001_edsr/
```

Git ignores raw data, processed patches, outputs, and checkpoints by default.

## Interpreting the crack evidence

The crack-identification literature is cautious: CT attenuation usually
separates solid from void, not pore from crack. A defensible crack label should
combine several indicators:

1. It appears or enlarges relative to a registered earlier scan.
2. It is locally sheet-like or elongated.
3. It persists or extends coherently across time.
4. It changes connectivity or topology.
5. Ideally, it is supported by deformation/DVC evidence.

RockCT currently implements the first four as rule-based evidence columns. DVC
and supervised pore/crack classification are future additions.

## Where the code lives

```text
src/rockct/
  cli.py              command-line workflows
  io.py               TIFF/NumPy volume I/O
  metadata.py         physical metadata sidecars
  registration.py     rigid LR/HR registration helpers
  segmentation.py     normalization, masking, void segmentation
  sr_data.py          paired LR/HR patch extraction
  superresolution.py  SR registry, interpolation, validation metrics
  ml/
    sr_models.py      compact U-Net and EDSR-style models
    sr_training.py    optional PyTorch training loop
    sr_inference.py   optional PyTorch full-volume inference
  cracks.py           crack tracking, event IDs, topology deltas
  topology.py         morphology, Euler characteristic, Betti numbers
  visualization.py    static comparison figures
  interactive.py      optional napari viewer
```

## Development checks

After changing code, run:

```bash
.venv/bin/ruff check .
.venv/bin/pytest -q
.venv/bin/python -m pip check
git diff --check
```

