# RockCT roadmap

## Milestone 0 — auditable baseline (implemented)

- TIFF/NumPy loading and acquisition metadata.
- Synthetic paired HR/LR data.
- Binary rock–void segmentation.
- Global and windowed morphology/topology.
- Cubic interpolation and paired HR comparison.
- Known-geometry tests for components and tunnels.

## Milestone 1 — physically validated restoration and SR

1. Register and crop paired HR/LR volumes in physical coordinates.
2. Add nearest, linear, cubic, and denoising baselines.
3. Split train/validation/test data by specimen, never by random slices.
4. Train a small 2.5D deterministic residual model at 2×.
5. Train a patch-based 3D model once the data path is stable.
6. Compare greyscale, segmentation, morphology, topology, and uncertainty.
7. Test scanner transfer separately from same-scanner performance.

PyTorch is intentionally not a core dependency. Add it with:

```bash
python -m pip install -e '.[ml]'
```

## Milestone 2 — crack evolution

1. Rigidly align each load step.
2. Estimate intact-material deformation using DVC.
3. Advect the initial pore probability into each deformed state.
4. Detect new, growing, merging, and closing void events.
5. Build a temporal component/event graph.
6. Relate topology changes to strain and loading data.
7. Propagate registration, restoration, and segmentation uncertainty.

SPAM is the leading DVC candidate, but it is GPL-3.0. Its integration and the
repository's long-term license must be decided explicitly before distribution.

## Milestone 3 — mineral context

1. Add CT attenuation groups without calling them validated minerals.
2. Add interactive corrections and active-learning samples.
3. Register sparse SEM-EDS or micro-XRF labels when available.
4. Quantify intragranular, intergranular, and phase-boundary crack events.
5. Report mineral-specific results only where labels are identifiable.

## Cross-cutting requirements

- Preserve all physical units and scanner provenance.
- Keep transformations and masks as first-class outputs.
- Make uncertainty machine-readable, not merely a coloured overlay.
- Record model, code, data split, and threshold versions for every result.
- Require a classical baseline and a held-out specimen for every learned model.

