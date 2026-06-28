# Local data

Experimental volumes belong below `data/raw/` and are ignored by Git.
Generated intermediate and processed volumes belong below `data/interim/` and
`data/processed/`. Do not commit confidential scans or large model artifacts.

For the first real-data run, provide:

- One high-resolution reference TIFF stack.
- Its paired low-resolution scan of the same specimen and region.
- Two or three reconstructed dynamic load steps, if available.
- Voxel spacing in Z, Y, X order.
- Scanner name and acquisition/reconstruction settings where known.

Raw projections, flat fields, and dark fields should be preserved separately;
the current package reads reconstructed volumes only.

