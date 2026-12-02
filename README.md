# Which evolutionary brain changes can fossil endocasts reveal?

Code for the HEB final talk "Reverse-engineering human brain evolution".

1. Put the Melchionna et al. 2025 data in `data/melchionna2025/` (see `data/README.md`).
2. Run `notebooks/1_analyses.ipynb`. It holds the code for every analysis in the talk, in talk order, and prints the numbers shown on the slides.
   By default it does a quick run (about 20 minutes) with fewer simulated fossils: 25,764 instead of 65,992, from a coarser grid of simulated changes.
   Only the simulation-based numbers change, and only slightly (for example, power for an extra 10° is 34% instead of 33%).
   Set `FULL_RUN = True` in the first cell for the full run that reproduces the talk exactly (about an hour).
3. Run `notebooks/2_charts.ipynb`. It holds the code for every chart in the talk and shows each one under its cell.

The analysis and chart code lives in the notebook cells. The four modules in `code/` hold only the shared functions the cells import:
Procrustes alignment, size models, PCA + ridge, deformations and the grid posterior (`common_int.py`, `common_reorg.py`, `mosaic_common.py`),
and surface rendering (`surfaces.py`). `inputs/` holds five small tables from earlier stages of the project
(reconstruction-error library, landmark regions, other hominin records and their calibrated version, brain–endocast gains from 75 paired scans).
Results go to `out/` and charts to `figures/`. Python 3.12 with `requirements.txt`.

Repository developed and organized with AI assistance (Claude).
