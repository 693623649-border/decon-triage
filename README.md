# DeCon-Triage

Research code for *When Valid Audits Are Not Enough*, a chronological replay study of Windows executable triage under a fixed weekly review budget and delayed labels. The study uses EMBER2024 Win32 and BODMAS.

The original annotated Python files are preserved in the source snapshot attached to the [v2.2.0 archive](https://github.com/693623649-border/paper3-decon-triage/releases/tag/v2.2.0-archive.1).

## Run a synthetic replay

Use Python 3.11 or later. From the repository root, run:

```sh
python -m pip install -e .
python scripts/run_experiment.py --mode dry_run_synthetic --no-wandb --out-dir /tmp/decon-triage-smoke
```

The replay writes `summary.json` to the output directory. To run the regression tests, install `pytest` and run `python -m pytest -q tests`.

## Reproduce the study

- `planning/PREREG.json` defines the hypotheses, metrics and seeds 42–46. `configs/split_lock.json` defines the chronological partitions, data sources and review protocol.
- `src/decon_triage/` implements the stream, allocation, audit estimators, controller and statistics. `scripts/run_experiment.py --help` lists the experiment modes and required inputs.
- Real-data runs use the `cloud` optional dependencies and the `thrember` Git revision recorded in the split lock. The Google Drive adapter is included in `scripts/paper_drive.py`. Use your own authorized storage credentials for cloud runs.
- `manuscript/data/paper3_frozen_tables.json` contains the aggregate numerical inputs to the figures and tables. With `matplotlib` installed, run `python scripts/generate_figures.py` and `python scripts/export_latex_tables.py` to regenerate them. The separate manuscript audit expects the authors' TeX, BibTeX and highlights files in `manuscript/`.
