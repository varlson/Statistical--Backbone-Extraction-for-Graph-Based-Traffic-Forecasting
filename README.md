# Statistical Backbone Extraction for Graph-Based Traffic Forecasting

This repository contains the executable experimental core for the anonymous submission *Statistical Backbone Extraction for Graph-Based Traffic Forecasting*. It evaluates whether the directed, weighted traffic graph can be replaced by statistical backbones without changing the forecasting protocol.

The implementation includes Disparity Filter (DF), Noise-Corrected (NC), DCRNN, Graph WaveNet, MTGNN, and ASTGCN-r. Graph WaveNet and MTGNN use only the supplied graph; adaptive graph learning is disabled.

## Installation

Use Python 3.10 or newer and install the dependencies in an isolated environment.

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Local data

Data are deliberately not included. Follow [data/README.md](data/README.md) to place locally prepared METR-LA and PEMS-BAY arrays below `data/`.

## Commands

Inspect a command without training:

```bash
.venv/bin/python -m pipeline.main sweep-experiment --config configs/sweep/dcrnn.json --dry-run
.venv/bin/python -m pipeline.main forecast --config configs/final/DCRNN/metr-la/original.json --dry-run
.venv/bin/python -m pipeline.main test --protocol configs/final/DCRNN/metr-la/protocol.json --dry-run
```

Generate candidate backbone files:

```bash
.venv/bin/python -m pipeline.main build-backbones --datasets metr-la pems-bay --method disp_fil --alpha 0.17 0.21
.venv/bin/python -m pipeline.main build-backbones --datasets metr-la pems-bay --method nois_corr --delta 1.28 1.64
```

Run a validation-only sweep, a frozen forecasting condition, and the final test summary:

```bash
.venv/bin/python -m pipeline.main sweep-experiment --config configs/sweep/dcrnn.json
.venv/bin/python -m pipeline.main forecast --config configs/final/DCRNN/metr-la/original.json
.venv/bin/python -m pipeline.main test --protocol configs/final/DCRNN/metr-la/protocol.json
```

The sweep never evaluates the test partition. `forecast` selects its checkpoint by validation MAE and then writes test predictions and metrics. `test` compares the three frozen graph conditions on the common node population recorded by the sweeps.

## Scope

This release intentionally excludes raw datasets, experiment outputs, automated preprocessing, visualization, statistical post-processing, and automated tests. It is designed for source-code inspection and execution of the backbone extraction, sweep, forecast, and test commands described in the paper.
