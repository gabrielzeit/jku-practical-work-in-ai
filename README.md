# 2D Airfoil Aerodynamic Surrogate Modeling

Fast, reproducible neural surrogates (`CNN1D` baseline and `Transolver` physics-attention surrogate) trained on XFoil 2D airfoil simulations to predict surface pressure distributions (`Cp`) and integral aerodynamic coefficients (`CL`, `CD`, `CM`).
Designed with a modular `BaseSimulator` and AirfRANS-compatible surface point format for seamless extension to multi-fidelity RANS surrogates.

## Pipeline Architecture

```mermaid
flowchart LR
    G["Geometry Generator<br/>(NACA4 & CST)"] --> S["XFoil / BaseSimulator<br/>(Parallel + Timeout)"]
    S --> D["HDF5 & Parquet Dataset<br/>(Converged Cases)"]
    D --> SP["Geometry-Grouped Split<br/>(Train / Val / Test)"]
    SP --> T["Baseline (CNN1D) &<br/>Surrogate (Transolver)"]
    T --> E["Multi-Seed Eval,<br/>Wilcoxon Test & Speedup"]
    E --> R["Report Figures &<br/>Comparison Tables"]
```

## Quickstart (One Command via Docker)

Requires only Docker (no local Python or XFoil installation):

```bash
make docker-demo
```

This builds the container with XFoil + Python 3.11, runs the `configs/smoke.yaml` end-to-end pipeline (8 airfoils, 2 training epochs across 2 seeds), and writes all figures and tables to `artifacts/smoke/report/`.

## Workflows

| Task | Command |
| :--- | :--- |
| Run unit tests & lint | `make test && make lint` |
| Run full suite (incl. XFoil integration) | `make docker-test` |
| Generate full dataset (`configs/datagen.yaml`) | `make datagen` |
| Train baseline & surrogate | `make train` |
| Evaluate & generate report | `make eval` |
| Run smoke demo locally | `make reproduce-report` |

## Local `uv` Setup (Fallback)

Requires Python 3.11+ and `xfoil` on `PATH` for simulation/integration tests:

```bash
uv sync --extra dev
uv run pytest -m "not integration"
uv run ruff check src scripts tests
```
