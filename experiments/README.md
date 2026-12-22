# Experiment scripts

The per-run logs of the main controlled experiments (heads on frozen encoders, ablations,
additional encoders, deployment cost, stronger baselines) are in `results/raw/`
(`runs_v1_*`, `runs_v3_*`, `runs_v4_*`, `deployment_cost_v5.csv`, `runs_v6_*`).

## Additional experiments

| File | Content | Output in `results/raw/` |
|---|---|---|
| `MGS-08-mechanism.py` | Origin of the gain: per-dimension reshaping (SepSpline-Lin) and whitening | `means_mechanism.csv`, `summary_mechanism.csv` |
| `MGS-09-latency.py` | Reproducible CPU latency (1 thread, 200 public STS-B pairs x 3) | `latency_reproducible.csv` |
| `MGS-10-improve.py` | Spline smoothing, weight EMA, multi-layer input | `summary_improve.csv` |
| `MGS-11-ensemble.py` | Ensembles of heads, residual head, finer grid | `runs_ensemble.csv`, `summary_ensemble.csv` |
| `MGS-12-meaning-wmt.py` | Meaning agent on WMT direct-assessment judgements | `wmt_summary.csv` |
| `MGS-13-meaning-improve.py` | Heads trained on translation judgements (train 2017-18, val 2019, test 2020) | `wmt_improve_summary.csv` |
| `MGS-14-grid-fourier.py` | Wider grid and Fourier basis | `runs_grid_fourier.csv`, `summary_grid_fourier.csv` |
| `MGS-20-overlap.py` | Overlap between STS-B and the transfer datasets | `runs_overlap.csv` |
| `MGS-07`, `MGS-15`, `MGS-16`, `MGS-18`, `MGS-19` | LLM-judge experiments (prompts P0 and P1 in `MGS-16-llm-judge-open.py`) | — |

The scripts need a GPU for training (a CPU is enough for the latency and judge scripts); no private data is needed.
