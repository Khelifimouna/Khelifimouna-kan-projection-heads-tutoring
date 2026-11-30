# Kaggle notebooks

Place the six Kaggle notebooks here (Kaggle: File → Download notebook, `.ipynb`):

| File | Content | Output in `results/raw/` |
|---|---|---|
| `v1_frozen_silver_e2e.ipynb` | Heads on frozen encoders (R1), silver pairs (R2), first end-to-end runs | `runs_v1_frozen_silver_e2e.csv` |
| `v3_ablations.ipynb` | SiLU-Lin, KAN-noBase ablations; tuned end-to-end (R3) | `runs_v3_ablation_frozen.csv`, `runs_v3_e2e.csv` |
| `v4_generalisation.ipynb` | Additional encoders (BGE, E5, GTE, MPNet, MiniLM-FT) | `runs_v4_generalisation.csv` |
| `v5_deployment.ipynb` | ONNX/int8 export, CPU latency, deployed head | `deployment_cost_v5.csv`, `models/kan_head_minilm_d128.pt` |
| `v6_strong_baselines.ipynb` | Linear-wd0.1, MLP-drop0.3, Matryoshka-Adaptor | `runs_v6_strong_baselines.csv` |

All runs: 5 seeds (0–4), GPU T4, `Save Version → Save & Run All (Commit)`.

## Additional experiments (journal revision)

| File | Content | Output in `results/raw/` |
|---|---|---|
| `MGS-08-mechanism.py` | Origin of the gain: per-dimension reshaping (SepSpline-Lin) and whitening | `runs_mechanism.csv`, `summary_mechanism.csv` |
| `MGS-09-latency.py` | Reproducible CPU latency (1 thread, 200 public STS-B pairs x 3) | `latency_reproducible.csv` |
| `MGS-10-improve.py` | Spline smoothing, weight EMA, multi-layer input | `runs_improve.csv`, `summary_improve.csv` |
| `MGS-11-ensemble.py` | Ensembles of heads, residual head, finer grid | `runs_ensemble.csv`, `summary_ensemble.csv` |
| `MGS-12-meaning-wmt.py` | Meaning agent on WMT direct-assessment judgements | `wmt_correlations.csv`, `wmt_summary.csv` |
| `MGS-13-meaning-improve.py` | Heads trained on translation judgements, temporal split (train 2017-18, val 2019, test 2020) | `wmt_improve_per_lp.csv`, `wmt_improve_summary.csv` |

All notebooks run on Kaggle (GPU T4 or CPU) with `Save Version > Save & Run All`; no private data is needed.
