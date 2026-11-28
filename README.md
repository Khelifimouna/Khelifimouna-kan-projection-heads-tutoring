# Spline projection heads and task-specialised agents for answer evaluation

Code and experiment logs for the article
*"Spline Projection Heads and Task-Specialised Agents for Robust, Lightweight Answer Evaluation in a Multi-Agent Language-Tutoring System"*
(M. Khelifi, S. Bouazizi, H. Ltifi; submitted to *Multiagent and Grid Systems*).

Live demo of the revised system: https://huggingface.co/spaces/mounam/MultiAgent-KAN-English-Learning-v2

## Contents

```
experiments/          Kaggle notebooks (V1–V6) that produce all controlled results
results/raw/          Per-run logs (head × encoder × dimension × regime × seed)
results/derived/      Aggregated tables and statistical tests used in the paper
analysis/controlled/  Scripts: aggregation, Wilcoxon + Holm tests, LaTeX tables
analysis/field/       Scripts for the field validation (data not included, see data/field/)
app/                  Multi-agent tutoring app (form agent, meaning agent, Teacher, Planner, Reporter)
models/               Deployed KAN projection head
```

## Reproducing the tables

```bash
pip install pandas numpy scipy
cd analysis/controlled
python merge6.py ../../results/raw      # aggregate tests (Table 2)
python tables.py ../../results/raw      # writes the tab_*.tex files
```

Controlled experiments: STS-Benchmark train for training; STS-B test and STS12–16, SICK-R (MTEB versions) for evaluation; Spearman correlation; five seeds per configuration.

## Running the app locally

```bash
cd app
pip install -r requirements.txt
cp ../models/kan_head_minilm_d128.pt .
export GEMINI_API_KEY=...   # only the Teacher agent calls the LLM
python main.py
```

The form and meaning agents run locally on CPU without any API key.

## Data and privacy

Learner answers, annotation files and learner profiles are **not** part of this repository.

## Citation

Please cite the article (reference to be added on publication) and the earlier conference paper:
Khelifi M, Bouazizi S, Ltifi H. Multi-agent coordination for adaptive language tutoring: separating verifiable scoring from generative feedback. ICAART 2027.
