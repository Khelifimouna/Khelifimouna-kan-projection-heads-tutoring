# Spline projection heads and task-specialised agents for answer evaluation

Code and experiment logs for the article
*"Spline Projection Heads and Task-Specialised Agents for Robust, Lightweight Answer Evaluation in a Multi-Agent Language-Tutoring System"*
(M. Khelifi, S. Bouazizi, H. Ltifi; submitted to the *Journal of Universal Computer Science*).

Live demo of the revised system: https://huggingface.co/spaces/mounam/English-Tutor-Agents

## Contents

```
experiments/          Kaggle notebooks (V1, V3–V6) for the controlled results, and scripts
                      MGS-07 to MGS-20 for the additional experiments (see experiments/README.md)
results/raw/          Per-run logs (head × encoder × dimension × regime × seed)
results/derived/      Aggregated tables and statistical tests used in the paper
analysis/controlled/  Scripts: aggregation, Wilcoxon + Holm tests, LaTeX tables
analysis/sts/         Overlap with STS-B and leave-one-encoder-out analysis
analysis/field/       Scripts for the two field studies (data not included, see below)
plan_analyse.md       Analysis plan of the second collection (timestamped during the collection)
plan_analyse_ecarts.md  Deviations from the analysis plan
app/                  Multi-agent tutoring app (form agent, meaning agent, judge agent,
                      Teacher, Planner, Reporter)
models/               Deployed KAN projection head (kan_head_minilm_d128.pt)
```

## Reproducing the tables

```bash
pip install pandas numpy scipy
cd analysis/controlled
python merge6.py ../../results/raw      # aggregate tests
python tables.py ../../results/raw      # writes the tab_*.tex files
```

Controlled experiments: STS-Benchmark train for training; STS-B test and STS12–16, SICK-R (MTEB versions) for evaluation; Spearman correlation; five seeds per configuration.

## Field studies

- `analysis/field/final_eval.py`, `simple_rule_baselines.py`: first study (74 annotated answers).
- `analysis/field/collecte_analysis.py`: confirmation on the newly collected answers (form agent, external annotator, judge agent, disagreement between agents).
- `analysis/field/agent_protocol_replay.py`, `planner_replay.py`: replay of the coordination protocol and of the Planner.
- The LLM-judge prompts (P0 and P1) are given verbatim in `experiments/MGS-16-llm-judge-open.py`.

These scripts read annotation files that are not public; they are available from the corresponding author on reasonable request.

## Running the app locally

```bash
cd app
pip install -r requirements.txt
cp ../models/kan_head_minilm_d128.pt .
export GEMINI_API_KEY=...   # only the Teacher and the judge agent call the LLM
python main.py
```

The form and meaning agents run locally on CPU without any API key.

## Data and privacy

Learner answers, annotation files and learner profiles are **not** part of this repository. Answers were collected under pseudonyms and used anonymously.

## Citation

Please cite the article (reference to be added on publication) and the earlier conference paper:
Khelifi M, Bouazizi S, Ltifi H. Multi-agent coordination for adaptive language tutoring: separating verifiable scoring from generative feedback. ICAART 2027.
