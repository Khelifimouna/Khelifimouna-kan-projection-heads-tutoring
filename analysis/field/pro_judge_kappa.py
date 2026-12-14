# Agreement of the Gemini 3.1 Pro judge (MGS-19) with the consensus and the external annotator
# on the 74 annotated answers of the first study (Table "LLM judges", rows Gemini 3.1 Pro).
# Inputs: ext_merged.csv (not public, available on request: id, split, cons, e = external label,
#         llm = first Gemini 3.6 Flash P0 run; labels coded 0 uncorrected, 1 partial, 2 fully)
#         results/raw/llm_judge_pro_labels.csv (public)
# Usage: python pro_judge_kappa.py ext_merged.csv ../../results/raw/llm_judge_pro_labels.csv
import sys
import pandas as pd
from sklearn.metrics import cohen_kappa_score as kappa
from scipy.stats import binomtest

M = {'uncorrected': 0, 'partially_corrected': 1, 'fully_corrected': 2}
d = pd.read_csv(sys.argv[1]).set_index('id')
pro = pd.read_csv(sys.argv[2])
for prompt, g in pro.groupby('prompt'):
    x = d.join(g.set_index('id').llm_label.map(M).rename('pro'))
    dev, test = x[x.split == 'dev'], x[x.split == 'test']
    judge_ok, form_ok = test.pro == test.cons, test.form == test.cons
    b, c = int((judge_ok & ~form_ok).sum()), int((~judge_ok & form_ok).sum())
    print(f"{prompt}: dev kappa {kappa(dev.cons, dev.pro):.2f} | test acc {judge_ok.mean():.3f} "
          f"kappa {kappa(test.cons, test.pro):.2f} | test kappa vs external {kappa(test.e, test.pro):.2f} | "
          f"McNemar judge-only {b} form-only {c} p={binomtest(b, b + c).pvalue:.3f} | "
          f"same label as Flash run 1: {(x.pro == x.llm).sum()}/74")
