# PRE-SPECIFIED analysis of the held-out collection (written before the data were seen).
# Inputs : collecte_key_PRIVATE.csv (from collecte_prepare.py) and the annotation sheets, each with columns
#          "N°" and "Votre jugement" (entièrement / partiellement / non corrigée), for annotators A, B and the
#          external annotator E. Consensus = A and B, disagreements resolved by discussion (column "cons").
# Usage  : python collecte_analysis.py <key.csv> <consensus.xlsx> <external.xlsx> [student|colleague|all]
# Analyses (fixed in advance):
#  H1  form agent vs consensus: accuracy, Cohen kappa (95% bootstrap CI); compared with the external annotator.
#  H2  agents' disagreement (form != judge, only where the judge was consulted) vs human disagreement
#      (external != consensus): Fisher exact test.
#  H3  escalate (deployed) vs off (form alone): decided share, errors on decided answers, McNemar on the
#      answers where the two modes differ.
#  H4  lenient errors (verdict different from every human label).
import sys, numpy as np, pandas as pd
from sklearn.metrics import cohen_kappa_score as K
from scipy.stats import fisher_exact, binomtest
MAP = {"entièrement corrigée": 2, "partiellement corrigée": 1, "non corrigée": 0,
       "fully_corrected": 2, "partially_corrected": 1, "uncorrected": 0}
key = pd.read_csv(sys.argv[1])
def lab(path, col="Votre jugement"):
    s = pd.read_excel(path).set_index("N°")[col].astype(str).str.strip().str.lower().map(MAP)
    return s
key["cons"] = key.N.map(lab(sys.argv[2])); key["e"] = key.N.map(lab(sys.argv[3]))
key["form"] = key.form_label.map(MAP); key["judge"] = key.judge_label.map(MAP)
d = key.dropna(subset=["cons", "e", "form"]).copy()
GROUP = sys.argv[4] if len(sys.argv) > 4 else "student"          # main analysis: students (prefix E-)
if GROUP != "all": d = d[d.group == GROUP]
print(f"group analysed: {GROUP}")
rng = np.random.default_rng(0)
def boot_kappa(a, b, n=2000):
    a, b = np.asarray(a), np.asarray(b); v = []
    for _ in range(n):
        i = rng.integers(0, len(a), len(a)); v.append(K(a[i], b[i]))
    return np.percentile(v, [2.5, 97.5])
print(f"n = {len(d)} answers, {d.user_id.nunique()} learners")
for who in ["form", "e"]:
    lo, hi = boot_kappa(d.cons, d[who])
    print(f"H1 {who:5s} vs consensus: acc {(d[who]==d.cons).mean():.3f} kappa {K(d.cons, d[who]):.2f} [{lo:.2f}, {hi:.2f}]")
asked = d[d.judge.notna()]
if len(asked):
    t = pd.crosstab(asked.judge != asked.form, asked.cons != asked.e)
    print("H2 table (rows: agents disagree; cols: humans disagree)\n", t)
    if t.shape == (2, 2): print("   Fisher p = %.4f" % fisher_exact(t.values)[1])
com = d[d.status == "committed"]
print(f"H3 off      : decided 1.000 errors {(d.form != d.cons).sum()}")
print(f"H3 escalate : decided {len(com)/len(d):.3f} errors {(com.form != com.cons).sum()} uncertain {(d.status=='uncertain').sum()}")
unc = d[d.status == "uncertain"]
if len(unc):
    w = (unc.form != unc.cons).sum(); r = (unc.form == unc.cons).sum()
    print(f"   uncertain answers where the form agent was wrong {w} / right {r} (sign test p = {binomtest(w, w + r).pvalue:.3f})")
print(f"H4 lenient errors of the form agent: {sum(f not in {c, e} for f, c, e in zip(d.form, d.cons, d.e))}")
