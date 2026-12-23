# Analysis of the second collection (December 2026) as reported in the article,
# following plan_analyse.md (H1-H4, learner-level bootstrap) plus the post-hoc analyses
# listed in plan_analyse_ecarts.md (item 7).
#
# Input: one CSV, not public (available from the corresponding author on reasonable request),
# one row per retained correction answer, with columns
#   id, learner (anonymous code), timestamp, category, level, hint (0/1),
#   source, reference, answer,
#   form        label of the form agent as deployed      (0 uncorrected, 1 partially, 2 fully corrected)
#   judge_post  label of the judge agent (Gemini 3.6 Flash, prompt P1, one answer at a time),
#               applied to all answers after closure
#   status      committed / uncertain (as deployed)
#   sem_score   raw score of the meaning agent
#   A, B        labels of the two author annotators;  E  label of the external annotator
#
# Usage: python collecte_plan_analysis.py collecte_answers.csv
import sys, csv, re, random, collections
import numpy as np
from scipy.stats import fisher_exact

rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8")))
for r in rows:
    for k in ("form", "judge_post", "A", "B", "E"):
        r[k] = int(r[k]) if r[k] not in ("", "None") else None
    r["sem_score"] = float(r["sem_score"])

def kappa(x, y, weights=None, K=3):
    x, y = np.asarray(x), np.asarray(y)
    O = np.zeros((K, K))
    for a, b in zip(x, y): O[a, b] += 1
    O /= len(x); E = np.outer(O.sum(1), O.sum(0))
    W = np.array([[((i - j) ** 2 / (K - 1) ** 2) if weights == "q" else float(i != j)
                   for j in range(K)] for i in range(K)])
    return 1 - (W * O).sum() / (W * E).sum()

def boot(items, fn, R=2000, seed=1):
    """95% interval from bootstrap resamples of learners (a learner gives several answers)."""
    by = collections.defaultdict(list)
    for it in items: by[it["learner"]].append(it)
    L = list(by); rnd = random.Random(seed); out = []
    for _ in range(R):
        s = [it for l in (rnd.choice(L) for _ in L) for it in by[l]]
        try:
            v = fn(s)
            if v == v: out.append(v)
        except ZeroDivisionError:
            pass
    return np.percentile(out, 2.5), np.percentile(out, 97.5)

def K_(S, ref, f): return kappa([i[ref] for i in S], [i[f] for i in S])
def acc(S, ref, f): return np.mean([i[ref] == i[f] for i in S])

print(f"{len(rows)} answers, {len({r['learner'] for r in rows})} learners")
print(f"authors agree on {sum(r['A'] == r['B'] for r in rows)}; kappa A-B {kappa([r['A'] for r in rows], [r['B'] for r in rows]):.3f}")

cons = [r for r in rows if r["A"] == r["B"]]
for r in cons: r["cons"] = r["A"]
print(f"\nConsensus answers: {len(cons)}")

# H1 form agent (and external annotator) against the consensus
for f, name in (("form", "form agent"), ("E", "external annotator"), ("judge_post", "judge alone")):
    lo, hi = boot(cons, lambda S: K_(S, "cons", f))
    print(f"H1 {name:18s} acc {acc(cons,'cons',f):.3f}  kappa {K_(cons,'cons',f):.3f} [{lo:.2f}, {hi:.2f}]"
          f"  quadratic {kappa([i['cons'] for i in cons], [i[f] for i in cons], 'q'):.3f}")

# H2 form agent against the judge alone (paired learner bootstrap)
d = K_(cons, "cons", "form") - K_(cons, "cons", "judge_post")
lo, hi = boot(cons, lambda S: K_(S, "cons", "form") - K_(S, "cons", "judge_post"))
print(f"H2 difference form - judge {d:.3f} [{lo:.3f}, {hi:.3f}]")

# H3 disagreement between agents against human disagreement (all answers)
for r in rows: r["hdis"] = (r["A"] != r["B"]) or (r["E"] != r["A"])
ad = [r for r in rows if r["form"] != r["judge_post"]]; ag = [r for r in rows if r["form"] == r["judge_post"]]
t = [[sum(r["hdis"] for r in ad), len(ad) - sum(r["hdis"] for r in ad)],
     [sum(r["hdis"] for r in ag), len(ag) - sum(r["hdis"] for r in ag)]]
OR, p = fisher_exact(t)
print(f"H3 humans disagree: {t[0][0]}/{len(ad)} when agents disagree, {t[1][0]}/{len(ag)} when they agree;"
      f" Fisher p={p:.2g}, OR={OR:.1f}")

# Coordination: committing only agreed verdicts (consensus answers)
agree = [r for r in cons if r["form"] == r["judge_post"]]
print(f"Agreed verdicts on consensus answers: {len(agree)}/{len(cons)}, errors {sum(r['form'] != r['cons'] for r in agree)}"
      f" ({acc(agree,'cons','form'):.3f}); form alone errors {sum(r['form'] != r['cons'] for r in cons)}")

# H4 Planner replay (same rule as deployed: mean of the last five scores after three answers)
def replay(seq):
    hist, dec = [], []
    for v in seq:
        hist.append(v / 2)
        if len(hist) >= 3:
            m = np.mean(hist[-5:]); dec.append("up" if m >= 0.8 else "down" if m < 0.5 else "stay")
        else:
            dec.append("wait")
    return dec
by = collections.defaultdict(list)
for r in sorted(cons, key=lambda r: r["timestamp"]): by[r["learner"]].append(r)
same = tot = 0
for S in by.values():
    for a, b in zip(replay([r["cons"] for r in S]), replay([r["form"] for r in S])):
        if a != "wait": tot += 1; same += a == b
print(f"H4 Planner: same decision {same}/{tot}")

# Secondary: by category and level
for key in ("category", "level"):
    g = collections.defaultdict(list)
    for r in cons: g[r[key]].append(r)
    print(key, {k: (len(S), round(K_(S, 'cons', 'form'), 2) if len({i['cons'] for i in S}) > 1 else None)
                for k, S in sorted(g.items())})

# ---------------- Post-hoc analyses (not in the plan; see plan_analyse_ecarts.md, item 7) ----------------
print("\nPost-hoc analyses")
# Majority label of the three annotators on all answers
def maj(r):
    c = collections.Counter((r["A"], r["B"], r["E"])).most_common()
    return c[0][0] if c[0][1] >= 2 else sorted((r["A"], r["B"], r["E"]))[1]
for r in rows: r["maj"] = maj(r)
lo, hi = boot(rows, lambda S: K_(S, "maj", "form"))
print(f"form agent vs majority label, all {len(rows)} answers: kappa {K_(rows,'maj','form'):.3f} [{lo:.2f}, {hi:.2f}]")
agree_all = [r for r in rows if r["form"] == r["judge_post"]]
print(f"agreed verdicts vs majority label: {len(agree_all)}/{len(rows)} decided, accuracy {acc(agree_all,'maj','form'):.3f}")

# Token-level edit-distance rule (same rule as analysis/field/simple_rule_baselines.py)
_C = {"don't": "do not", "doesn't": "does not", "didn't": "did not", "isn't": "is not", "aren't": "are not", "dont": "do not"}
def tok(s):
    s = re.sub(r"[^\w\s'_]", " ", str(s).lower().replace("\u2019", "'")); o = []
    for w in s.split(): o += _C.get(w, w).split()
    return o
def lev(a, b):
    p = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        c = [i]
        for j, y in enumerate(b, 1): c.append(min(p[j] + 1, c[j - 1] + 1, p[j - 1] + (x != y)))
        p = c
    return p[-1]
def edit(r):
    a, s, f = tok(r["answer"]), tok(r["source"]), tok(r["reference"])
    da, ds = lev(a, f), lev(s, f)
    return 2 if da == 0 else (0 if da >= ds else 1)
for r in cons: r["edit"] = edit(r)
lo, hi = boot(cons, lambda S: K_(S, "cons", "edit"))
print(f"edit-distance rule: kappa {K_(cons,'cons','edit'):.3f} [{lo:.2f}, {hi:.2f}], same label as form agent {sum(r['edit']==r['form'] for r in cons)}")
d = K_(cons, "cons", "form") - K_(cons, "cons", "edit")
lo, hi = boot(cons, lambda S: K_(S, "cons", "form") - K_(S, "cons", "edit"))
print(f"form - edit rule: {d:.3f} [{lo:.3f}, {hi:.3f}]")

# Meaning agent with the production thresholds (0.15 / 0.75)
for r in cons: r["mean"] = 0 if r["sem_score"] < 0.15 else (2 if r["sem_score"] > 0.75 else 1)
lo, hi = boot(cons, lambda S: K_(S, "cons", "mean"))
print(f"meaning agent: kappa {K_(cons,'cons','mean'):.3f} [{lo:.2f}, {hi:.2f}]")
