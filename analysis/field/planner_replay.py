# Planner replay: how often would the Planner's promote/stay/demote decision differ from the decision
# driven by the human consensus labels, depending on which Evaluator feeds it?
# Same rule as app/profiler.py: decision after >= 3 answers, rolling mean of the last 5 scores,
# promote if >= 0.80, demote if < 0.50. Verdict labels map to scores 0 / 0.5 / 1.
# Input: ext_merged.csv (annotated items, available on request; not public).
import pandas as pd, numpy as np
d = pd.read_csv("ext_merged.csv")
sc = {0: 0.0, 1: 0.5, 2: 1.0}
d["human"] = d.cons.astype(int).map(sc); d["form"] = d.form.map(sc); d["llm"] = d.llm.map(sc)
d["previous"] = d.old_final; d["meaning"] = d["minilm_KAN-noBase_final"]
def decide(s):
    out = []
    for i in range(len(s)):
        if i < 2: out.append(None); continue
        a = np.mean(s[max(0, i - 4):i + 1]); out.append("up" if a >= 0.8 else ("down" if a < 0.5 else "stay"))
    return out
rows = []
for u, g in d.sort_values(["user_id", "session_idx"]).groupby("user_id"):
    D = {k: decide(list(g[k])) for k in ["human", "form", "llm", "previous", "meaning"]}
    for i in range(len(g)):
        if D["human"][i] is not None: rows.append({"user": u, "split": g.split.iloc[i], **{k: D[k][i] for k in D}})
R = pd.DataFrame(rows)
print(len(R), "decisions,", R.user.nunique(), "users")
for sp in [None, "test"]:
    s = R if sp is None else R[R.split == sp]
    print(sp or "all", len(s), {k: f"{(s[k] == s.human).mean():.3f}" for k in ["form", "llm", "previous", "meaning"]})
