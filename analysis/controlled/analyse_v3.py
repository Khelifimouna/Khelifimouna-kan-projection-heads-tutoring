import sys
import numpy as np, pandas as pd
from scipy.stats import ttest_rel, wilcoxon

v1 = pd.read_csv(sys.argv[1]); fz = pd.read_csv(sys.argv[2]); e2e = pd.read_csv(sys.argv[3])
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
pd.set_option("display.float_format", "{:.4f}".format)
T = ["sts12", "sts13", "sts14", "sts15", "sts16", "sickr"]
key = ["regime", "encoder", "d", "seed"]

# --- 1. Reproductibilité KAN-B V1 vs V3 (même code, mêmes seeds)
a = v1[v1["head"] == "KAN-B"].set_index(key).sort_index()
b = fz[fz["head"] == "KAN-B"].set_index(key).sort_index()
j = a[["stsb_test_S", "transfer_S"]].join(b[["stsb_test_S", "transfer_S"]], rsuffix="_v3", how="inner")
print("Reproductibilité KAN-B V1 vs V3 (n=%d)" % len(j))
for m in ["stsb_test_S", "transfer_S"]:
    d = (j[m] - j[m + "_v3"]).abs()
    print(f"  {m}: écart absolu moyen {d.mean():.5f}, max {d.max():.5f}, corr {np.corrcoef(j[m], j[m+'_v3'])[0,1]:.3f}")

# --- 2. Fusion frozen : V1 (Linear, MLP, KAN-RBF, KAN-Fourier, LinMLP, LinKAN, Cos, PCA) + V3 (SiLU-Lin, KAN-noBase, KAN-B)
allf = pd.concat([v1[v1["head"] != "KAN-B"], fz], ignore_index=True)
runs = allf[(allf.seed >= 0) & (allf.regime != "R3-e2e")]
heads = ["Linear", "MLP", "SiLU-Lin", "KAN-B", "KAN-noBase", "KAN-RBF", "KAN-Fourier"]
print("\n==== FIGÉ : Spearman STSb test (moyenne 5 seeds) ====")
p = allf.pivot_table(index=["regime", "encoder", "d"], columns="head", values="stsb_test_S", aggfunc="mean")
print(p[["Cos-384", "PCA"] + heads].to_string())
print("\n==== FIGÉ : Spearman transfert moyen ====")
p = allf.pivot_table(index=["regime", "encoder", "d"], columns="head", values="transfer_S", aggfunc="mean")
print(p[["Cos-384", "PCA"] + heads].to_string())

def paired(df, A, B, met, by):
    diffs = []
    for _, sub in df.groupby(by):
        x = sub[sub["head"] == A].sort_values("seed")[met].values
        y = sub[sub["head"] == B].sort_values("seed")[met].values
        if len(x) == len(y) and len(x) > 1: diffs += list(x - y)
    return np.array(diffs)

def holm(p):
    p = np.asarray(p); m = len(p); o = np.argsort(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1, run)
    return adj

pairs = [("KAN-noBase", "Linear"), ("KAN-B", "Linear"), ("KAN-RBF", "Linear"), ("SiLU-Lin", "Linear"),
         ("MLP", "Linear"), ("KAN-Fourier", "Linear"), ("KAN-noBase", "MLP"), ("KAN-B", "MLP"),
         ("KAN-B", "SiLU-Lin"), ("KAN-noBase", "SiLU-Lin"), ("KAN-noBase", "KAN-B")]
rows = []
for A, B in pairs:
    for met in ["stsb_test_S", "transfer_S"]:
        d = paired(runs, A, B, met, ["regime", "encoder", "d"])
        rows.append(dict(A=A, B=B, metric=met, n=len(d), diff=d.mean(), median=np.median(d),
                         wins=int((d > 0).sum()), p=wilcoxon(d).pvalue))
R = pd.DataFrame(rows); R["p_holm"] = holm(R.p.values)
print("\n==== FIGÉ : test agrégé (10 configs × 5 seeds = 50 paires), Wilcoxon + Holm ====")
print(R.to_string(index=False))
R.to_csv(sys.argv[4] + "/frozen_aggregate_tests.csv", index=False)

# par régime
print("\n==== FIGÉ : KAN-noBase − Linear par régime/encodeur/d (transfert ; STSb) ====")
out = []
for (reg, enc, d), sub in runs.groupby(["regime", "encoder", "d"]):
    line = {"regime": reg, "encoder": enc, "d": d}
    for A in ["KAN-noBase", "KAN-B", "SiLU-Lin"]:
        for met in ["transfer_S", "stsb_test_S"]:
            x = sub[sub["head"] == A].sort_values("seed")[met].values
            y = sub[sub["head"] == "Linear"].sort_values("seed")[met].values
            if len(x) != len(y) or len(x) == 0: continue
            line[f"{A}|{met[:5]}"] = f"{(x-y).mean():+.4f} ({int(((x-y)>0).sum())}/5)"
    out.append(line)
print(pd.DataFrame(out).to_string(index=False))

# par jeu de transfert (agrégé)
print("\n==== FIGÉ : écart moyen vs Linear par jeu de transfert (agrégé) ====")
lines = {}
for A in ["KAN-noBase", "KAN-B", "KAN-RBF", "SiLU-Lin", "MLP"]:
    lines[A] = {k: paired(runs, A, "Linear", f"{k}_S", ["regime", "encoder", "d"]).mean() for k in T + ["stsb_test"]}
print(pd.DataFrame(lines).T.to_string())

# --- 3. Bout en bout
print("\n==== E2E : moyennes ====")
for met in ["stsb_test_S", "transfer_S"]:
    print(met); print(e2e.pivot_table(index=["encoder", "d"], columns="head", values=met, aggfunc="mean").to_string())
print("\n==== E2E : écarts-types transfer ====")
print(e2e.pivot_table(index=["encoder", "d"], columns="head", values="transfer_S", aggfunc="std").to_string())
e2e.groupby(["encoder", "d", "head"])[["stsb_test_S", "transfer_S"] + [f"{k}_S" for k in T]].agg(["mean", "std"]).to_csv(
    sys.argv[4] + "/e2e_summary.csv")
allf.groupby(["regime", "encoder", "d", "head"])[["stsb_test_S", "transfer_S"] + [f"{k}_S" for k in T]].agg(["mean", "std"]).to_csv(
    sys.argv[4] + "/frozen_summary.csv")
