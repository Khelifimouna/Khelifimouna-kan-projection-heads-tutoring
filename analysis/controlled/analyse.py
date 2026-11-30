import sys
import numpy as np, pandas as pd
from scipy.stats import ttest_rel, wilcoxon

df = pd.read_csv(sys.argv[1])
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
pd.set_option("display.float_format", "{:.4f}".format)
T = ["sts12", "sts13", "sts14", "sts15", "sts16", "sickr"]
runs = df[df.seed >= 0]

print("Nb lignes:", len(df), "| runs:", len(runs))
print(runs.groupby(["regime", "encoder", "d", "head"]).size().unstack().fillna(0).astype(int).to_string())

# ---- 1. Comparaisons appariées + Holm
rows = []
for (reg, enc, d), sub in runs.groupby(["regime", "encoder", "d"]):
    for A, B in [("KAN-B", "Linear"), ("KAN-RBF", "Linear"), ("KAN-B", "MLP"), ("KAN-RBF", "MLP"),
                 ("MLP", "Linear"), ("KAN-Fourier", "Linear"), ("LinKAN", "LinMLP")]:
        a = sub[sub["head"] == A].sort_values("seed"); b = sub[sub["head"] == B].sort_values("seed")
        if len(a) != len(b) or len(a) < 2: continue
        for met in ["stsb_test_S", "transfer_S"] + [f"{k}_S" for k in T]:
            diff = a[met].values - b[met].values
            p = ttest_rel(a[met].values, b[met].values)[1]
            rows.append(dict(regime=reg, encoder=enc, d=d, A=A, B=B, metric=met,
                             diff=diff.mean(), sd=diff.std(ddof=1), wins=int((diff > 0).sum()), n=len(diff), p=p))
C = pd.DataFrame(rows)

def holm(p):
    p = np.asarray(p); m = len(p); order = np.argsort(p); adj = np.empty(m)
    run = 0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i]); adj[i] = min(1, run)
    return adj

# Famille principale : KAN-B/KAN-RBF vs Linear & MLP, sur stsb et transfer
fam = C[C.A.isin(["KAN-B", "KAN-RBF"]) & C.B.isin(["Linear", "MLP"]) & C.metric.isin(["stsb_test_S", "transfer_S"])].copy()
fam["p_holm"] = holm(fam.p.values)
print("\n==== Famille principale (", len(fam), "tests) : KAN-B/RBF vs Linear/MLP, Holm ====")
for (A, B, met), g in fam.groupby(["A", "B", "metric"]):
    print(f"{A:8s} vs {B:6s} {met:12s} | cfg positives {int((g['diff']>0).sum())}/{len(g)} "
          f"| sig brut {int(((g.p<0.05)&(g['diff']>0)).sum())}+/{int(((g.p<0.05)&(g['diff']<0)).sum())}- "
          f"| sig Holm {int(((g.p_holm<0.05)&(g['diff']>0)).sum())}+/{int(((g.p_holm<0.05)&(g['diff']<0)).sum())}- "
          f"| diff moyen {g['diff'].mean():+.4f} | victoires seeds {g.wins.sum()}/{g.n.sum()}")

# Test agrégé : signe sur toutes les paires (config x seed)
print("\n==== Agrégé sur toutes configs×seeds (Wilcoxon) ====")
for A, B in [("KAN-B", "Linear"), ("KAN-RBF", "Linear"), ("KAN-B", "MLP"), ("KAN-RBF", "MLP"), ("MLP", "Linear")]:
    for met in ["stsb_test_S", "transfer_S"]:
        diffs = []
        for (reg, enc, d), sub in runs.groupby(["regime", "encoder", "d"]):
            a = sub[sub["head"] == A].sort_values("seed")[met].values
            b = sub[sub["head"] == B].sort_values("seed")[met].values
            if len(a) == len(b) and len(a) > 1: diffs += list(a - b)
        diffs = np.array(diffs)
        print(f"{A:8s} vs {B:6s} {met:12s} n={len(diffs)} moy={diffs.mean():+.4f} "
              f"méd={np.median(diffs):+.4f} gagne={int((diffs>0).sum())}/{len(diffs)} p={wilcoxon(diffs).pvalue:.2e}")

# ---- 2. Par jeu de transfert : KAN-B vs Linear (moyenne des écarts par régime)
print("\n==== Écart KAN-B − Linear par jeu de données (moyenne sur seeds) ====")
sub = C[(C.A == "KAN-B") & (C.B == "Linear") & C.metric.str.endswith("_S")]
print(sub.pivot_table(index=["regime", "encoder", "d"], columns="metric", values="diff").to_string())
print("\n==== Écart KAN-RBF − Linear par jeu de données ====")
sub = C[(C.A == "KAN-RBF") & (C.B == "Linear") & C.metric.str.endswith("_S")]
print(sub.pivot_table(index=["regime", "encoder", "d"], columns="metric", values="diff").to_string())

# ---- 3. R3 détaillé
r3 = df[df.regime == "R3-e2e"]
print("\n==== R3 : moyennes par tête et dimension ====")
print(r3.groupby(["head", "d"])[["stsb_test_S", "transfer_S"] + [f"{k}_S" for k in T]].mean().to_string())
print("\n==== R3 : écarts-types ====")
print(r3.groupby(["head", "d"])[["stsb_test_S", "transfer_S"]].std().to_string())

# R3 : KAN-64 vs FT-cos-384 apparié
def r3cmp(A, dA, B, dB):
    a = r3[(r3["head"] == A) & (r3.d == dA)].sort_values("seed"); b = r3[(r3["head"] == B) & (r3.d == dB)].sort_values("seed")
    for met in ["stsb_test_S", "transfer_S"] + [f"{k}_S" for k in T]:
        diff = a[met].values - b[met].values
        print(f"  {A}[{dA}] - {B}[{dB}] {met:12s} {diff.mean():+.4f}  p={ttest_rel(a[met].values, b[met].values)[1]:.4f}  wins={int((diff>0).sum())}/5")
print("\n==== R3 comparaisons clés ====")
for A in ["KAN-B", "KAN-RBF", "MLP"]:
    r3cmp(A, 64, "FT-cos", 384); r3cmp(A, 64, "Matryoshka", 64)

# ---- 4. Linéarité
print("\n==== Linéarité KAN-B (moyenne et min/max sur seeds) ====")
lin = df[df["head"] == "KAN-B"].dropna(subset=["lin_median_R2"])
print(lin.groupby(["regime", "encoder", "d"])[["lin_median_R2", "lin_weighted_R2", "lin_frac_R2>0.95"]].agg(["mean", "min", "max"]).to_string())
xs = np.linspace(-3, 2.999, 241); silu = xs / (1 + np.exp(-xs))
b = np.polyfit(xs, silu, 1); res = silu - np.polyval(b, xs)
print("R2 linéaire de SiLU seule sur [-3,3]:", 1 - (res**2).sum() / ((silu - silu.mean())**2).sum())

# ---- 5. Epochs (convergence / early stopping)
print("\n==== Epochs moyens ====")
print(runs.groupby(["regime", "head"])["epochs"].mean().unstack().to_string())
C.to_csv(sys.argv[2], index=False)
