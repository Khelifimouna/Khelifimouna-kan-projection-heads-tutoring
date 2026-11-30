# =====================================================================================
#  MGS-11 — Trois autres pistes pour augmenter le gain de la tête KAN
#   (A) Ensemble : moyenne des similarités des 5 têtes (5 seeds)        [deep ensembles]
#   (B) Tête résiduelle Linear + KAN (partie KAN initialisée à zéro)   [Matryoshka-Adaptor, résiduel]
#   (C) Grille plus fine : G = 5 au lieu de 3                          [grid extension, KAN ICLR 2025]
#  Protocole identique à l'article : 5 encodeurs figés x d in {64,128} x 5 seeds, CoSENT, arrêt sur STS-B dev.
#  Kaggle : GPU T4, Internet On, aucune donnée à ajouter.
#  Lancer via : Save Version > Save & Run All (Commit)          Durée : ~30 - 45 min
# =====================================================================================
import os, sys, subprocess
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "sentence-transformers", "datasets"], check=True)
import math, time, random, copy
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from scipy.stats import spearmanr

OUT = "/kaggle/working"; DEV = "cuda" if torch.cuda.is_available() else "cpu"; t0 = time.time()
def log(m): print(f"[{(time.time()-t0)/60:6.1f} min] {m}", flush=True)
log(f"device = {DEV}")

def col(d, c): return list(d[c])
stsb = {sp: load_dataset("sentence-transformers/stsb", split=sp) for sp in ["train", "validation", "test"]}
TR1, TR2, TRY = col(stsb["train"], "sentence1"), col(stsb["train"], "sentence2"), np.array(col(stsb["train"], "score"), np.float32)
DV1, DV2, DVY = col(stsb["validation"], "sentence1"), col(stsb["validation"], "sentence2"), np.array(col(stsb["validation"], "score"), np.float32)
EVAL = {"stsb_test": (col(stsb["test"], "sentence1"), col(stsb["test"], "sentence2"), np.array(col(stsb["test"], "score"), np.float32))}
for k in ["sts12", "sts13", "sts14", "sts15", "sts16", "sickr"]:
    d = load_dataset(f"mteb/{k}-sts", split="test")
    EVAL[k] = (col(d, "sentence1"), col(d, "sentence2"), np.array(col(d, "score"), np.float32))
TRANSFER = ["sts12", "sts13", "sts14", "sts15", "sts16", "sickr"]
log("données chargées")

ENCODERS = {"minilm": ("sentence-transformers/all-MiniLM-L6-v2", ""), "bge": ("BAAI/bge-small-en-v1.5", ""),
            "e5-small": ("intfloat/e5-small-v2", "query: "), "gte-small": ("thenlper/gte-small", ""),
            "mpnet-base": ("sentence-transformers/all-mpnet-base-v2", "")}
DIMS, SEEDS = [64, 128], [0, 1, 2, 3, 4]
HEADS = ["Linear", "KAN-nb", "KAN-nb-G5", "Res-Lin+KAN"]

def make_grid(n, G, k, lo=-3.0, hi=3.0):
    h = (hi - lo) / G
    return (torch.arange(-k, G + k + 1, dtype=torch.float32) * h + lo).expand(n, -1).contiguous()
def bspline(x, g, k):
    x = x.unsqueeze(-1); b = ((x >= g[:, :-1]) & (x < g[:, 1:])).to(x.dtype)
    for j in range(1, k + 1):
        b = ((x - g[:, :-(j + 1)]) / (g[:, j:-1] - g[:, :-(j + 1)]) * b[:, :, :-1]) + \
            ((g[:, j + 1:] - x) / (g[:, j + 1:] - g[:, 1:(-j)]) * b[:, :, 1:])
    return b
class KANNoBase(nn.Module):
    def __init__(self, i, o, G=3, k=3, zero=False):
        super().__init__(); self.k = k; self.register_buffer("grid", make_grid(i, G, k))
        w = torch.zeros(o, i, G + k) if zero else torch.randn(o, i, G + k) / math.sqrt(i)
        self.spline_weight = nn.Parameter(w)
    def forward(self, x):
        return F.linear(bspline(x, self.grid, self.k).reshape(x.size(0), -1), self.spline_weight.reshape(self.spline_weight.size(0), -1))
class ResLinKAN(nn.Module):
    def __init__(self, i, o):
        super().__init__(); self.lin = nn.Linear(i, o); self.kan = KANNoBase(i, o, zero=True)
    def forward(self, x): return self.lin(x) + self.kan(x)
def build(name, i, d):
    return {"Linear": lambda: nn.Linear(i, d), "KAN-nb": lambda: KANNoBase(i, d),
            "KAN-nb-G5": lambda: KANNoBase(i, d, G=5), "Res-Lin+KAN": lambda: ResLinKAN(i, d)}[name]()

def cosent(c, y, lam=20.0):
    s = c * lam; diff = s[None, :] - s[:, None]; mask = (y[:, None] > y[None, :]).float(); diff = diff - (1 - mask) * 1e12
    return torch.logsumexp(torch.cat([torch.zeros(1, device=c.device), diff.flatten()]), 0)
def cos(h, a, b):
    with torch.no_grad(): return F.cosine_similarity(h(a), h(b)).cpu().numpy()
def train(name, X, d, seed):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    h = build(name, X["tr1"].shape[1], d).to(DEV)
    opt = torch.optim.AdamW(h.parameters(), lr=1e-3, weight_decay=1e-2)
    Y = torch.tensor(TRY, device=DEV); n = len(Y); best, bst, bad = -1, None, 0
    for ep in range(200):
        h.train(); perm = torch.randperm(n, device=DEV)
        for j in range(0, n, 128):
            idx = perm[j:j+128]; loss = cosent(F.cosine_similarity(h(X["tr1"][idx]), h(X["tr2"][idx])), Y[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        h.eval(); s = spearmanr(cos(h, X["dv1"], X["dv2"]), DVY)[0]
        if s > best + 1e-5: best, bst, bad = s, copy.deepcopy(h.state_dict()), 0
        else:
            bad += 1
            if bad >= 20: break
    h.load_state_dict(bst); h.eval(); return h

rows, ens_rows = [], []; n_total = len(ENCODERS) * len(DIMS) * len(SEEDS) * len(HEADS); n_done, t_tr = 0, 0.0
for enc, (path, prefix) in ENCODERS.items():
    m = SentenceTransformer(path, device=DEV)
    sents = sorted(set(TR1 + TR2 + DV1 + DV2 + [s for v in EVAL.values() for s in v[0] + v[1]]))
    emb = m.encode([prefix + s for s in sents], batch_size=256, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    idx = {s: i for i, s in enumerate(sents)}; del m; torch.cuda.empty_cache()
    E = lambda L: emb[[idx[s] for s in L]]
    raw = {"tr1": E(TR1), "tr2": E(TR2), "dv1": E(DV1), "dv2": E(DV2)}
    for k, (a, b, _) in EVAL.items(): raw[k + "_1"], raw[k + "_2"] = E(a), E(b)
    tr = np.concatenate([raw["tr1"], raw["tr2"]]); mu, sd = tr.mean(0), tr.std(0) + 1e-6
    X = {k: torch.tensor((v - mu) / sd, device=DEV) for k, v in raw.items()}
    log(f"{enc} encodé")
    for d in DIMS:
        preds = {h: {k: [] for k in EVAL} for h in HEADS}
        for seed in SEEDS:
            for name in HEADS:
                t1 = time.time(); h = train(name, X, d, seed)
                r = {"encoder": enc, "d": d, "head": name, "seed": seed}
                for k, (_, _, y) in EVAL.items():
                    c = cos(h, X[k + "_1"], X[k + "_2"]); preds[name][k].append(c); r[k + "_S"] = spearmanr(c, y)[0]
                r["transfer_S"] = np.mean([r[k + "_S"] for k in TRANSFER]); rows.append(r)
                n_done += 1; t_tr += time.time() - t1; del h; torch.cuda.empty_cache()
        for name in HEADS:                       # (A) ensemble : moyenne des similarités des 5 seeds
            r = {"encoder": enc, "d": d, "head": name + " (ensemble x5)", "seed": -1}
            for k, (_, _, y) in EVAL.items(): r[k + "_S"] = spearmanr(np.mean(preds[name][k], 0), y)[0]
            r["transfer_S"] = np.mean([r[k + "_S"] for k in TRANSFER]); ens_rows.append(r)
        log(f"{enc} d={d} fait ({n_done}/{n_total}, reste ~{t_tr/n_done*(n_total-n_done)/60:.0f} min)")
    pd.DataFrame(rows + ens_rows).to_csv(f"{OUT}/runs_ensemble.csv", index=False)

R = pd.DataFrame(rows); EN = pd.DataFrame(ens_rows); pd.concat([R, EN]).to_csv(f"{OUT}/runs_ensemble.csv", index=False)
rng = np.random.default_rng(0)
def hier(P, B=5000):
    encs = P.enc.unique(); bs = []
    for _ in range(B):
        v = [P[P.enc == e]["diff"].values for e in rng.choice(encs, len(encs))]
        bs.append(np.mean([x[rng.integers(0, len(x), len(x))].mean() for x in v]))
    return np.percentile(bs, [2.5, 97.5])
out = []
for met in ["transfer_S", "stsb_test_S"]:
    ref = R[R["head"] == "KAN-nb"].groupby(["encoder", "d"])[met].mean()          # tête KAN-nb seule (moyenne des seeds)
    for name in HEADS:                                                            # têtes seules, appariées par seed
        P = []
        for (e, d), s in R.groupby(["encoder", "d"]):
            a = s[s["head"] == name].set_index("seed")[met]; b = s[s["head"] == "KAN-nb"].set_index("seed")[met]
            for sd_ in a.index: P.append((e, a[sd_] - b[sd_]))
        P = pd.DataFrame(P, columns=["enc", "diff"]); Em = P.groupby("enc")["diff"].mean()
        lo, hi = hier(P) if name != "KAN-nb" else (0.0, 0.0)
        out.append({"config": name, "metric": met, "mean": R[R["head"] == name][met].mean(), "diff_vs_KAN-nb": P["diff"].mean(),
                    "enc_positive": f"{int((Em > 0).sum())}/{len(Em)}", "CI95_low": lo, "CI95_high": hi})
    for name in HEADS:                                                            # ensembles vs tête KAN-nb seule
        e = EN[EN["head"] == name + " (ensemble x5)"].set_index(["encoder", "d"])[met]
        P = pd.DataFrame([(k[0], e[k] - ref[k]) for k in e.index], columns=["enc", "diff"]); Em = P.groupby("enc")["diff"].mean()
        lo, hi = hier(P)
        out.append({"config": name + " (ensemble x5)", "metric": met, "mean": e.mean(), "diff_vs_KAN-nb": P["diff"].mean(),
                    "enc_positive": f"{int((Em > 0).sum())}/{len(Em)}", "CI95_low": lo, "CI95_high": hi})
S = pd.DataFrame(out); S.to_csv(f"{OUT}/summary_ensemble.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.float_format", "{:+.4f}".format)
print("\n=========== Écart avec une tête KAN-nb seule (unité = encodeur, IC 95 % bootstrap hiérarchique) ===========")
for met in ["transfer_S", "stsb_test_S"]:
    print(f"\n--- {met} ---"); print(S[S.metric == met].sort_values("mean", ascending=False).drop(columns="metric").to_string(index=False))
log("TERMINÉ — fichiers : runs_ensemble.csv, summary_ensemble.csv")
