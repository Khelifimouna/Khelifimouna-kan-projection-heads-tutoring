# =====================================================================================
#  MGS-08 — Test 1 : pourquoi la tête KAN marche-t-elle ?
#  Compare, sur 5 encodeurs figés x d in {64,128} x 5 seeds (même protocole que l'article) :
#    Linear | KAN-nb (référence) | SepSpline-Lin (remodelage par dimension, sans mélange, puis linéaire)
#    | Whiten-Lin (whitening puis linéaire) | Whiten-cos (whitening seul, sans entraînement)
#  Kaggle : GPU T4, Internet On, aucune donnée à ajouter.
#  Lancer via : Save Version > Save & Run All (Commit)          Durée : ~1 h 30 - 2 h 30
# =====================================================================================
import os, sys, subprocess
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "sentence-transformers", "datasets"], check=True)
import math, time, random, copy
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from scipy.stats import spearmanr

OUT = "/kaggle/working"; DEV = "cuda" if torch.cuda.is_available() else "cpu"
t0 = time.time()
def log(m): print(f"[{(time.time()-t0)/60:6.1f} min] {m}", flush=True)
log(f"device = {DEV}")

# ---------------- données ----------------
def col(d, c): return list(d[c])
stsb = {sp: load_dataset("sentence-transformers/stsb", split=sp) for sp in ["train", "validation", "test"]}
TR1, TR2, TRY = col(stsb["train"], "sentence1"), col(stsb["train"], "sentence2"), np.array(col(stsb["train"], "score"), np.float32)
DV1, DV2, DVY = col(stsb["validation"], "sentence1"), col(stsb["validation"], "sentence2"), np.array(col(stsb["validation"], "score"), np.float32)
EVAL = {"stsb_test": (col(stsb["test"], "sentence1"), col(stsb["test"], "sentence2"), np.array(col(stsb["test"], "score"), np.float32))}
for k, rep in [("sts12", "mteb/sts12-sts"), ("sts13", "mteb/sts13-sts"), ("sts14", "mteb/sts14-sts"),
               ("sts15", "mteb/sts15-sts"), ("sts16", "mteb/sts16-sts"), ("sickr", "mteb/sickr-sts")]:
    d = load_dataset(rep, split="test")
    EVAL[k] = (col(d, "sentence1"), col(d, "sentence2"), np.array(col(d, "score"), np.float32))
TRANSFER = ["sts12", "sts13", "sts14", "sts15", "sts16", "sickr"]
log("données chargées : " + ", ".join(f"{k}={len(v[2])}" for k, v in EVAL.items()))

ENCODERS = {"minilm": ("sentence-transformers/all-MiniLM-L6-v2", ""), "bge": ("BAAI/bge-small-en-v1.5", ""),
            "e5-small": ("intfloat/e5-small-v2", "query: "), "gte-small": ("thenlper/gte-small", ""),
            "mpnet-base": ("sentence-transformers/all-mpnet-base-v2", "")}
DIMS, SEEDS = [64, 128], [0, 1, 2, 3, 4]
HEADS = ["Linear", "KAN-nb", "SepSpline-Lin", "Whiten-Lin"]

# ---------------- têtes ----------------
def make_grid(n, G, k, lo=-3.0, hi=3.0):
    h = (hi - lo) / G
    return (torch.arange(-k, G + k + 1, dtype=torch.float32) * h + lo).expand(n, -1).contiguous()
def bspline(x, g, k):
    x = x.unsqueeze(-1); b = ((x >= g[:, :-1]) & (x < g[:, 1:])).to(x.dtype)
    for j in range(1, k + 1):
        b = ((x - g[:, :-(j + 1)]) / (g[:, j:-1] - g[:, :-(j + 1)]) * b[:, :, :-1]) + \
            ((g[:, j + 1:] - x) / (g[:, j + 1:] - g[:, 1:(-j)]) * b[:, :, 1:])
    return b
class KANNoBase(nn.Module):              # identique à l'article : une fonction spline par connexion (i -> j)
    def __init__(self, i, o, G=3, k=3):
        super().__init__(); self.k = k; self.register_buffer("grid", make_grid(i, G, k))
        self.spline_weight = nn.Parameter(torch.randn(o, i, G + k) / math.sqrt(i))
    def forward(self, x):
        return F.linear(bspline(x, self.grid, self.k).reshape(x.size(0), -1), self.spline_weight.reshape(self.spline_weight.size(0), -1))
class SepSplineLin(nn.Module):           # UNE fonction spline par dimension d'entrée (pas de mélange), puis projection linéaire
    def __init__(self, i, o, G=3, k=3):
        super().__init__(); self.k = k; self.register_buffer("grid", make_grid(i, G, k))
        self.coef = nn.Parameter(torch.zeros(i, G + k)); self.lin = nn.Linear(i, o)
    def forward(self, x):
        return self.lin(x + (bspline(x, self.grid, self.k) * self.coef).sum(-1))
def build(name, i, d):
    if name == "KAN-nb": return KANNoBase(i, d)
    if name == "SepSpline-Lin": return SepSplineLin(i, d)
    return nn.Linear(i, d)                # Linear et Whiten-Lin (Whiten-Lin reçoit des entrées blanchies)

def cosent(c, y, lam=20.0):
    s = c * lam; diff = s[None, :] - s[:, None]; mask = (y[:, None] > y[None, :]).float(); diff = diff - (1 - mask) * 1e12
    return torch.logsumexp(torch.cat([torch.zeros(1, device=c.device), diff.flatten()]), 0)
def sp(a, b, y, h=None):
    with torch.no_grad():
        if h is not None: a, b = h(a), h(b)
        return spearmanr(F.cosine_similarity(a, b).cpu().numpy(), y)[0]
def train(name, X, d, seed):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    h = build(name, X["tr1"].shape[1], d).to(DEV)
    opt = torch.optim.AdamW(h.parameters(), lr=1e-3, weight_decay=1e-2)
    Y = torch.tensor(TRY, device=DEV); n = len(Y); best, bst, bad, ep = -1, None, 0, 0
    for ep in range(200):
        h.train(); perm = torch.randperm(n, device=DEV)
        for i in range(0, n, 128):
            idx = perm[i:i+128]; loss = cosent(F.cosine_similarity(h(X["tr1"][idx]), h(X["tr2"][idx])), Y[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        h.eval(); s = sp(X["dv1"], X["dv2"], DVY, h)
        if s > best + 1e-5: best, bst, bad = s, copy.deepcopy(h.state_dict()), 0
        else:
            bad += 1
            if bad >= 20: break
    h.load_state_dict(bst); h.eval(); return h, ep + 1, sum(p.numel() for p in h.parameters())

# ---------------- boucle principale ----------------
rows, n_total, n_done, t_train = [], len(ENCODERS) * len(DIMS) * len(SEEDS) * len(HEADS), 0, 0.0
for enc, (path, prefix) in ENCODERS.items():
    m = SentenceTransformer(path, device=DEV)
    sents = sorted(set(TR1 + TR2 + DV1 + DV2 + [s for v in EVAL.values() for s in v[0] + v[1]]))
    emb = m.encode([prefix + s for s in sents], batch_size=256, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    idx = {s: i for i, s in enumerate(sents)}; del m; torch.cuda.empty_cache()
    E = lambda L: emb[[idx[s] for s in L]]
    raw = {"tr1": E(TR1), "tr2": E(TR2), "dv1": E(DV1), "dv2": E(DV2)}
    for k, (a, b, _) in EVAL.items(): raw[k + "_1"], raw[k + "_2"] = E(a), E(b)
    tr = np.concatenate([raw["tr1"], raw["tr2"]])
    mu, sd = tr.mean(0), tr.std(0) + 1e-6                                   # standardisation (comme l'article)
    lam, U = np.linalg.eigh(np.cov(tr - mu, rowvar=False)); o = np.argsort(lam)[::-1]
    W = (U[:, o] / np.sqrt(np.maximum(lam[o], 0) + 1e-6)).astype(np.float32)  # whitening (composantes triées)
    XS = {k: torch.tensor((v - mu) / sd, device=DEV) for k, v in raw.items()}
    XW = {k: torch.tensor((v - mu) @ W, device=DEV) for k, v in raw.items()}
    log(f"{enc} : {len(sents)} phrases encodées, D={tr.shape[1]}")
    for d in DIMS:
        # Whiten-cos : sans entraînement, d premières composantes blanchies (identique pour toutes les seeds)
        r = {"encoder": enc, "d": d, "head": "Whiten-cos", "seed": -1, "epochs": 0, "params": 0}
        for k, (_, _, y) in EVAL.items(): r[k + "_S"] = sp(XW[k + "_1"][:, :d], XW[k + "_2"][:, :d], y)
        r["transfer_S"] = np.mean([r[k + "_S"] for k in TRANSFER]); rows.append(r)
        for seed in SEEDS:
            for name in HEADS:
                t1 = time.time(); X = XW if name == "Whiten-Lin" else XS
                h, ep, npar = train(name, X, d, seed)
                r = {"encoder": enc, "d": d, "head": name, "seed": seed, "epochs": ep, "params": npar}
                for k, (_, _, y) in EVAL.items(): r[k + "_S"] = sp(X[k + "_1"], X[k + "_2"], y, h)
                r["transfer_S"] = np.mean([r[k + "_S"] for k in TRANSFER]); rows.append(r)
                n_done += 1; t_train += time.time() - t1
                del h; torch.cuda.empty_cache()
            eta = t_train / n_done * (n_total - n_done) / 60
            log(f"{enc} d={d} seed={seed} fait  ({n_done}/{n_total} entraînements, reste ~{eta:.0f} min)")
        pd.DataFrame(rows).to_csv(f"{OUT}/runs_mechanism.csv", index=False)

R = pd.DataFrame(rows); R.to_csv(f"{OUT}/runs_mechanism.csv", index=False)

# ---------------- analyse (unité = encodeur, bootstrap hiérarchique) ----------------
rng = np.random.default_rng(0)
def pairs(A, B, met):
    P = []
    for (e, d), s in R[R.seed >= 0].groupby(["encoder", "d"]):
        a = s[s["head"] == A].set_index("seed")[met]
        if B == "Whiten-cos":
            b = R[(R.encoder == e) & (R.d == d) & (R["head"] == B)][met].iloc[0]
            for sd_ in a.index: P.append((e, a[sd_] - b))
        else:
            b = s[s["head"] == B].set_index("seed")[met]
            for sd_ in a.index.intersection(b.index): P.append((e, a[sd_] - b[sd_]))
    return pd.DataFrame(P, columns=["enc", "diff"])
def hier(P, B=5000):
    encs = P.enc.unique(); bs = []
    for _ in range(B):
        v = []
        for e in rng.choice(encs, len(encs)):
            x = P[P.enc == e]["diff"].values; v.append(x[rng.integers(0, len(x), len(x))].mean())
        bs.append(np.mean(v))
    return np.percentile(bs, [2.5, 97.5])
out = []
for A, B in [("KAN-nb", "Linear"), ("KAN-nb", "SepSpline-Lin"), ("KAN-nb", "Whiten-Lin"), ("KAN-nb", "Whiten-cos"),
             ("SepSpline-Lin", "Linear"), ("Whiten-Lin", "Linear")]:
    for met in ["transfer_S", "stsb_test_S"]:
        P = pairs(A, B, met); Em = P.groupby("enc")["diff"].mean(); lo, hi = hier(P)
        out.append({"A": A, "B": B, "metric": met, "n_runs": len(P), "mean_diff": P["diff"].mean(),
                    "enc_positive": f"{int((Em > 0).sum())}/{len(Em)}", "CI95_low": lo, "CI95_high": hi,
                    "min_enc": Em.min(), "max_enc": Em.max()})
S = pd.DataFrame(out); S.to_csv(f"{OUT}/summary_mechanism.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.float_format", "{:+.4f}".format)
print("\n=========== Moyennes (Spearman) par tête ===========")
print(R.groupby("head")[["stsb_test_S", "transfer_S"]].mean().to_string())
print("\n=========== Différences appariées (unité = encodeur, IC 95 % bootstrap hiérarchique) ===========")
print(S.to_string(index=False))
for met in ["transfer_S", "stsb_test_S"]:
    g_kan = S[(S.A == "KAN-nb") & (S.B == "Linear") & (S.metric == met)].mean_diff.iloc[0]
    g_sep = S[(S.A == "SepSpline-Lin") & (S.B == "Linear") & (S.metric == met)].mean_diff.iloc[0]
    g_wh = S[(S.A == "Whiten-Lin") & (S.B == "Linear") & (S.metric == met)].mean_diff.iloc[0]
    print(f"\n[{met}] gain du KAN sur Linear = {g_kan:+.4f} | part expliquée par SepSpline-Lin = {100*g_sep/g_kan:.0f} % "
          f"| part expliquée par Whiten-Lin = {100*g_wh/g_kan:.0f} %")
log("TERMINÉ — fichiers : runs_mechanism.csv, summary_mechanism.csv")
