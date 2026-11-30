# =====================================================================================
#  MGS-12 — Validation de l'agent de sens sur des jugements humains publics de traductions
#  Données : WMT Direct Assessment (jugements humains de traductions vers l'anglais, par rapport à une référence)
#            dataset Hugging Face "RicardoRei/wmt-da-human-evaluation"
#  Compare, pour chaque paire de langues X->en (corrélation de Kendall et Spearman avec le score humain) :
#     chrF (surface) | cosinus MiniLM | cosinus MPNet-base (5x plus grand)
#     | MiniLM + tête Linear | MiniLM + tête KAN-nb (= agent de sens déployé) | MiniLM + ensemble de 5 têtes KAN-nb
#  Les têtes sont entraînées sur STS-B exactement comme dans l'article (d=128, 5 seeds) : aucune donnée WMT n'est vue.
#  Kaggle : GPU T4, Internet On, aucune donnée à ajouter.
#  Lancer via : Save Version > Save & Run All (Commit)          Durée : ~30 - 60 min
# =====================================================================================
import os, sys, subprocess
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "sentence-transformers", "datasets", "sacrebleu"], check=True)
import math, time, random, copy
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from scipy.stats import spearmanr, kendalltau
from sacrebleu.metrics import CHRF

OUT = "/kaggle/working"; DEV = "cuda" if torch.cuda.is_available() else "cpu"; t0 = time.time()
def log(m): print(f"[{(time.time()-t0)/60:6.1f} min] {m}", flush=True)
log(f"device = {DEV}")

# ---------------- données WMT DA (vers l'anglais) ----------------
W = load_dataset("RicardoRei/wmt-da-human-evaluation", split="train").to_pandas()
log(f"WMT DA chargé : {len(W)} lignes, colonnes = {list(W.columns)}")
W = W[W["lp"].str.endswith("-en")].dropna(subset=["mt", "ref", "score"])
W = W[(W.mt.str.len() > 0) & (W.ref.str.len() > 0)]
W = W.groupby("lp", group_keys=False).apply(lambda g: g.sample(min(len(g), 3000), random_state=0))
W = W[W.groupby("lp")["lp"].transform("size") >= 500].reset_index(drop=True)
LPS = sorted(W.lp.unique())
log(f"{len(W)} segments retenus, {len(LPS)} paires de langues : {LPS}")

# ---------------- STS-B pour entraîner les têtes (comme dans l'article) ----------------
def col(d, c): return list(d[c])
stsb = {sp: load_dataset("sentence-transformers/stsb", split=sp) for sp in ["train", "validation"]}
TR1, TR2, TRY = col(stsb["train"], "sentence1"), col(stsb["train"], "sentence2"), np.array(col(stsb["train"], "score"), np.float32)
DV1, DV2, DVY = col(stsb["validation"], "sentence1"), col(stsb["validation"], "sentence2"), np.array(col(stsb["validation"], "score"), np.float32)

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
    def __init__(self, i, o, G=3, k=3):
        super().__init__(); self.k = k; self.register_buffer("grid", make_grid(i, G, k))
        self.spline_weight = nn.Parameter(torch.randn(o, i, G + k) / math.sqrt(i))
    def forward(self, x):
        return F.linear(bspline(x, self.grid, self.k).reshape(x.size(0), -1), self.spline_weight.reshape(self.spline_weight.size(0), -1))
def cosent(c, y, lam=20.0):
    s = c * lam; diff = s[None, :] - s[:, None]; mask = (y[:, None] > y[None, :]).float(); diff = diff - (1 - mask) * 1e12
    return torch.logsumexp(torch.cat([torch.zeros(1, device=c.device), diff.flatten()]), 0)
def cosb(h, a, b, bs=8192):
    out = []
    with torch.no_grad():
        for i in range(0, len(a), bs): out.append(F.cosine_similarity(h(a[i:i+bs]), h(b[i:i+bs])).cpu().numpy())
    return np.concatenate(out)
def train(name, X, d, seed):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    h = (KANNoBase(X["tr1"].shape[1], d) if name == "KAN-nb" else nn.Linear(X["tr1"].shape[1], d)).to(DEV)
    opt = torch.optim.AdamW(h.parameters(), lr=1e-3, weight_decay=1e-2)
    Y = torch.tensor(TRY, device=DEV); n = len(Y); best, bst, bad = -1, None, 0
    for ep in range(200):
        h.train(); perm = torch.randperm(n, device=DEV)
        for j in range(0, n, 128):
            idx = perm[j:j+128]; loss = cosent(F.cosine_similarity(h(X["tr1"][idx]), h(X["tr2"][idx])), Y[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        h.eval(); s = spearmanr(cosb(h, X["dv1"], X["dv2"]), DVY)[0]
        if s > best + 1e-5: best, bst, bad = s, copy.deepcopy(h.state_dict()), 0
        else:
            bad += 1
            if bad >= 20: break
    h.load_state_dict(bst); h.eval(); return h

def unit_cos(a, b): return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-8)
SCORES = {}

# chrF (métrique de surface, phrase par phrase)
chrf = CHRF()
SCORES["chrF (surface)"] = np.array([chrf.sentence_score(m, [r]).score for m, r in zip(W.mt, W.ref)])
log("chrF calculé")

# MPNet-base : cosinus seul (encodeur 5x plus grand)
mp = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device=DEV)
SCORES["MPNet-base cosine"] = unit_cos(mp.encode(list(W.mt), batch_size=256, convert_to_numpy=True),
                                       mp.encode(list(W.ref), batch_size=256, convert_to_numpy=True))
del mp; torch.cuda.empty_cache(); log("MPNet calculé")

# MiniLM : cosinus, tête Linear, tête KAN-nb (agent de sens), ensemble
mi = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=DEV)
enc = lambda L: mi.encode(L, batch_size=256, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
raw = {"tr1": enc(TR1), "tr2": enc(TR2), "dv1": enc(DV1), "dv2": enc(DV2), "mt": enc(list(W.mt)), "ref": enc(list(W.ref))}
del mi; torch.cuda.empty_cache()
SCORES["MiniLM cosine"] = unit_cos(raw["mt"], raw["ref"])
tr = np.concatenate([raw["tr1"], raw["tr2"]]); mu, sd = tr.mean(0), tr.std(0) + 1e-6
X = {k: torch.tensor((v - mu) / sd, device=DEV) for k, v in raw.items()}
for name in ["Linear", "KAN-nb"]:
    preds = []
    for seed in range(5):
        h = train(name, X, 128, seed); c = cosb(h, X["mt"], X["ref"]); preds.append(c)
        SCORES[f"MiniLM + {name} (seed {seed})"] = c; del h; torch.cuda.empty_cache()
    SCORES[f"MiniLM + {name} (ensemble x5)"] = np.mean(preds, 0)
    log(f"têtes {name} entraînées et évaluées")

# ---------------- corrélations par paire de langues ----------------
rows = []
for name, s in SCORES.items():
    for lp in LPS:
        m = (W.lp == lp).values
        rows.append({"method": name, "lp": lp, "n": int(m.sum()),
                     "kendall": kendalltau(s[m], W.score.values[m])[0], "spearman": spearmanr(s[m], W.score.values[m])[0]})
C = pd.DataFrame(rows); C.to_csv(f"{OUT}/wmt_correlations.csv", index=False)
def agg(prefix):    # moyenne des 5 seeds pour les têtes seules
    sub = C[C.method.str.startswith(prefix + " (seed")]
    return sub.groupby("lp")[["kendall", "spearman"]].mean()
TAB = {k: C[C.method == k].set_index("lp")[["kendall", "spearman"]] for k in
       ["chrF (surface)", "MPNet-base cosine", "MiniLM cosine", "MiniLM + Linear (ensemble x5)", "MiniLM + KAN-nb (ensemble x5)"]}
TAB["MiniLM + Linear (single head, mean of 5)"] = agg("MiniLM + Linear")
TAB["MiniLM + KAN-nb (single head = meaning agent)"] = agg("MiniLM + KAN-nb")
S = pd.DataFrame({k: v.mean() for k, v in TAB.items()}).T.sort_values("kendall", ascending=False)

rng = np.random.default_rng(0)
def comp(a, b, met="kendall"):
    d = (TAB[a][met] - TAB[b][met]).values
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)]
    return d.mean(), int((d > 0).sum()), len(d), *np.percentile(bs, [2.5, 97.5])
pd.set_option("display.width", 250); pd.set_option("display.float_format", "{:.4f}".format)
print("\n=========== Corrélation moyenne avec le jugement humain (moyenne sur les paires de langues) ===========")
print(S.to_string())
print("\n=========== Comparaisons appariées (unité = paire de langues, IC 95 % bootstrap) ===========")
K = "MiniLM + KAN-nb (single head = meaning agent)"
for b in ["MiniLM + Linear (single head, mean of 5)", "MiniLM cosine", "MPNet-base cosine", "chrF (surface)"]:
    for met in ["kendall", "spearman"]:
        m_, pos, n_, lo, hi = comp(K, b, met)
        print(f"agent de sens − {b:42s} [{met:8s}] : {m_:+.4f}  ({pos}/{n_} paires positives)  IC [{lo:+.4f}, {hi:+.4f}]")
m_, pos, n_, lo, hi = comp("MiniLM + KAN-nb (ensemble x5)", "MiniLM + Linear (ensemble x5)")
print(f"ensemble KAN − ensemble Linear [kendall] : {m_:+.4f}  ({pos}/{n_})  IC [{lo:+.4f}, {hi:+.4f}]")
S.to_csv(f"{OUT}/wmt_summary.csv")
log("TERMINÉ — fichiers : wmt_correlations.csv, wmt_summary.csv")
