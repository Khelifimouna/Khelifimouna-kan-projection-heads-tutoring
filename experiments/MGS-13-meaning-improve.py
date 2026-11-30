# =====================================================================================
#  MGS-13 — Améliorer l'agent de sens sur les jugements de traduction (WMT DA, X -> anglais)
#  Séparation temporelle stricte : entraînement = années <= 2018, réglage = 2019, TEST = 2020 (jamais vu)
#  Pistes comparées (corrélation de Kendall avec le jugement humain, par paire de langues du test) :
#   0. cosinus MiniLM brut ; tête KAN-nb entraînée sur STS-B (agent actuel) ; chrF
#   1. Fusion : alpha * cos brut + (1 - alpha) * cos tête   (alpha réglé sur 2019)
#   2. Tête résiduelle sans compression  x + KAN(x)  (entraînée sur STS-B)
#   3. Têtes entraînées sur jugements de traduction (années <= 2018) : Linear, KAN-nb, résiduelle x+KAN(x)
#   4. Source + référence : encodeur multilingue, cos(traduction, source) combiné à cos(traduction, référence)
#  Kaggle : GPU (T4 ou P100) ou CPU, Internet On.   Save Version > Save & Run All
#  Durée : ~1 h sur GPU, ~3-4 h sur CPU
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
rs = np.random.RandomState(0)

# ---------------- WMT DA : séparation par année ----------------
W = load_dataset("RicardoRei/wmt-da-human-evaluation", split="train").to_pandas()
W = W[W["lp"].str.endswith("-en")].dropna(subset=["src", "mt", "ref", "score", "year"])
W = W[(W.mt.str.len() > 0) & (W.ref.str.len() > 0)]
W["year"] = W["year"].astype(int)
log("années disponibles (X->en) : " + str(W.year.value_counts().sort_index().to_dict()))
TRAIN = W[W.year <= 2018].sample(n=min(60000, (W.year <= 2018).sum()), random_state=0).reset_index(drop=True)
VAL = W[W.year == 2019].sample(n=min(10000, (W.year == 2019).sum()), random_state=0).reset_index(drop=True)
TEST = W[W.year == 2020]
TEST = pd.concat([g.sample(min(len(g), 3000), random_state=0) for _, g in TEST.groupby("lp")])
TEST = TEST[TEST.groupby("lp")["lp"].transform("size") >= 500].reset_index(drop=True)
LPS = sorted(TEST.lp.unique())
log(f"train={len(TRAIN)} (<=2018), val={len(VAL)} (2019), test={len(TEST)} (2020), {len(LPS)} paires : {LPS}")
# normalisation du score humain pour l'entraînement (rang dans [0,1])
for D in (TRAIN, VAL): D["y"] = D.score.rank(pct=True).astype(np.float32)

# ---------------- STS-B (pour les têtes "STS") ----------------
def col(d, c): return list(d[c])
stsb = {sp: load_dataset("sentence-transformers/stsb", split=sp) for sp in ["train", "validation"]}
TR1, TR2, TRY = col(stsb["train"], "sentence1"), col(stsb["train"], "sentence2"), np.array(col(stsb["train"], "score"), np.float32)
DV1, DV2, DVY = col(stsb["validation"], "sentence1"), col(stsb["validation"], "sentence2"), np.array(col(stsb["validation"], "score"), np.float32)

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
class KANNoBase(nn.Module):
    def __init__(self, i, o, G=3, k=3, zero=False):
        super().__init__(); self.k = k; self.register_buffer("grid", make_grid(i, G, k))
        self.spline_weight = nn.Parameter(torch.zeros(o, i, G + k) if zero else torch.randn(o, i, G + k) / math.sqrt(i))
    def forward(self, x):
        return F.linear(bspline(x, self.grid, self.k).reshape(x.size(0), -1), self.spline_weight.reshape(self.spline_weight.size(0), -1))
class ResKAN(nn.Module):                 # x + KAN(x) : part de l'identité, ne compresse pas
    def __init__(self, i):
        super().__init__(); self.kan = KANNoBase(i, i, zero=True)
    def forward(self, x): return x + self.kan(x)
def build(name, i):
    return {"Linear": lambda: nn.Linear(i, 128), "KAN-nb": lambda: KANNoBase(i, 128), "ResKAN": lambda: ResKAN(i)}[name]()
def cosent(c, y, lam=20.0):
    s = c * lam; diff = s[None, :] - s[:, None]; mask = (y[:, None] > y[None, :]).float(); diff = diff - (1 - mask) * 1e12
    return torch.logsumexp(torch.cat([torch.zeros(1, device=c.device), diff.flatten()]), 0)
def cosb(h, a, b, bs=8192):
    out = []
    with torch.no_grad():
        for i in range(0, len(a), bs): out.append(F.cosine_similarity(h(a[i:i+bs]), h(b[i:i+bs])).cpu().numpy())
    return np.concatenate(out)
def train(name, A1, A2, Y, V1, V2, VY, seed, max_ep, patience):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    h = build(name, A1.shape[1]).to(DEV); opt = torch.optim.AdamW(h.parameters(), lr=1e-3, weight_decay=1e-2)
    Yt = torch.tensor(Y, device=DEV); n = len(Yt); best, bst, bad = -1, None, 0
    for ep in range(max_ep):
        h.train(); perm = torch.randperm(n, device=DEV)
        for j in range(0, n, 128):
            idx = perm[j:j+128]; loss = cosent(F.cosine_similarity(h(A1[idx]), h(A2[idx])), Yt[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        h.eval(); s = spearmanr(cosb(h, V1, V2), VY)[0]
        if s > best + 1e-5: best, bst, bad = s, copy.deepcopy(h.state_dict()), 0
        else:
            bad += 1
            if bad >= patience: break
    h.load_state_dict(bst); h.eval(); return h

def unit_cos(a, b): return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-8)
SC = {}       # scores sur TEST
VS = {}       # scores sur VAL (pour régler alpha)

chrf = CHRF()
SC["chrF"] = np.array([chrf.sentence_score(m, [r]).score for m, r in zip(TEST.mt, TEST.ref)])
log("chrF fait")

# ---------------- MiniLM : encodage ----------------
mi = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=DEV)
enc = lambda L: mi.encode(list(L), batch_size=256, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
R = {"tr1": enc(TR1), "tr2": enc(TR2), "dv1": enc(DV1), "dv2": enc(DV2),
     "wtr_mt": enc(TRAIN.mt), "wtr_ref": enc(TRAIN.ref), "wva_mt": enc(VAL.mt), "wva_ref": enc(VAL.ref),
     "te_mt": enc(TEST.mt), "te_ref": enc(TEST.ref)}
del mi; torch.cuda.empty_cache(); log("MiniLM encodé")
SC["MiniLM cosine (raw)"] = unit_cos(R["te_mt"], R["te_ref"]); VS["raw"] = unit_cos(R["wva_mt"], R["wva_ref"])

def stdz(keys_fit):
    fit = np.concatenate([R[k] for k in keys_fit]); mu, sd = fit.mean(0), fit.std(0) + 1e-6
    return {k: torch.tensor((v - mu) / sd, device=DEV) for k, v in R.items()}
XS = stdz(["tr1", "tr2"])            # standardisation STS-B (comme l'article)
XW = stdz(["wtr_mt", "wtr_ref"])     # standardisation WMT train

SEEDS = [0, 1, 2]
# --- têtes entraînées sur STS-B (agent actuel et piste 2) ---
for name in ["KAN-nb", "ResKAN"]:
    te, va = [], []
    for sd_ in SEEDS:
        h = train(name, XS["tr1"], XS["tr2"], TRY, XS["dv1"], XS["dv2"], DVY, sd_, 200, 20)
        te.append(cosb(h, XS["te_mt"], XS["te_ref"])); va.append(cosb(h, XS["wva_mt"], XS["wva_ref"])); del h
    SC[f"{name} trained on STS-B"] = np.mean(te, 0); VS[f"{name} STS"] = np.mean(va, 0)
    log(f"{name} (STS-B) fait")
# --- piste 1 : fusion brut + tête STS (alpha réglé sur 2019) ---
def zs(x): return (x - x.mean()) / (x.std() + 1e-8)
best_a, best_s = 0, -1
for a in np.linspace(0, 1, 11):
    s = kendalltau(a * zs(VS["raw"]) + (1 - a) * zs(VS["KAN-nb STS"]), VAL.score)[0]
    if s > best_s: best_a, best_s = a, s
SC[f"Fusion raw + KAN-nb STS (alpha={best_a:.1f})"] = best_a * zs(SC["MiniLM cosine (raw)"]) + (1 - best_a) * zs(SC["KAN-nb trained on STS-B"])
log(f"fusion : alpha = {best_a:.1f}")
# --- piste 3 : têtes entraînées sur jugements de traduction (<= 2018) ---
TY = TRAIN.y.values; VY = VAL.score.values.astype(np.float32)
PER_SEED = {}
for name in ["Linear", "KAN-nb", "ResKAN"]:
    te = []
    for sd_ in SEEDS:
        h = train(name, XW["wtr_mt"], XW["wtr_ref"], TY, XW["wva_mt"], XW["wva_ref"], VY, sd_, 30, 5)
        c = cosb(h, XW["te_mt"], XW["te_ref"]); te.append(c); PER_SEED[(name, sd_)] = c; del h; torch.cuda.empty_cache()
    SC[f"{name} trained on WMT<=2018"] = np.mean(te, 0)
    log(f"{name} (WMT) fait")

# --- piste 4 : source + référence avec un encodeur multilingue ---
mm = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", device=DEV)
encm = lambda L: mm.encode(list(L), batch_size=256, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
te_src, te_mt, te_ref = encm(TEST.src), encm(TEST.mt), encm(TEST.ref)
va_src, va_mt, va_ref = encm(VAL.src), encm(VAL.mt), encm(VAL.ref)
del mm; torch.cuda.empty_cache()
SC["Multilingual cos(mt, ref)"] = unit_cos(te_mt, te_ref)
SC["Multilingual cos(mt, src)"] = unit_cos(te_mt, te_src)
best_b, best_s = 0, -1
for b in np.linspace(0, 1, 11):
    s = kendalltau(b * zs(unit_cos(va_mt, va_src)) + (1 - b) * zs(unit_cos(va_mt, va_ref)), VAL.score)[0]
    if s > best_s: best_b, best_s = b, s
SC[f"Multilingual src+ref (beta={best_b:.1f})"] = best_b * zs(SC["Multilingual cos(mt, src)"]) + (1 - best_b) * zs(SC["Multilingual cos(mt, ref)"])
SC[f"Best combo: WMT KAN-nb + multilingual src (beta={best_b:.1f})"] = best_b * zs(SC["Multilingual cos(mt, src)"]) + (1 - best_b) * zs(SC["KAN-nb trained on WMT<=2018"])
log("multilingue fait")

# ---------------- évaluation sur TEST (2020), par paire de langues ----------------
def per_lp(s): return pd.Series({lp: kendalltau(s[(TEST.lp == lp).values], TEST.score.values[(TEST.lp == lp).values])[0] for lp in LPS})
T = pd.DataFrame({k: per_lp(v) for k, v in SC.items()})
T.to_csv(f"{OUT}/wmt_improve_per_lp.csv")
rng = np.random.default_rng(0)
def comp(a, b):
    d = (T[a] - T[b]).values; bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)]
    return d.mean(), int((d > 0).sum()), len(d), *np.percentile(bs, [2.5, 97.5])
pd.set_option("display.width", 250); pd.set_option("display.float_format", "{:+.4f}".format)
print("\n=========== Kendall moyen sur le TEST 2020 (jamais vu à l'entraînement) ===========")
print(T.mean().sort_values(ascending=False).to_string())
print("\n=========== Comparaisons (unité = paire de langues, IC 95 % bootstrap) ===========")
REF = "KAN-nb trained on STS-B"
for k in T.columns:
    if k == REF: continue
    m_, pos, n_, lo, hi = comp(k, REF)
    print(f"{k:58s} − agent actuel : {m_:+.4f} ({pos}/{n_})  IC [{lo:+.4f}, {hi:+.4f}]")
for a, b in [("KAN-nb trained on WMT<=2018", "Linear trained on WMT<=2018"), ("ResKAN trained on WMT<=2018", "Linear trained on WMT<=2018"),
             ("KAN-nb trained on WMT<=2018", "MiniLM cosine (raw)")]:
    m_, pos, n_, lo, hi = comp(a, b); print(f"{a} − {b} : {m_:+.4f} ({pos}/{n_})  IC [{lo:+.4f}, {hi:+.4f}]")
T.mean().to_csv(f"{OUT}/wmt_improve_summary.csv")
log("TERMINÉ — fichiers : wmt_improve_per_lp.csv, wmt_improve_summary.csv")
