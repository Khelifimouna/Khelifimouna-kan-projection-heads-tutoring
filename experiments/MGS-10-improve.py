# =====================================================================================
#  MGS-10 — Peut-on augmenter le gain de la tête KAN ? (3 pistes issues de la littérature)
#   (1) Entrée multi-couches : moyenne des 4 dernières couches du Transformer (BERT-LC, EMNLP 2023 Findings)
#   (2) Régularisation de lissage des splines (pénalité de courbure ; guides pratiques KAN 2025-2026)
#   (3) Moyenne mobile des poids (EMA), proche de SWA / des "weight soups" qui améliorent le hors-domaine
#  Protocole identique à l'article : 5 encodeurs figés x d in {64,128} x 5 seeds, CoSENT, arrêt sur STS-B dev.
#  Kaggle : GPU T4, Internet On, aucune donnée à ajouter.
#  Lancer via : Save Version > Save & Run All (Commit)          Durée : ~1 h - 1 h 30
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
# (nom, tête, lissage, EMA) ; chaque config est testée sur les deux entrées : "last" (sortie standard) et "layers" (multi-couches)
CONFIGS = [("Linear", "lin", 0.0, False), ("KAN-nb", "kan", 0.0, False), ("KAN-nb+smooth", "kan", 0.1, False),
           ("KAN-nb+EMA", "kan", 0.0, True), ("KAN-nb+smooth+EMA", "kan", 0.1, True)]
INPUTS = ["last", "layers"]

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
    def curvature(self):                     # courbure relative des splines (sans dimension)
        w = self.spline_weight; d2 = w[..., 2:] - 2 * w[..., 1:-1] + w[..., :-2]
        return (d2 ** 2).mean() / (w ** 2).mean().clamp_min(1e-8)

def cosent(c, y, lam=20.0):
    s = c * lam; diff = s[None, :] - s[:, None]; mask = (y[:, None] > y[None, :]).float(); diff = diff - (1 - mask) * 1e12
    return torch.logsumexp(torch.cat([torch.zeros(1, device=c.device), diff.flatten()]), 0)
def sp(a, b, y, h):
    with torch.no_grad(): return spearmanr(F.cosine_similarity(h(a), h(b)).cpu().numpy(), y)[0]
def train(kind, smooth, use_ema, X, d, seed):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    i = X["tr1"].shape[1]; h = (KANNoBase(i, d) if kind == "kan" else nn.Linear(i, d)).to(DEV)
    ema = copy.deepcopy(h) if use_ema else None
    opt = torch.optim.AdamW(h.parameters(), lr=1e-3, weight_decay=1e-2)
    Y = torch.tensor(TRY, device=DEV); n = len(Y); best, bst, bad, ep = -1, None, 0, 0
    for ep in range(200):
        h.train(); perm = torch.randperm(n, device=DEV)
        for j in range(0, n, 128):
            idx = perm[j:j+128]; loss = cosent(F.cosine_similarity(h(X["tr1"][idx]), h(X["tr2"][idx])), Y[idx])
            if smooth > 0: loss = loss + smooth * h.curvature()
            opt.zero_grad(); loss.backward(); opt.step()
            if use_ema:
                with torch.no_grad():
                    for pe, ph in zip(ema.parameters(), h.parameters()): pe.mul_(0.995).add_(ph, alpha=0.005)
        m = ema if use_ema else h; m.eval(); s = sp(X["dv1"], X["dv2"], DVY, m)
        if s > best + 1e-5: best, bst, bad = s, copy.deepcopy(m.state_dict()), 0
        else:
            bad += 1
            if bad >= 20: break
    m = ema if use_ema else h; m.load_state_dict(bst); m.eval(); return m, ep + 1

def encode_both(path, prefix, sents):
    st = SentenceTransformer(path, device=DEV); st.eval()
    last = st.encode([prefix + s for s in sents], batch_size=256, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    tok, am = st.tokenizer, st[0].auto_model; out = []
    with torch.no_grad():
        for b in range(0, len(sents), 256):
            t = tok([prefix + s for s in sents[b:b+256]], padding=True, truncation=True, max_length=256, return_tensors="pt").to(DEV)
            hs = am(**t, output_hidden_states=True).hidden_states
            hid = torch.stack(hs[-4:]).mean(0); msk = t["attention_mask"].unsqueeze(-1).float()
            out.append(((hid * msk).sum(1) / msk.sum(1)).cpu().numpy())
    del st; torch.cuda.empty_cache()
    return last, np.concatenate(out).astype(np.float32)

rows = []; n_total = len(ENCODERS) * len(DIMS) * len(SEEDS) * len(CONFIGS) * len(INPUTS); n_done, t_tr = 0, 0.0
for enc, (path, prefix) in ENCODERS.items():
    sents = sorted(set(TR1 + TR2 + DV1 + DV2 + [s for v in EVAL.values() for s in v[0] + v[1]]))
    emb_last, emb_layers = encode_both(path, prefix, sents); idx = {s: i for i, s in enumerate(sents)}
    log(f"{enc} encodé ({len(sents)} phrases)")
    for inp, emb in [("last", emb_last), ("layers", emb_layers)]:
        E = lambda L: emb[[idx[s] for s in L]]
        raw = {"tr1": E(TR1), "tr2": E(TR2), "dv1": E(DV1), "dv2": E(DV2)}
        for k, (a, b, _) in EVAL.items(): raw[k + "_1"], raw[k + "_2"] = E(a), E(b)
        tr = np.concatenate([raw["tr1"], raw["tr2"]]); mu, sd = tr.mean(0), tr.std(0) + 1e-6
        X = {k: torch.tensor((v - mu) / sd, device=DEV) for k, v in raw.items()}
        for d in DIMS:
            for seed in SEEDS:
                for name, kind, smooth, use_ema in CONFIGS:
                    t1 = time.time(); h, ep = train(kind, smooth, use_ema, X, d, seed)
                    r = {"encoder": enc, "input": inp, "d": d, "head": name, "seed": seed, "epochs": ep}
                    for k, (_, _, y) in EVAL.items(): r[k + "_S"] = sp(X[k + "_1"], X[k + "_2"], y, h)
                    r["transfer_S"] = np.mean([r[k + "_S"] for k in TRANSFER]); rows.append(r)
                    n_done += 1; t_tr += time.time() - t1; del h; torch.cuda.empty_cache()
            log(f"{enc} {inp} d={d} fait ({n_done}/{n_total}, reste ~{t_tr/n_done*(n_total-n_done)/60:.0f} min)")
        pd.DataFrame(rows).to_csv(f"{OUT}/runs_improve.csv", index=False)

R = pd.DataFrame(rows); R.to_csv(f"{OUT}/runs_improve.csv", index=False)
R["config"] = R["head"] + " | " + R["input"]
rng = np.random.default_rng(0)
def hier(P, B=5000):
    encs = P.enc.unique(); bs = []
    for _ in range(B):
        v = [P[P.enc == e]["diff"].values for e in rng.choice(encs, len(encs))]
        bs.append(np.mean([x[rng.integers(0, len(x), len(x))].mean() for x in v]))
    return np.percentile(bs, [2.5, 97.5])
REF = "KAN-nb | last"
out = []
for c in sorted(R.config.unique()):
    for met in ["transfer_S", "stsb_test_S"]:
        P = []
        for (e, d), s in R.groupby(["encoder", "d"]):
            a = s[s.config == c].set_index("seed")[met]; b = s[s.config == REF].set_index("seed")[met]
            for sd_ in a.index.intersection(b.index): P.append((e, a[sd_] - b[sd_]))
        P = pd.DataFrame(P, columns=["enc", "diff"]); Em = P.groupby("enc")["diff"].mean()
        lo, hi = hier(P) if c != REF else (0.0, 0.0)
        out.append({"config": c, "metric": met, "mean": R[R.config == c][met].mean(), "diff_vs_KAN-nb|last": P["diff"].mean(),
                    "enc_positive": f"{int((Em > 0).sum())}/{len(Em)}", "CI95_low": lo, "CI95_high": hi})
S = pd.DataFrame(out); S.to_csv(f"{OUT}/summary_improve.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.float_format", "{:+.4f}".format)
print("\n=========== Écart avec la tête KAN-nb actuelle (entrée standard), unité = encodeur ===========")
for met in ["transfer_S", "stsb_test_S"]:
    print(f"\n--- {met} ---"); print(S[S.metric == met].sort_values("mean", ascending=False).drop(columns="metric").to_string(index=False))
log("TERMINÉ — fichiers : runs_improve.csv, summary_improve.csv")
