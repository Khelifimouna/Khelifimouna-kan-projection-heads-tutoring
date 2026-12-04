# =====================================================================================
#  MGS-14 — Does the KAN-nb gain come from ignoring values outside the spline grid?
#           And is the failure of the Fourier basis due to a weak configuration?
#  Heads (same protocol as the paper: 5 frozen encoders x d in {64,128} x 5 seeds, CoSENT,
#  early stopping on STS-B dev, inputs standardised per dimension):
#     Linear | KAN-nb (grid [-3,3]) | KAN-nb-wide (grid [-9,9], same knot spacing)
#     Clip-Lin  = Linear(clip(x,-3,3))     | Tanh-Lin = Linear(tanh(x))
#     SoftClip-Lin = Linear(3*tanh(x/3))
#     Fourier-K3 (as in the paper: 3 frequencies + SiLU base)
#     Fourier-K8 (8 frequencies, no base, scaled init)  | Fourier-K8-s (same, inputs scaled by pi/3)
#  Also reports the share of standardised inputs outside the grid (|x|>3) and outside the
#  support of the cubic B-splines (|x|>9), per encoder and per evaluation set.
#  Kaggle: GPU T4, Internet On, no data to add.
#  Run with: Save Version > Save & Run All (Commit)          Duration: about 2 h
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
log("data loaded")

ENCODERS = {"minilm": ("sentence-transformers/all-MiniLM-L6-v2", ""), "bge": ("BAAI/bge-small-en-v1.5", ""),
            "e5-small": ("intfloat/e5-small-v2", "query: "), "gte-small": ("thenlper/gte-small", ""),
            "mpnet-base": ("sentence-transformers/all-mpnet-base-v2", "")}
DIMS, SEEDS = [64, 128], [0, 1, 2, 3, 4]
HEADS = ["Linear", "KAN-nb", "KAN-nb-wide", "Clip-Lin", "Tanh-Lin", "SoftClip-Lin", "Fourier-K3", "Fourier-K8", "Fourier-K8-s"]

def make_grid(n, G, k, lo, hi):
    h = (hi - lo) / G
    return (torch.arange(-k, G + k + 1, dtype=torch.float32) * h + lo).expand(n, -1).contiguous()
def bspline(x, g, k):
    x = x.unsqueeze(-1); b = ((x >= g[:, :-1]) & (x < g[:, 1:])).to(x.dtype)
    for j in range(1, k + 1):
        b = ((x - g[:, :-(j + 1)]) / (g[:, j:-1] - g[:, :-(j + 1)]) * b[:, :, :-1]) + \
            ((g[:, j + 1:] - x) / (g[:, j + 1:] - g[:, 1:(-j)]) * b[:, :, 1:])
    return b
class KANNoBase(nn.Module):            # identical to the paper for lo=-3, hi=3, G=3
    def __init__(self, i, o, G=3, k=3, lo=-3.0, hi=3.0):
        super().__init__(); self.k = k; self.register_buffer("grid", make_grid(i, G, k, lo, hi))
        self.spline_weight = nn.Parameter(torch.randn(o, i, G + k) / math.sqrt(i))
    def forward(self, x):
        return F.linear(bspline(x, self.grid, self.k).reshape(x.size(0), -1), self.spline_weight.reshape(self.spline_weight.size(0), -1))
class FixedLin(nn.Module):             # fixed per-dimension function, then linear projection
    def __init__(self, i, o, fn):
        super().__init__(); self.fn = fn; self.lin = nn.Linear(i, o)
    def forward(self, x): return self.lin(self.fn(x))
class FourierPaper(nn.Module):         # configuration of the paper (K=3 frequencies, SiLU base branch, coef init 0.01)
    def __init__(self, i, o, K=3):
        super().__init__(); self.register_buffer("kf", torch.arange(1, K + 1, dtype=torch.float32))
        self.base_weight = nn.Parameter(torch.empty(o, i)); nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5))
        self.coef = nn.Parameter(torch.randn(o, i * 2 * K) * 0.01)
    def forward(self, x):
        xk = x.unsqueeze(-1) * self.kf
        f = torch.cat([torch.cos(xk), torch.sin(xk)], -1).reshape(x.size(0), -1)
        return F.linear(F.silu(x), self.base_weight) + F.linear(f, self.coef)
class FourierKAN(nn.Module):           # FourierKAN-style layer: K frequencies, no base, init scaled like KAN-nb
    def __init__(self, i, o, K=8, scale=1.0):
        super().__init__(); self.scale = scale
        self.register_buffer("kf", torch.arange(1, K + 1, dtype=torch.float32))
        self.coef = nn.Parameter(torch.randn(o, i * 2 * K) / math.sqrt(i * K)); self.bias = nn.Parameter(torch.zeros(o))
    def forward(self, x):
        xk = (x * self.scale).unsqueeze(-1) * self.kf
        f = torch.cat([torch.cos(xk), torch.sin(xk)], -1).reshape(x.size(0), -1)
        return F.linear(f, self.coef, self.bias)
def build(name, i, d):
    return {"Linear": lambda: nn.Linear(i, d),
            "KAN-nb": lambda: KANNoBase(i, d),
            "KAN-nb-wide": lambda: KANNoBase(i, d, G=9, lo=-9.0, hi=9.0),
            "Clip-Lin": lambda: FixedLin(i, d, lambda x: x.clamp(-3, 3)),
            "Tanh-Lin": lambda: FixedLin(i, d, torch.tanh),
            "SoftClip-Lin": lambda: FixedLin(i, d, lambda x: 3 * torch.tanh(x / 3)),
            "Fourier-K3": lambda: FourierPaper(i, d),
            "Fourier-K8": lambda: FourierKAN(i, d, K=8, scale=1.0),
            "Fourier-K8-s": lambda: FourierKAN(i, d, K=8, scale=math.pi / 3)}[name]()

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
    h.load_state_dict(bst); h.eval(); return h, sum(p.numel() for p in h.parameters())

rows, outl = [], []; n_total = len(ENCODERS) * len(DIMS) * len(SEEDS) * len(HEADS); n_done, t_tr = 0, 0.0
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
    # --- share of inputs outside the grid ---
    for setname, keys in [("stsb_train", ["tr1", "tr2"])] + [(k, [k + "_1", k + "_2"]) for k in EVAL]:
        z = np.abs(np.concatenate([X[q].cpu().numpy() for q in keys]))
        outl.append({"encoder": enc, "set": setname, "share_abs_gt3": (z > 3).mean(), "share_abs_gt9": (z > 9).mean(),
                     "dims_with_any_gt3": int((z > 3).any(0).sum()), "dims_with_any_gt9": int((z > 9).any(0).sum()),
                     "n_dims": z.shape[1], "max_abs": z.max()})
    log(f"{enc} encoded")
    for d in DIMS:
        for seed in SEEDS:
            for name in HEADS:
                t1 = time.time(); h, npar = train(name, X, d, seed)
                r = {"encoder": enc, "d": d, "head": name, "seed": seed, "params": npar}
                for k, (_, _, y) in EVAL.items(): r[k + "_S"] = spearmanr(cos(h, X[k + "_1"], X[k + "_2"]), y)[0]
                r["transfer_S"] = np.mean([r[k + "_S"] for k in TRANSFER]); rows.append(r)
                n_done += 1; t_tr += time.time() - t1; del h; torch.cuda.empty_cache()
        log(f"{enc} d={d} done ({n_done}/{n_total}, ~{t_tr/n_done*(n_total-n_done)/60:.0f} min left)")
    pd.DataFrame(rows).to_csv(f"{OUT}/runs_grid_fourier.csv", index=False); pd.DataFrame(outl).to_csv(f"{OUT}/outside_grid.csv", index=False)

R = pd.DataFrame(rows); R.to_csv(f"{OUT}/runs_grid_fourier.csv", index=False)
O = pd.DataFrame(outl); O.to_csv(f"{OUT}/outside_grid.csv", index=False)
rng = np.random.default_rng(0)
def hier(P, B=5000):
    encs = P.enc.unique(); bs = []
    for _ in range(B):
        v = [P[P.enc == e]["diff"].values for e in rng.choice(encs, len(encs))]
        bs.append(np.mean([x[rng.integers(0, len(x), len(x))].mean() for x in v]))
    return np.percentile(bs, [2.5, 97.5])
out = []
for met in ["transfer_S", "stsb_test_S"]:
    for ref in ["Linear", "KAN-nb"]:
        for name in HEADS:
            if name == ref: continue
            P = []
            for (e, d), s in R.groupby(["encoder", "d"]):
                a = s[s["head"] == name].set_index("seed")[met]; b = s[s["head"] == ref].set_index("seed")[met]
                for sd_ in a.index: P.append((e, a[sd_] - b[sd_]))
            P = pd.DataFrame(P, columns=["enc", "diff"]); Em = P.groupby("enc")["diff"].mean(); lo, hi = hier(P)
            out.append({"metric": met, "head": name, "vs": ref, "mean_head": R[R["head"] == name][met].mean(),
                        "diff": P["diff"].mean(), "enc_positive": f"{int((Em > 0).sum())}/{len(Em)}",
                        "runs_positive": f"{int((P['diff'] > 0).sum())}/{len(P)}", "CI95_low": lo, "CI95_high": hi})
S = pd.DataFrame(out); S.to_csv(f"{OUT}/summary_grid_fourier.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.float_format", "{:+.4f}".format)
print("\n=========== Share of standardised inputs outside the grid ===========")
print(O.groupby("encoder")[["share_abs_gt3", "share_abs_gt9", "dims_with_any_gt3", "dims_with_any_gt9", "max_abs"]].mean().to_string())
for met in ["transfer_S", "stsb_test_S"]:
    print(f"\n=========== {met}: difference with Linear and with KAN-nb (encoder = unit, 95% CI) ===========")
    print(S[S.metric == met].drop(columns="metric").to_string(index=False))
g = S[(S.metric == "transfer_S") & (S.vs == "Linear")].set_index("head")["diff"]
for h in ["Clip-Lin", "Tanh-Lin", "SoftClip-Lin", "KAN-nb-wide"]:
    print(f"share of the KAN-nb transfer gain recovered by {h}: {100*g[h]/g['KAN-nb']:.0f} %")
log("DONE — files: runs_grid_fourier.csv, outside_grid.csv, summary_grid_fourier.csv")
