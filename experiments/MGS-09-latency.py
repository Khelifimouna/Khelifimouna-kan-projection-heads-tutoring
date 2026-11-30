# =====================================================================================
#  MGS-09 — Test 2 : mesure de vitesse reproductible (CPU, 1 thread)
#  Mesure séparément chaque composant, sur 200 paires publiques (STS-B test), 3 répétitions.
#  Kaggle : Accelerator = None (CPU), Internet On.
#  Facultatif : Add Input -> le dataset qui contient tinykan_cosine.pth (sinon : poids aléatoires,
#  ce qui ne change pas le temps de calcul).
#  Lancer via : Save Version > Save & Run All (Commit)          Durée : ~15 - 25 min
# =====================================================================================
import os, sys, subprocess, glob
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "sentence-transformers", "datasets", "pykan"], check=True)
import math, time, re, difflib, inspect, platform
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from datasets import load_dataset
from sentence_transformers import SentenceTransformer

torch.set_num_threads(1); torch.manual_seed(0); np.random.seed(0)
OUT = "/kaggle/working"; t0 = time.time()
def log(m): print(f"[{(time.time()-t0)/60:6.1f} min] {m}", flush=True)
cpu = subprocess.run("lscpu | grep 'Model name'", shell=True, capture_output=True, text=True).stdout.strip()
log(f"CPU : {cpu} | torch {torch.__version__} | threads = {torch.get_num_threads()}")

d = load_dataset("sentence-transformers/stsb", split="test")
PAIRS = list(zip(list(d["sentence1"]), list(d["sentence2"])))[:200]

def quantize(st):
    st[0].auto_model = torch.quantization.quantize_dynamic(st[0].auto_model, {torch.nn.Linear}, dtype=torch.qint8)
def unit(x): return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)

# ---------------- ancien Evaluator : 3 encodeurs int8 + TinyKAN (pykan) ----------------
from kan import KAN
def make_kan(**kw):
    sig = inspect.signature(KAN.__init__).parameters
    extra = {k: v for k, v in dict(auto_save=False, ckpt_path="/kaggle/tmp_kan", device="cpu").items() if k in sig}
    return KAN(**kw, **extra)
class TinyKANDistilled(nn.Module):
    def __init__(self, input_dim=9, grid=3):
        super().__init__()
        self.kan_main = make_kan(width=[[input_dim, 0], [16, 0], [8, 0], [1, 0]], grid=grid)
        self.linear_branch = nn.Sequential(nn.Linear(input_dim, 8), nn.GELU(), nn.Linear(8, 1))
        self.gate = nn.Sequential(nn.Linear(input_dim, 8), nn.ReLU(), nn.Linear(8, 2), nn.Softmax(dim=1))
        self.skip = nn.Linear(input_dim, 1)
    def forward(self, x):
        k = self.kan_main(x); l = self.linear_branch(x); g = self.gate(x)
        return (g * torch.cat([k, l], dim=1)).sum(dim=1, keepdim=True) + 0.05 * self.skip(x)
old = TinyKANDistilled(9, 3)
pth = glob.glob("/kaggle/input/**/tinykan_cosine.pth", recursive=True)
if pth: old.load_state_dict(torch.load(pth[0], map_location="cpu", weights_only=False), strict=False); log("poids TinyKAN chargés")
else: log("tinykan_cosine.pth absent : poids aléatoires (même temps de calcul)")
old.eval()
OLD_ENC = ["sentence-transformers/all-MiniLM-L6-v2", "sentence-transformers/all-mpnet-base-v2", "sentence-transformers/stsb-roberta-base"]
old_enc = []
for p in OLD_ENC:
    e = SentenceTransformer(p, device="cpu"); e.eval(); quantize(e); old_enc.append(e)
def old_features(cs):
    a1, a2, a3 = cs
    return torch.tensor([[a1, a2, a3, abs(a1-a2), abs(a1-a3), abs(a2-a3), np.mean(cs), max(cs), min(cs)]], dtype=torch.float32)
def old_as_deployed(r, l):            # comme en production : 2 appels par encodeur + 1 passe + 9 passes d'attribution
    cs = [float((unit(e.encode([r])) * unit(e.encode([l]))).sum()) for e in old_enc]
    f = old_features(cs)
    with torch.no_grad():
        base = old(f)
        for i in range(9): g = f.clone(); g[0, i] = 0; old(g)
    return base
def old_batched_no_attr(r, l):        # version la plus favorable à l'ancien : 1 appel par encodeur, sans attribution
    cs = []
    for e in old_enc:
        v = unit(e.encode([r, l])); cs.append(float((v[0] * v[1]).sum()))
    with torch.no_grad(): return old(old_features(cs))
F9 = old_features([0.8, 0.7, 0.75])
def old_head_only(r, l):
    with torch.no_grad(): return old(F9)
def old_attribution_only(r, l):
    with torch.no_grad():
        for i in range(9): g = F9.clone(); g[0, i] = 0; old(g)

# ---------------- nouvel Evaluator : MiniLM int8 + tête KAN-nb (d=128) ----------------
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
mini = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu"); mini.eval(); quantize(mini)
head = KANNoBase(384, 128).eval(); mu_t, sd_t = torch.zeros(384), torch.ones(384)
def new_evaluator(r, l):
    e = torch.tensor(mini.encode([r, l]))
    with torch.no_grad(): z = head((e - mu_t) / sd_t)
    return F.cosine_similarity(z[:1], z[1:])
E2 = torch.randn(2, 384)
def new_head_only(r, l):
    with torch.no_grad(): return head(E2)

# ---------------- agent de forme (copie de evaluator_v2.py) ----------------
_CONTR = {"don't": "do not", "doesn't": "does not", "didn't": "did not", "isn't": "is not", "aren't": "are not", "dont": "do not"}
def tokens(s):
    s = re.sub(r"[^\w\s'_]", " ", str(s).lower().replace("’", "'")); out = []
    for w in s.split(): out += _CONTR.get(w, w).split()
    return out
def form_agent(r, l, src=None):
    L, Rr = tokens(l), tokens(r); S = tokens(src if src else l)
    edits = [o for o in difflib.SequenceMatcher(None, S, Rr, autojunk=False).get_opcodes() if o[0] != "equal"]
    ok = set()
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, L, Rr, autojunk=False).get_opcodes():
        if op == "equal": ok.update(range(j1, j2))
    return sum(all(j in ok for j in range(j1, j2)) for _, _, _, j1, j2 in edits)

# ---------------- mesure ----------------
def bench(fn, reps=3):
    for p in PAIRS[:10]: fn(*p)                       # échauffement
    allt = []
    for _ in range(reps):
        for p in PAIRS:
            t1 = time.perf_counter(); fn(*p); allt.append((time.perf_counter() - t1) * 1000)
    a = np.array(allt)
    return {"median_ms": np.median(a), "p25_ms": np.percentile(a, 25), "p75_ms": np.percentile(a, 75),
            "p90_ms": np.percentile(a, 90), "n_calls": len(a)}
CONF = [("A. Ancien, comme déployé (2 appels/encodeur + attribution)", old_as_deployed),
        ("B. Ancien, 1 appel/encodeur, sans attribution", old_batched_no_attr),
        ("C. Ancienne tête TinyKAN seule (1 passe)", old_head_only),
        ("D. Attribution seule (9 passes TinyKAN)", old_attribution_only),
        ("E. Nouveau : MiniLM int8 + KAN-nb", new_evaluator),
        ("F. Nouvelle tête KAN-nb seule", new_head_only),
        ("G. Agent de forme seul", form_agent)]
rows = []
for name, fn in CONF:
    r = bench(fn); r["configuration"] = name; rows.append(r); log(f"{name} : médiane {r['median_ms']:.2f} ms")
L = pd.DataFrame(rows)[["configuration", "median_ms", "p25_ms", "p75_ms", "p90_ms", "n_calls"]]
L.to_csv(f"{OUT}/latency_reproducible.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.float_format", "{:.3f}".format)
print("\n=========== Latence par réponse (CPU 1 thread, 200 paires x 3) ===========")
print(L.to_string(index=False))
m = L.set_index("configuration").median_ms
print(f"\nAccélération A/E (ancien déployé vs nouveau) : x{m.iloc[0]/m.iloc[4]:.1f}")
print(f"Accélération B/E (ancien le plus favorable vs nouveau) : x{m.iloc[1]/m.iloc[4]:.1f}")
print(f"CPU : {cpu} | {platform.platform()}")
log("TERMINÉ — fichier : latency_reproducible.csv")
