# ============================================================
# EVALUATOR v2 — deux agents spécialisés + routage par catégorie
#   * FormAgent   : exercices de correction (grammar / conjugation / spelling)
#                   -> vérifie chaque "site d'erreur" (source -> référence), sans apprentissage
#   * MeaningAgent: traduction / rédaction
#                   -> 1 encodeur (MiniLM, int8) + tête de projection KAN (splines, d=128)
# Remplace TinyKAN-Distilled (3 encodeurs, ~257M paramètres, ~670 ms/paire)
# par ~23M paramètres et ~20 ms/paire (mesuré sur CPU, 1 thread).
# ============================================================
import math, os, re, difflib
from dataclasses import dataclass, field
from typing import List, Optional
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

torch.set_num_threads(int(os.environ.get('TORCH_THREADS', '1')))
EVALUATOR_VERSION = 'form-meaning-v2'
STRICT_CATEGORIES = {'grammar', 'conjugation', 'spelling'}
CEFR_LEVELS = [(0.90, 'C2'), (0.80, 'C1'), (0.70, 'B2'), (0.55, 'B1'), (0.40, 'A2'), (0.0, 'A1')]
LABEL_SCORE = {'fully_corrected': 1.0, 'partially_corrected': 0.5, 'uncorrected': 0.0}
LABEL_FR = {'fully_corrected': 'entièrement corrigée', 'partially_corrected': 'partiellement corrigée',
            'uncorrected': 'non corrigée', 'incomplete': 'incomplète', 'off_task': 'hors sujet'}

# ------------------------------------------------------------------ texte
_CONTR = {"don't": "do not", "doesn't": "does not", "didn't": "did not", "isn't": "is not", "aren't": "are not",
          "wasn't": "was not", "weren't": "were not", "can't": "can not", "cannot": "can not", "won't": "will not",
          "i'm": "i am", "it's": "it is", "i'll": "i will", "i've": "i have", "you're": "you are",
          "they're": "they are", "we're": "we are", "he's": "he is", "she's": "she is", "that's": "that is",
          "dont": "do not", "doesnt": "does not", "isnt": "is not", "im": "i am"}
def tokens(s: str) -> List[str]:
    s = str(s).lower().replace('’', "'").replace("''", "'")
    s = re.sub(r"[^\w\s'_]", ' ', s)
    out = []
    for w in s.split():
        out += _CONTR.get(w, w).split()
    return out
_STOP = set("a an the of to in on at for and or but is are was were be been it this that i you he she we they my your his her our their".split())

# ------------------------------------------------------------------ résultat
@dataclass
class EvalResult:
    agent: str                    # 'form' | 'meaning'
    label: str                    # fully/partially/uncorrected | incomplete | off_task | 'graded'
    score: float                  # [0,1] — utilisé par le Planner
    score_pct: float
    cefr: str
    feedback: str
    xai_explanation: str
    details: dict = field(default_factory=dict)
    raw_score: Optional[float] = None    # score sémantique brut (MeaningAgent) si calculé
    penalty: Optional[float] = None      # conservé pour compatibilité (non utilisé en v2)
    count_for_planner: bool = True       # False pour les réponses incomplètes

def cefr_of(score):
    for t, l in CEFR_LEVELS:
        if score >= t: return l
    return 'A1'

# ------------------------------------------------------------------ agent FORME
class FormAgent:
    """Compare la réponse aux 'sites d'erreur' de l'exercice : les opérations qui
    transforment la phrase fautive (source) en correction attendue (référence).
    Aucun paramètre appris. Validé sur 78 réponses réelles annotées à l'aveugle
    par deux annotateurs (kappa = 0.80 ; jeu de test : kappa = 0.65 contre 0.15
    pour l'évaluateur sémantique)."""
    MIN_LEN_RATIO = 0.5    # en dessous : réponse fragmentaire ("Was written", "If")

    def evaluate(self, learner: str, reference: str, source: Optional[str]) -> EvalResult:
        l, r = tokens(learner), tokens(reference)
        s = tokens(source) if source else []
        if l == r:
            return self._result('fully_corrected', 1.0, [], [], len(self._edits(s, r)) if s else 0)
        if len([t for t in l if t != '___']) < self.MIN_LEN_RATIO * len(r):
            return EvalResult('form', 'incomplete', 0.0, 0.0, 'A1',
                "Réponse incomplète — écrivez la phrase entière, pas seulement le mot manquant.",
                f"La réponse contient {len(l)} mot(s) alors que la phrase attendue en compte {len(r)} : "
                "elle n'est pas notée et n'affecte pas votre niveau.", {'expected': reference},
                count_for_planner=False)
        if not s:   # pas de phrase source : on compare directement à la référence
            s = []
        edits = self._edits(s, r)
        if not edits:
            edits = [(0, 0, j1, j2) for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, l, r, autojunk=False).get_opcodes() if op != 'equal']
        ok = set()
        for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, l, r, autojunk=False).get_opcodes():
            if op == 'equal': ok.update(range(j1, j2))
        fixed, remaining = [], []
        for i1, i2, j1, j2 in edits:
            wrong = ' '.join(t for t in s[i1:i2] if t != '___') or '___'
            right = ' '.join(r[j1:j2]) or '(supprimer)'
            done = all(j in ok for j in range(j1, j2)) if j2 > j1 else all(t not in l for t in s[i1:i2] if t != '___')
            (fixed if done else remaining).append((wrong, right))
        frac = len(fixed) / len(edits)
        label = 'fully_corrected' if frac == 1 else ('uncorrected' if frac == 0 else 'partially_corrected')
        if label == 'fully_corrected' and l != r:   # sites corrigés mais mots ajoutés ou supprimés ailleurs
            extra = [w for w in l if w not in r]
            missing = [w for w in r if w not in l]
            if extra or missing:
                label = 'partially_corrected'
                wrong = ' '.join(extra) if extra else '…'
                right = ' '.join(missing) if missing else '(supprimer)'
                remaining.append((wrong, right))
                return self._result(label, frac, fixed, remaining, len(edits), new_errors=1)
        return self._result(label, frac, fixed, remaining, len(edits))

    @staticmethod
    def _edits(s, r):
        if not s: return []
        return [(i1, i2, j1, j2) for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, s, r, autojunk=False).get_opcodes() if op != 'equal']

    @staticmethod
    def _fmt(w, c):
        if w in ('___', '…'):
            return f"dans le trou, « {c} »"
        if c == '(supprimer)':
            return f"supprimer « {w} »"
        return f"« {w} » → « {c} »"

    def _result(self, label, frac, fixed, remaining, n_sites, new_errors=0):
        score = LABEL_SCORE[label] if label != 'partially_corrected' else 0.25 + 0.5 * frac
        n = max(n_sites, 1)
        n_fixed = n_sites if (label == 'fully_corrected' and not fixed) else len(fixed)
        site_left = remaining[:len(remaining) - new_errors]
        added = remaining[len(remaining) - new_errors:] if new_errors else []
        parts = [f"Erreurs de l'exercice corrigées : {n_fixed} sur {n}."]
        if site_left:
            parts.append("Reste à corriger : " + '; '.join(self._fmt(w, c) for w, c in site_left[:3]) + ".")
        if added:
            parts.append("Nouvelle erreur : " + '; '.join(self._fmt(w, c) for w, c in added) + ".")
        xai = ' '.join(parts)
        fb = f"Réponse {LABEL_FR[label]} — {n_fixed}/{n} erreur(s) corrigée(s)."
        return EvalResult('form', label, float(score), float(score) * 100, cefr_of(score), fb, xai,
                          {'fixed': fixed, 'remaining': remaining, 'n_sites': n_sites,
                           'n_fixed': n_fixed, 'new_errors': new_errors})

# ------------------------------------------------------------------ agent SENS
def _make_grid(n, G, k, lo=-3.0, hi=3.0):
    h = (hi - lo) / G
    return (torch.arange(-k, G + k + 1, dtype=torch.float32) * h + lo).expand(n, -1).contiguous()
def _bspline(x, g, k):
    x = x.unsqueeze(-1); b = ((x >= g[:, :-1]) & (x < g[:, 1:])).to(x.dtype)
    for j in range(1, k + 1):
        b = ((x - g[:, :-(j + 1)]) / (g[:, j:-1] - g[:, :-(j + 1)]) * b[:, :, :-1]) + \
            ((g[:, j + 1:] - x) / (g[:, j + 1:] - g[:, 1:(-j)]) * b[:, :, 1:])
    return b
class KANProjectionHead(nn.Module):
    """Tête de projection KAN à splines (sans branche de base), 384 -> d. Exportable en ONNX."""
    def __init__(self, i=384, o=128, G=3, k=3):
        super().__init__(); self.k = k; self.register_buffer('grid', _make_grid(i, G, k))
        self.spline_weight = nn.Parameter(torch.randn(o, i, G + k) / math.sqrt(i))
    def forward(self, x):
        return F.linear(_bspline(x, self.grid, self.k).reshape(x.size(0), -1),
                        self.spline_weight.reshape(self.spline_weight.size(0), -1))

class MeaningAgent:
    def __init__(self, head_path, encoder='sentence-transformers/all-MiniLM-L6-v2', quantize=True):
        from sentence_transformers import SentenceTransformer
        ck = torch.load(head_path, map_location='cpu', weights_only=False)
        self.head = KANProjectionHead(len(ck['mu']), ck['state_dict']['spline_weight'].shape[0])
        self.head.load_state_dict(ck['state_dict']); self.head.eval()
        self.mu = torch.tensor(np.asarray(ck['mu']), dtype=torch.float32)
        self.sd = torch.tensor(np.asarray(ck['sd']), dtype=torch.float32)
        self.a, self.b = [float(v) for v in ck['calib']]
        self.encoder = SentenceTransformer(encoder, device='cpu'); self.encoder.eval()
        if quantize:
            try:
                self.encoder[0].auto_model = torch.quantization.quantize_dynamic(
                    self.encoder[0].auto_model, {torch.nn.Linear}, dtype=torch.qint8)
            except Exception as e:
                print(f'[MeaningAgent] quantization skipped: {e}')
        n_params = sum(p.numel() for p in self.head.parameters())
        print(f'[MeaningAgent] encoder + KAN head loaded ✅ (head: {n_params:,} params)')

    @torch.no_grad()
    def similarity(self, a: str, b: str) -> float:
        e = torch.tensor(self.encoder.encode([a, b]), dtype=torch.float32)
        z = self.head((e - self.mu) / self.sd)
        cos = float(F.cosine_similarity(z[:1], z[1:]))
        return float(np.clip(self.a * cos + self.b, 0.0, 1.0))

    def evaluate(self, learner: str, reference: str) -> EvalResult:
        # Réponse identique à la référence (après normalisation) : score maximal, comme pour l'agent forme.
        score = 1.0 if tokens(learner) == tokens(reference) else self.similarity(reference, learner)
        lw, rw = set(tokens(learner)), [w for w in tokens(reference) if w not in _STOP]
        missing = [w for w in dict.fromkeys(rw) if w not in lw]
        cefr = cefr_of(score)
        if score >= 0.90: fb = 'Excellent'
        elif score >= 0.75: fb = 'Bon'
        elif score >= 0.55: fb = 'Satisfaisant'
        elif score >= 0.40: fb = 'À améliorer'
        else: fb = 'Insuffisant'
        fb = f"{fb} — similarité de sens {score*100:.0f}% | niveau de réponse {cefr}"
        xai = (f"Proximité de sens avec la réponse attendue : {score*100:.0f}%. "
               + (f"Mots-clés de la référence absents : {', '.join(missing[:5])}." if missing
                  else "Tous les mots-clés de la référence sont présents."))
        label = 'off_task' if score < 0.15 else 'graded'
        return EvalResult('meaning', label, score, score * 100, cefr, fb, xai,
                          {'missing_keywords': missing}, raw_score=score)

# ------------------------------------------------------------------ routeur
class HybridEvaluator:
    """Point d'entrée unique, même signature que l'ancien KANEvaluator.evaluate()."""
    def __init__(self, head_path):
        self.form = FormAgent()
        self.meaning = MeaningAgent(head_path)

    def evaluate(self, reference, learner, category=None, source_sentence=None) -> EvalResult:
        if category in STRICT_CATEGORIES:
            res = self.form.evaluate(learner, reference, source_sentence)
            if res.label not in ('incomplete',):
                sem = self.meaning.similarity(reference, learner)   # garde-fou : réponse sans rapport
                res.raw_score = sem
                if sem < 0.30 and res.label != 'fully_corrected':
                    res.label, res.score, res.score_pct, res.cefr = 'off_task', 0.0, 0.0, 'A1'
                    res.feedback = "Réponse sans rapport avec la phrase de l'exercice."
                    res.xai_explanation = f"Sens très éloigné de la phrase attendue ({sem*100:.0f}%)."
            return res
        return self.meaning.evaluate(learner, reference)
