import os, json, re
import gradio as gr
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# main.py = version multi-agents (agents.py) ; app.py = version précédente, conservée en secours.
from evaluator_v2 import LABEL_FR
from agents import Society, COORDINATION
EVALUATOR_VERSION = f'agents-v4-bus-{COORDINATION}'

# Compatibilité ZeroGPU : ce matériel exige au moins une fonction @spaces.GPU au démarrage.
# L'application tourne entièrement sur CPU ; cette fonction n'est jamais appelée.
# Sans effet sur un Space « CPU basic » (le module `spaces` y est absent ou inutilisé).
try:
    import spaces
    @spaces.GPU
    def _zerogpu_placeholder():
        return None
except Exception:
    pass
from teacher import GeminiTeacher, EXERCISES, CATEGORY_LABELS
from profiler import LearnerProfiler
from reporter import ReporterAgent, review_queue

BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH   = os.path.join(BASE_DIR, 'kan_head_minilm_d128.pt')
GEMINI_KEY   = os.environ.get('GEMINI_API_KEY', '')
PROFILE_PATH = os.path.join(BASE_DIR, 'profiles.json')

print("Initializing agents...")
teacher   = GeminiTeacher(GEMINI_KEY) if GEMINI_KEY else None
profiler  = LearnerProfiler(PROFILE_PATH)
society   = Society(MODEL_PATH, gemini_client=teacher.client if teacher else None,
                    teacher=teacher, profiler=profiler)
reporter  = ReporterAgent()
print("All agents initialized")

# NOTE: session-specific data (current_exercise, last_given) is now stored in
# a per-browser-session gr.State component instead of module-level globals,
# to prevent concurrent users from overwriting each other's session data.

# ---------------------------------------------------------------------
# Visual identity -- refined, professional SaaS-style palette
# ---------------------------------------------------------------------
INK     = "#1A2332"
SUBINK  = "#64748B"
RULE    = "#E2E5EA"
PAPER   = "#F7F8FA"
CARD    = "#FFFFFF"
ACCENT  = "#4F46E5"
DATA    = "#0F766E"
LIGHT   = "#C7D2FE"

theme = gr.themes.Base(
    primary_hue=gr.themes.colors.indigo,
    neutral_hue=gr.themes.colors.slate,
    font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "monospace"],
)

CSS = f"""
@import url('https://fonts.googleapis.com/css2?family=Newsreader:ital,wght@0,400;0,500;0,600;1,400&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

.gradio-container {{ background: {PAPER} !important; max-width: 1180px !important; font-family: 'Inter', sans-serif; }}

#masthead {{
    border-bottom: 1px solid {RULE}; padding-bottom: 18px; margin-bottom: 20px;
}}
#masthead .kicker {{ font-size: 11px; letter-spacing: 1.5px; text-transform: uppercase; color: {SUBINK}; font-weight: 500; }}
#masthead h1 {{ font-family: 'Newsreader', serif; font-size: 26px; font-weight: 600; color: {INK}; margin: 4px 0 0 0; }}

/* --- Signature element: agent pipeline status strip --- */
#agent-strip {{
    display: flex; align-items: center; gap: 0; margin: 14px 0 0 0;
    background: {CARD}; border: 1px solid {RULE}; border-radius: 10px; padding: 10px 16px;
}}
.agent-node {{
    display: flex; align-items: center; gap: 8px; font-size: 12px; font-weight: 500; color: {SUBINK};
    padding: 4px 10px; border-radius: 20px; transition: all 0.2s ease;
}}
.agent-node .dot {{
    width: 7px; height: 7px; border-radius: 50%; background: {RULE}; flex-shrink: 0;
}}
.agent-node.active {{ background: {LIGHT}; color: {ACCENT}; }}
.agent-node.active .dot {{ background: {ACCENT}; }}
.agent-arrow {{ color: {RULE}; font-size: 13px; margin: 0 2px; }}

.section-label {{
    font-size: 11px; letter-spacing: 1.2px; text-transform: uppercase; font-weight: 600;
    color: {ACCENT}; border-bottom: 1px solid {RULE}; padding-bottom: 6px; margin-bottom: 12px;
}}
.sheet {{
    background: {CARD}; border: 1px solid {RULE}; border-radius: 12px; padding: 20px 22px;
    box-shadow: 0 1px 2px rgba(26,35,50,0.04), 0 4px 12px rgba(26,35,50,0.03);
}}
.note {{ font-size: 12px; color: {SUBINK}; font-style: italic; }}

/* Scores/data in monospace for a "measured" feel */
.score-value, .data-figure {{ font-family: 'JetBrains Mono', monospace; font-weight: 500; }}

[role="option"], [role="option"] *,
ul[role="listbox"] li, ul[role="listbox"] li *,
.wrap-inner, .wrap-inner *, .icon-wrap, .icon-wrap *,
.dropdown-arrow, .dropdown-arrow *, svg.dropdown-arrow,
[data-testid="dropdown"], [data-testid="dropdown"] svg, [data-testid="dropdown"] .icon-wrap,
.options, .options *, .options li, .options .item,
[data-testid="dropdown"] ul li, [data-testid="dropdown"] ul li *,
ul.options li, ul.options li *,
div.options li, div.options div,
.gr-dropdown ul li, .gr-dropdown ul li *,
select, select option {{ cursor: pointer !important; }}
"""

TYPE_CHOICES = [(label, key) for key, label in CATEGORY_LABELS.items()] + \
               [('Automatic (Planner-selected)', 'auto')]


def agent_strip_html(active=None):
    """Renders the agent status strip, highlighting whichever
    agent(s) just acted, so the multi-agent flow is visible at a glance."""
    active = active or []
    nodes = [
        ('form', 'Form'),
        ('meaning', 'Meaning'),
        ('judge', 'Judge'),
        ('teacher', 'Teacher'),
        ('planner', 'Planner'),
        ('reporter', 'Reporter'),
    ]
    parts = []
    for i, (key, label) in enumerate(nodes):
        cls = "agent-node active" if key in active else "agent-node"
        parts.append(f'<div class="{cls}"><span class="dot"></span>{label}</div>')
        if i < len(nodes) - 1:
            parts.append('<span class="agent-arrow">&#8594;</span>')
    return f'<div id="agent-strip">{"".join(parts)}</div>'


def acting_agents(trace):
    """Agents that did something for this answer, read from the message log
    (the Planner is lit only when it counted the answer)."""
    out = []
    for m in trace:
        who = m['from']
        if who == 'learner' or m['act'] in ('propose', 'refuse', 'reject-proposal') and who != 'judge':
            continue
        if who == 'planner' and not m.get('counted'):
            continue
        if who not in out:
            out.append(who)
    return out


def plot_xai(result):
    """v2 : agent forme -> sites d'erreur corrigés / restants ; agent sens -> position du score."""
    plt.rcParams['font.family'] = 'serif'
    dark, light, red = '#0F766E', '#C7D2FE', '#B91C1C'
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8)); fig.patch.set_facecolor('#ffffff')
    ax1 = axes[0]
    if result.agent == 'form' and result.details.get('n_sites'):
        fixed = result.details.get('fixed', []); remaining = result.details.get('remaining', [])
        labels = [f"{w} → {c}" for w, c in fixed + remaining]
        colors = [dark] * len(fixed) + [red] * len(remaining)
        if labels:
            ax1.barh(labels, [1] * len(labels), color=colors, height=0.55)
            ax1.set_xticks([]); ax1.invert_yaxis()
        else:   # réponse identique à la correction attendue
            ax1.axis('off')
            ax1.text(0.0, 0.5, f"Toutes les erreurs de l'exercice sont corrigées ({result.details['n_sites']} site(s)).",
                     fontsize=11, color=dark, va='center')
        ax1.set_title("Erreurs corrigées (vert) / restantes (rouge)\nErrors fixed (green) / remaining (red)", fontsize=10.5, color=dark)
    else:
        missing = result.details.get('missing_keywords', [])
        ax1.axis('off')
        txt = ("Mots-clés de la référence absents :\n" + ", ".join(missing[:8])) if missing else "Tous les mots-clés sont présents."
        ax1.text(0.0, 0.5, txt, fontsize=11, color=dark, va='center', wrap=True)
        ax1.set_title("Agent sens : éléments de contenu\nMeaning agent: content items", fontsize=10.5, color=dark)
    for s in ['top', 'right']: ax1.spines[s].set_visible(False)
    ax2 = axes[1]
    levels = ['A1','A2','B1','B2','C1','C2']; thresholds = [0, 0.40, 0.55, 0.70, 0.80, 0.90, 1.0]
    shades = ['#EEF2FF','#E0E7FF','#C7D2FE','#A5B4FC','#4F46E5','#0F766E']
    for i, level in enumerate(levels):
        ax2.barh(0, thresholds[i+1]-thresholds[i], left=thresholds[i], height=0.32, color=shades[i], edgecolor='white')
        ax2.text((thresholds[i]+thresholds[i+1])/2, 0, level, ha='center', va='center', fontsize=9,
                 fontweight='bold', color=dark if i < 3 else 'white')
    ax2.axvline(x=result.score, color=red, linewidth=2.2); ax2.plot(result.score, 0, 'v', color=red, markersize=10)
    ax2.text(result.score, 0.24, f'{result.score_pct:.0f}%', ha='center', fontsize=9.5, fontweight='bold', color=red,
             bbox=dict(boxstyle='round,pad=0.25', facecolor='white', edgecolor=red))
    ax2.set_xlim(0, 1); ax2.set_ylim(-0.5, 0.55); ax2.set_yticks([])
    ax2.set_title('Position du score\nScore position', fontsize=10.5, color=dark)
    for s in ['left','top','right']: ax2.spines[s].set_visible(False)
    plt.tight_layout(); path = '/tmp/xai_plot.png'
    plt.savefig(path, dpi=160, bbox_inches='tight', facecolor='white'); plt.close()
    return path

def plot_history(score_history):
    if len(score_history) < 2:
        return None
    fig, ax = plt.subplots(figsize=(9, 3.2))
    fig.patch.set_facecolor('#ffffff')
    x = list(range(1, len(score_history)+1))
    y = [s*100 for s in score_history]
    ax.plot(x, y, color='#4F46E5', linewidth=2, marker='o', markersize=4,
            markerfacecolor='#C7D2FE', markeredgecolor='#4F46E5')
    ax.fill_between(x, y, color='#C7D2FE', alpha=0.2)
    ax.set_ylim(0, 100)
    ax.set_xlabel('Exercice / Exercise', fontsize=9.5, color='#1A2332')
    from matplotlib.ticker import MaxNLocator
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylabel('Résultat / Result (%)', fontsize=9.5, color='#1A2332')
    ax.set_title('Progression des résultats / Results over time', fontsize=11, fontweight='bold', color='#1A2332', pad=8)
    ax.tick_params(labelsize=8, colors='#1A2332')
    for s in ['top','right']: ax.spines[s].set_visible(False)
    for s in ['left','bottom']: ax.spines[s].set_color('#E2E5EA')
    ax.set_facecolor('#ffffff')
    plt.tight_layout()
    path = '/tmp/history_plot.png'
    plt.savefig(path, dpi=160, bbox_inches='tight', facecolor='white')
    plt.close()
    return path

# ---------------------------------------------------------------------
# Interface apprenant (v4.1) : résultat simple, validations, aide, mode expert.
# Les règles de décision des agents ne changent pas ; seuls la présentation et le
# contrôle de la saisie changent (exception : une traduction identique à la
# référence reçoit 100 %, voir MeaningAgent.evaluate).
# ---------------------------------------------------------------------
import html as _html
from evaluator_v2 import tokens as _tokens, _STOP

GOAL = 10   # objectif d'exercices par apprenant pendant la collecte
from hints_fr import hints_fr, HINTS_FR

# ---------------------------------------------------------------------
# Style : interface bilingue (français en premier, anglais en gris), compacte.
# ---------------------------------------------------------------------
CSS += f"""
.gradio-container {{ max-width: 1080px !important; --layout-gap: 12px !important; }}
.gradio-container .column {{ gap: 10px !important; }}
footer {{ display: none !important; }}
.en {{ color: {SUBINK}; font-weight: 400; font-style: italic; }}
.en-block {{ display:block; color: {SUBINK}; font-size: 0.88em; font-style: italic; font-weight: 400; margin-top: 1px; }}

/* En-tête */
#topbar {{ display:flex; align-items:center; justify-content:space-between; gap:12px; flex-wrap:wrap;
          padding: 6px 2px 10px 2px; border-bottom: 1px solid {RULE}; }}
#topbar .brand {{ display:flex; align-items:center; gap:12px; }}
#topbar .logo {{ width:40px; height:40px; border-radius:10px; background:{ACCENT}; color:white; display:flex;
                align-items:center; justify-content:center; font-weight:700; font-size:18px; }}
#topbar h1 {{ font-family:'Newsreader',serif; font-size:24px; font-weight:600; color:{INK}; margin:0; line-height:1.1; }}
#topbar .sub {{ font-size:12.5px; color:{SUBINK}; }}
.notice {{ font-size: 12.5px; color: {INK}; background: #EEF2FF; border: 1px solid #E0E7FF; border-radius: 10px;
          padding: 8px 12px; line-height: 1.45; }}

/* Cartes */
.sheet {{ background:{CARD}; border:1px solid {RULE}; border-radius:14px; padding:14px 18px !important;
         box-shadow: 0 1px 2px rgba(26,35,50,.04), 0 6px 16px rgba(26,35,50,.04); }}
.step {{ display:flex; align-items:center; gap:8px; font-size:12px; font-weight:700; letter-spacing:.6px;
        text-transform:uppercase; color:{ACCENT}; margin-bottom:2px; }}
.step .num {{ width:22px; height:22px; border-radius:50%; background:{ACCENT}; color:white; display:flex;
             align-items:center; justify-content:center; font-size:12px; letter-spacing:0; }}
.step .en {{ text-transform:none; letter-spacing:0; font-size:12px; }}

/* Profil et progression */
.profile {{ font-size:13.5px; color:{INK}; line-height:1.5; }}
.pbar {{ height:8px; background:#E2E8F0; border-radius:6px; overflow:hidden; margin:6px 0 2px 0; }}
.pbar > div {{ height:100%; background: linear-gradient(90deg, {ACCENT}, #818CF8); border-radius:6px; }}
.pbar-lbl {{ font-size:12px; color:{SUBINK}; }}
.progress-box {{ font-size:13.5px; color:{INK}; background:#F1F5F9; border-radius:10px; padding:8px 12px; line-height:1.45; }}
.level-chip {{ display:inline-block; padding:1px 9px; border-radius:20px; background:{LIGHT}; color:{ACCENT};
              font-weight:700; font-size:12.5px; }}

/* Exercice */
.ex-head {{ display:flex; align-items:center; gap:8px; flex-wrap:wrap; }}
.tag {{ display:inline-block; padding:2px 10px; border-radius:20px; font-size:12px; font-weight:600; }}
.tag-cat {{ background:#ECFEFF; color:#0E7490; }}
.tag-lvl {{ background:{LIGHT}; color:{ACCENT}; }}
.tag-n {{ background:#F1F5F9; color:{SUBINK}; }}
.ex-instr {{ font-size:15px; color:{INK}; margin:8px 0 2px 0; font-weight:600; }}
.ex-quote {{ font-size:17px; color:{INK}; background:#F8FAFC; border-left:4px solid {ACCENT}; border-radius:8px;
            padding:10px 14px; margin:6px 0; font-family:'Inter',sans-serif; }}
.ex-hint {{ font-size:13.5px; color:{INK}; background:#FFFBEB; border-radius:8px; padding:6px 10px; margin:6px 0 2px 0; }}
.howto {{ font-size:12.5px; color:{SUBINK}; margin-top:4px; }}
.placeholder {{ font-size:14px; color:{SUBINK}; padding:18px 4px; text-align:center; }}

/* Résultat */
.res {{ border-radius:12px; padding:12px 16px; border:1px solid transparent; }}
.res h3 {{ margin:0 0 6px 0; font-size:18px; display:flex; align-items:baseline; gap:8px; flex-wrap:wrap; }}
.res h3 .en {{ font-size:13px; }}
.res .big {{ font-size:14px; margin:3px 0; }}
.res .todo {{ margin-top:8px; font-size:14px; background:rgba(255,255,255,.6); border-radius:8px; padding:6px 10px; }}
.res-ok   {{ background:#ECFDF5; border-color:#A7F3D0; color:#065F46; }}
.res-part {{ background:#FFFBEB; border-color:#FDE68A; color:#92400E; }}
.res-bad  {{ background:#FEF2F2; border-color:#FECACA; color:#991B1B; }}
.res-unc  {{ background:#EFF6FF; border-color:#BFDBFE; color:#1E40AF; }}
.res-warn {{ background:#FFF7ED; border-color:#FED7AA; color:#9A3412; }}
.res-empty {{ background:#F8FAFC; border-color:{RULE}; color:{SUBINK}; }}
.fb h4 {{ margin:10px 0 2px 0; font-size:13.5px; color:{INK}; }}
.fb h4:first-child {{ margin-top:0; }}
.fb p {{ margin:0; font-size:14px; line-height:1.5; color:{INK}; }}
@media (max-width: 640px) {{
  .tab-wrapper button, button[role="tab"] {{ font-size: 12px !important; padding: 6px 6px !important; }}
  #topbar h1 {{ font-size: 20px; }}
}}
.sheet .html-container {{ padding: 0 !important; }}
.sheet .block {{ min-height: 0 !important; }}
.sheet.column {{ gap: 6px !important; }}
.fb .lang-note {{ font-size:12px; color:{SUBINK}; margin-top:10px; }}
"""

def esc(s):
    return _html.escape(str(s))

def bi(fr, en, block=False):
    """Texte bilingue : français, puis anglais en gris."""
    fr = re.sub(r' ([!?:;»])', r'&nbsp;\1', fr).replace('« ', '«&nbsp;')   # pas de « ! » seul en début de ligne
    if block:
        return f'{fr}<span class="en-block">{en}</span>'
    return f'{fr} <span class="en">· {en}</span>'

def step(n, fr, en):
    return f'<div class="step"><span class="num">{n}</span>{fr} <span class="en">· {en}</span></div>'

def card(kind, icon, title_fr, title_en, lines=(), todo=None):
    body = "".join(f'<div class="big">{l}</div>' for l in lines)
    if todo:
        body += f'<div class="todo">{todo}</div>'
    return (f'<div class="res res-{kind}"><h3>{icon} {esc(title_fr)} <span class="en">{esc(title_en)}</span></h3>'
            f'{body}</div>')

EMPTY_RESULT = card('empty', '📝', "Aucune réponse pour l'instant", "No answer yet",
                    [bi("Écrivez votre réponse puis cliquez sur « Valider ».",
                        "Write your answer, then click “Submit”.", block=True)])
EMPTY_FEEDBACK = ('<div class="placeholder">' +
                  bi("Les conseils du professeur apparaîtront ici.", "The teacher's advice will appear here.", True) +
                  '</div>')
EMPTY_EXERCISE = ('<div class="placeholder">' +
                  bi("Entrez un pseudonyme, choisissez un niveau, puis cliquez sur « Commencer ».",
                     "Enter a pseudonym, choose a level, then click “Start”.", True) + '</div>')

CAT = {'grammar': ('Grammaire', 'Grammar'), 'conjugation': ('Conjugaison', 'Verb forms'),
       'spelling': ('Orthographe', 'Spelling'), 'translation': ('Traduction', 'Translation'),
       'writing': ('Rédaction', 'Writing')}
TYPE_CHOICES_BI = [(f"{CAT.get(k, (l, l))[0]} / {CAT.get(k, (l, l))[1]}", k) for k, l in CATEGORY_LABELS.items()] + \
                  [('Automatique / Automatic', 'auto')]

# ---------------------------------------------------------------------
# Saisie : exercices à trous et validations
# ---------------------------------------------------------------------
def blanks_of(source):
    return source.count('___') if source else 0

def build_answer(answer, source, reference):
    """Exercices à trous : si l'apprenant n'écrit que le(s) mot(s) manquant(s), on les place
    dans la phrase pour que l'agent forme évalue la phrase complète."""
    a = answer.strip()
    k = blanks_of(source)
    if k == 0 or len(_tokens(a)) >= 0.5 * len(_tokens(reference)):
        return a, False
    a = a.strip().strip('"“”').rstrip('.').strip()
    if k == 1:
        parts = [a]
    else:
        parts = [p.strip() for p in re.split(r'[,;/]', a) if p.strip()]
        if len(parts) != k:
            parts = a.split()
        if len(parts) != k:
            return answer.strip(), False
    out = source
    for p in parts:
        out = re.sub(r'___(\s*\([^)]*\))?', lambda m, p=p: p, out, count=1)
    out = re.sub(r'\s+', ' ', out).strip()
    return out, True

def check_answer(answer, exercise):
    """Validation de la saisie (avant toute évaluation). Renvoie (fr, en) ou None."""
    a = (answer or '').strip()
    if not a:
        return ("Votre réponse est vide. Écrivez une réponse avant de valider.",
                "Your answer is empty. Write an answer before submitting.")
    if exercise.type in ('translation', 'writing'):
        content = [w for w in _tokens(a) if w not in _STOP]
        hintw = set(_tokens(' '.join(exercise.hints or [])))
        if content and set(content) <= hintw:
            return ("Vous avez recopié les mots utiles. Écrivez une phrase complète en anglais.",
                    "You copied the useful words. Write a complete sentence in English.")
        if exercise.type == 'translation' and len(_tokens(a)) < 0.5 * len(_tokens(exercise.reference)):
            return ("Votre traduction semble incomplète. Écrivez la phrase entière en anglais.",
                    "Your translation looks incomplete. Write the whole sentence in English.")
    return None

def howto(exercise, source):
    if exercise.type in ('grammar', 'conjugation', 'spelling'):
        if blanks_of(source):
            return bi("✍️ Écrivez seulement le ou les mots manquants (séparés par une virgule s'il y en a plusieurs), ou la phrase entière.",
                      "Write only the missing word(s), separated by a comma if there are several, or the whole sentence.", True)
        return bi("✍️ Recopiez la phrase entière en la corrigeant.", "Rewrite the whole sentence, correcting it.", True)
    if exercise.type == 'translation':
        return bi("✍️ Écrivez la traduction complète en anglais.", "Write the full translation in English.", True)
    return bi("✍️ Écrivez vos phrases en anglais.", "Write your sentences in English.", True)

def source_of(exercise):
    m = re.search(r'"([^"]+)"', exercise.instruction)
    return m.group(1) if m else None

def instruction_head(text):
    """Consigne sans la phrase entre guillemets (affichée à part)."""
    return re.sub(r'\s*"[^"]+"', '', text).strip().rstrip(':').strip()

# ---------------------------------------------------------------------
# Profil, progression, niveau
# ---------------------------------------------------------------------
CEFR_ORDER = ['A1', 'A2', 'B1', 'B2', 'C1', 'C2']

def profile_html(name, profile):
    n = profile.total_exercises
    pct = min(100, int(100 * n / GOAL))
    goal = (bi(f"{n} / {GOAL} exercices", f"{n} / {GOAL} exercises") if n < GOAL
            else bi(f"Objectif atteint ({n} exercices) 🎉", f"Goal reached ({n} exercises)"))
    return (f'<div class="profile">👤 <b>{esc(name)}</b> · {bi("niveau", "level")} '
            f'<span class="level-chip">{profile.current_cefr}</span> · {bi("moyenne", "average")} '
            f'<b>{profile.avg_score*100:.0f} %</b>'
            f'<div class="pbar"><div style="width:{pct}%"></div></div><div class="pbar-lbl">{goal}</div></div>')

def progress_text(name):
    """Message simple pour l'apprenant (le détail chiffré du Planner est dans le Mode expert)."""
    p = profiler.get(name)
    n = len(p.score_history)
    lvl = p.current_cefr
    i = CEFR_ORDER.index(lvl) if lvl in CEFR_ORDER else 2
    nxt = CEFR_ORDER[i + 1] if i < len(CEFR_ORDER) - 1 else None
    if n < profiler.MIN_SESSIONS:
        k = profiler.MIN_SESSIONS - n
        return bi(f"📊 Encore <b>{k} exercice(s)</b> avant que votre niveau puisse s'adapter à vos résultats.",
                  f"{k} more exercise(s) before your level can adapt to your results.", True)
    last = p.sessions[-1] if p.sessions else None
    before = getattr(last, 'cefr_level', None)
    if before and before != lvl and before in CEFR_ORDER:
        if CEFR_ORDER.index(lvl) > CEFR_ORDER.index(before):
            return bi(f"🎉 Bravo, votre niveau passe de <b>{before}</b> à <b>{lvl}</b> !",
                      f"Well done, your level moves from {before} to {lvl}!", True)
        return bi(f"📉 Votre niveau passe de <b>{before}</b> à <b>{lvl}</b> pour consolider les bases.",
                  f"Your level moves from {before} to {lvl} to strengthen the basics.", True)
    avg = float(np.mean(p.score_history[-5:]))
    if avg >= profiler.PROMOTE and nxt:
        return bi(f"🚀 Très bien ! Continuez ainsi : votre niveau peut passer en <b>{nxt}</b>.",
                  f"Very good! Keep going: your level can move up to {nxt}.", True)
    if avg < profiler.DEMOTE and i > 0:
        return bi("💪 Courage : relisez les conseils. Si vos résultats restent bas, le niveau sera abaissé.",
                  "Keep going: read the advice. If your results stay low, your level will go down.", True)
    if nxt:
        return bi(f"📊 Vous restez en <b>{lvl}</b>. Encore un effort pour passer en <b>{nxt}</b> !",
                  f"You stay at {lvl}. A little more effort to reach {nxt}!", True)
    return bi(f"📊 Vous êtes au niveau le plus élevé (<b>{lvl}</b>).", f"You are at the highest level ({lvl}).", True)

def planner_panel(name):
    return f'<div class="progress-box">{progress_text(name)}</div>'

LEVEL_INFO = "Après 3 exercices, le niveau est choisi automatiquement · After 3 exercises, the level is set automatically"

def level_update(name, effective):
    p = profiler.get(name)
    lock = "🔒 " if p.total_exercises >= profiler.MIN_SESSIONS else ""
    return gr.update(value=effective, info=lock + LEVEL_INFO)

# ---------------------------------------------------------------------
# Session : nouvel exercice
# ---------------------------------------------------------------------
def start_session(name, cefr, ex_type, session_state):
    session_state = dict(session_state) if session_state else {}
    last_given = session_state.get('last_given', {})
    if not (name or '').strip():
        return ("", gr.update(), gr.update(value=None, visible=False), "", agent_strip_html([]), session_state,
                gr.update(), card('warn', '⚠️', "Choisissez d'abord un pseudonyme", "Choose a pseudonym first",
                                  [bi("Entrez un pseudonyme (pas votre vrai nom), puis cliquez sur « Commencer ».",
                                      "Enter a pseudonym (not your real name), then click “Start”.", True)]),
                gr.update(), gr.update(), gr.update(), gr.update(), gr.update())
    name = name.strip()
    profile = profiler.get(name, cefr)
    effective_cefr = cefr if profile.total_exercises == 0 else (
        profile.current_cefr if profile.total_exercises >= profiler.MIN_SESSIONS else cefr)
    if ex_type == 'auto':
        available = [e['type'] for e in EXERCISES.get(effective_cefr, EXERCISES['B1'])]
        chosen_type = profiler.weak_exercise_type(name, list(set(available)))
    else:
        chosen_type = ex_type
    key = (name, effective_cefr, chosen_type)
    already_done = {s.exercise_id for s in profile.sessions if getattr(s, 'exercise_id', None)}
    exercise = teacher.get_exercise(effective_cefr, chosen_type, exclude_instruction=last_given.get(key),
                                    already_done=already_done) if teacher else None
    if not exercise:
        from teacher import Exercise
        exercise = Exercise('translation',
            'Traduisez: "Il est important de protéger l\'environnement."',
            'Translate into English: "Il est important de protéger l\'environnement."',
            'It is important to protect the environment.',
            effective_cefr, 'General', ['important','protect','environment'])
    last_given[key] = exercise.instruction
    session_state['last_given'] = last_given
    session_state['current_exercise'] = {'exercise': exercise, 'name': name, 'cefr': effective_cefr}

    n = profile.total_exercises + 1
    fr_cat, en_cat = CAT.get(exercise.type, (exercise.type, exercise.type))
    adapted = (f'<span class="tag tag-n">{bi("niveau adapté", "adapted level")}</span>'
               if effective_cefr != cefr else "")
    src = source_of(exercise)
    parts = [f'<div class="ex-head"><span class="tag tag-cat">{fr_cat} · {en_cat}</span>'
             f'<span class="tag tag-lvl">{effective_cefr}</span>'
             f'<span class="tag tag-n">{bi(f"Exercice {n}", f"Exercise {n}")}</span>{adapted}</div>',
             f'<div class="ex-instr">{bi(esc(instruction_head(exercise.instruction)), esc(instruction_head(exercise.instruction_en)), True)}</div>']
    if src:
        tail = re.search(r'"[^"]+"\s*(\([^)]*\))', exercise.instruction)
        extra = f' <span class="en">{esc(tail.group(1))}</span>' if tail else ''
        parts.append(f'<div class="ex-quote">{esc(src)}{extra}</div>')
    if exercise.hints:
        txt, vocab = hints_fr(exercise.hints)
        if vocab:
            parts.append(f'<div class="ex-hint">💡 {bi("Mots utiles", "Useful words")} : <b>{esc(txt)}</b></div>')
        else:
            parts.append(f'<div class="ex-hint">💡 {bi("Indice", "Hint")} : '
                         f'{bi(esc(txt), esc(", ".join(exercise.hints)))}</div>')
    parts.append(f'<div class="howto">{howto(exercise, src)}</div>')
    return (profile_html(name, profile), "\n".join(parts), gr.update(value=None, visible=False),
            planner_panel(name), agent_strip_html(['planner']), session_state,
            gr.update(value="", interactive=True), EMPTY_RESULT, EMPTY_FEEDBACK, "",
            gr.update(visible=True), gr.update(visible=False), level_update(name, effective_cefr))

# ---------------------------------------------------------------------
# Évaluation d'une réponse
# ---------------------------------------------------------------------
def feedback_html(fb):
    parts = [("✏️", "Correction", "Correction", fb.correction),
             ("📘", "Explication", "Explanation", fb.explanation),
             ("🎯", "Conseil", "Tip", fb.improvement),
             ("🌟", "Encouragement", "Encouragement", fb.encouragement),
             ("➡️", "À travailler ensuite", "Next focus", fb.next_focus)]
    def md(v):   # le Teacher écrit parfois *mot* ou **mot** : on l'affiche en italique / gras
        v = esc(v)
        v = re.sub(r'\*\*([^*]+)\*\*', r'<b>\1</b>', v)
        return re.sub(r'\*([^*]+)\*', r'<i>\1</i>', v)
    body = "".join(f"<h4>{i} {fr} <span class='en'>· {en}</span></h4><p>{md(v)}</p>" for i, fr, en, v in parts if v)
    body += "<div class='lang-note'>Conseils rédigés en français · Advice written in French</div>"
    return f'<div class="fb">{body}</div>'

def fmt_err(w, c):
    if w == '___':
        return f"{bi('dans le trou', 'in the blank')} : « {esc(c)} »"
    if w == '…':
        return f"{bi('mot manquant', 'missing word')} : « {esc(c)} »"
    if c == '(supprimer)':
        return f"{bi('supprimer', 'remove')} « {esc(w)} »"
    return f"« {esc(w)} » → « {esc(c)} »"

def evaluate_answer(learner_answer, session_state):
    session_state = dict(session_state) if session_state else {}
    current = session_state.get('current_exercise')
    nochange = (gr.update(),) * 6   # feedback, expert, xai, profile, planner, strip
    keep = (gr.update(), gr.update(), gr.update(), gr.update())
    if not current:
        return ((card('warn', '⚠️', "Commencez d'abord une session", "Start a session first",
                      [bi("Entrez un pseudonyme et cliquez sur « Commencer ».",
                          "Enter a pseudonym and click “Start”.", True)]),) + nochange + (session_state,) + keep)
    exercise, name, cefr = current['exercise'], current['name'], current['cefr']
    msg = check_answer(learner_answer, exercise)
    if msg:
        return ((card('warn', '⚠️', "Réponse non validée", "Answer not accepted", [bi(*msg, block=True)]),)
                + nochange + (session_state,) + keep)

    source_sentence = source_of(exercise)
    strict = exercise.type in ('grammar', 'conjugation', 'spelling')
    answer, rebuilt = build_answer(learner_answer, source_sentence, exercise.reference) if strict \
        else (learner_answer.strip(), False)
    if strict and len(_tokens(answer)) < 0.5 * len(_tokens(exercise.reference)):
        # Réponse trop courte : on ne la soumet pas aux agents, l'apprenant peut la compléter.
        tip = (("Écrivez seulement le ou les mots manquants (séparés par une virgule), ou la phrase entière.",
                "Write only the missing word(s), separated by a comma, or the whole sentence.")
               if blanks_of(source_sentence) else
               ("Recopiez la phrase entière en la corrigeant.", "Rewrite the whole sentence, correcting it."))
        return ((card('warn', '⚠️', "Réponse trop courte", "Answer too short", [bi(*tip, block=True)]),)
                + nochange + (session_state,) + keep)

    ctx = {'name': name, 'cefr': cefr, 'exercise_type': exercise.type, 'exercise': exercise,
           'meta': dict(exercise_id=exercise.instruction_en, source_sentence=source_sentence,
                        reference=exercise.reference, evaluator_version=EVALUATOR_VERSION,
                        raw_answer=learner_answer.strip())}
    # L'interface soumet seulement la réponse ; les agents attribuent la tâche, l'évaluent
    # et agissent sur le verdict par le bus de messages (voir agents.py).
    result, status, ep = society.submit(exercise.type, exercise.reference, answer, source_sentence, ctx)
    trace = ep.trace()
    session_state.pop('current_exercise', None)   # une seule réponse par exercice
    profile = ep.results.get('profile') or profiler.get(name)
    lock = (gr.update(interactive=False), gr.update(visible=False), gr.update(visible=True),
            level_update(name, profile.current_cefr))
    shown = bi(f"Votre phrase : « {esc(answer)} »", "Your sentence") if rebuilt else None

    # ----- Mode expert (détails techniques) -----
    agent_line = ("Agent forme / form agent (vérification des erreurs de l'exercice)" if result.agent == 'form'
                  else "Agent sens / meaning agent (encodeur MiniLM + tête de projection KAN)")
    if status == 'uncertain':
        agent_line += " · verdict incertain / uncertain verdict : l'agent juge n'est pas d'accord ; transmis à l'enseignant"
    elif result.details.get('judge_label'):
        agent_line += " · confirmé par l'agent juge / confirmed by the judge agent"
    elif result.details.get('judge_refused'):
        agent_line += " · agent juge indisponible / judge agent unavailable"
    pl = profiler.planner_status(profile)
    expert = (f"**Agents :** {agent_line}  \n**Verdict :** {result.label} · score {result.score_pct:.0f} %"
              + (f" · similarité de sens / meaning similarity {result.raw_score*100:.0f} %" if result.raw_score is not None else "")
              + f"  \n**Détail / Detail :** {result.xai_explanation}"
              + f"  \n**Planner :** {pl['message']}")
    if rebuilt:
        expert += f"  \n**Réponse saisie / Typed answer :** « {learner_answer.strip()} » → « {answer} »"
    xai = gr.update(value=plot_xai(result), visible=True)

    # ----- Résultat simple -----
    if result.label == 'incomplete':
        res = card('warn', '⚠️', "Réponse incomplète", "Incomplete answer",
                   [bi("Cette réponse n'est pas notée et ne change pas votre niveau.",
                       "This answer is not scored and does not change your level.", True),
                    bi(f"Phrase attendue : « {esc(exercise.reference)} »", "Expected sentence")])
        return ((res, EMPTY_FEEDBACK, expert, xai, profile_html(name, profile),
                 planner_panel(name), agent_strip_html(acting_agents(trace)), session_state) + lock)

    d = result.details
    remaining = d.get('remaining') or []
    new_err = d.get('new_errors', 0)
    site_left = remaining[:len(remaining) - new_err]
    added = remaining[len(remaining) - new_err:] if new_err else []
    todo_parts = []
    if site_left:
        todo_parts.append(f"<b>{bi('À corriger', 'To fix')}</b> : " + " ; ".join(fmt_err(w, c) for w, c in site_left[:3]))
    if added:
        todo_parts.append(f"<b>{bi('Nouvelle erreur', 'New error')}</b> : " + " ; ".join(fmt_err(w, c) for w, c in added))
    todo = "<br>".join(todo_parts) or None
    lines = [shown] if shown else []
    if status == 'uncertain':
        kind, icon, tfr, ten = 'unc', '🔎', "À vérifier par l'enseignant", "To be checked by a teacher"
        lines.append(bi("Les agents ne sont pas d'accord sur cette réponse. Un enseignant la vérifiera ; "
                        "elle ne change pas votre niveau.",
                        "The agents disagree on this answer. A teacher will check it; it does not change your level.", True))
    elif result.label == 'off_task':
        kind, icon, tfr, ten = 'bad', '❌', "Réponse sans rapport avec l'exercice", "Answer unrelated to the exercise"
    elif result.agent == 'form':
        kind, icon, tfr, ten = {'fully_corrected': ('ok', '✅', "Bravo, réponse correcte !", "Well done, correct answer!"),
                                'partially_corrected': ('part', '🟡', "Presque ! Réponse en partie corrigée", "Almost! Partly corrected"),
                                'uncorrected': ('bad', '❌', "Réponse à revoir", "Answer to review")}.get(
                                    result.label, ('part', '🟡', LABEL_FR.get(result.label, result.label), result.label))
    else:
        s = result.score
        kind, icon, tfr, ten = (('ok', '✅', "Très bonne réponse", "Very good answer") if s >= 0.75 else
                                ('part', '🟡', "Réponse correcte, à améliorer", "Correct, can be improved") if s >= 0.55 else
                                ('bad', '❌', "Réponse à revoir", "Answer to review"))
    if result.agent == 'form' and result.label != 'off_task':
        n_sites = max(d.get('n_sites') or 1, 1)
        n_fixed = d.get('n_fixed', len(d.get('fixed', [])))
        extra_fr = " (mais une nouvelle erreur)" if new_err else ""
        extra_en = " (but one new error)" if new_err else ""
        lines.append(bi(f"Erreurs de l'exercice corrigées : <b>{n_fixed} sur {n_sites}</b>{extra_fr}",
                        f"Errors corrected: {n_fixed} of {n_sites}{extra_en}"))
    elif result.agent == 'meaning':
        if exercise.type == 'translation':
            lines.append(bi(f"Qualité de la traduction : <b>{result.score_pct:.0f} %</b>", "Translation quality"))
        else:
            lines.append(bi(f"Qualité de la réponse : <b>{result.score_pct:.0f} %</b>", "Answer quality"))
    lines.append(bi(f"Votre niveau : <b>{profile.current_cefr}</b>", "Your level"))
    res = card(kind, icon, tfr, ten, lines, todo)

    feedback = ep.results.get('feedback')
    fb = feedback_html(feedback) if feedback is not None else f'<div class="fb"><p>{esc(result.feedback)}</p></div>'
    return ((res, fb, expert, xai, profile_html(name, profile), planner_panel(name),
             agent_strip_html(acting_agents(trace)), session_state) + lock)

# ---------------------------------------------------------------------
# Historique
# ---------------------------------------------------------------------
def show_report(name):
    hidden = gr.update(value=None, visible=False)
    if not (name or '').strip():
        return bi("Entrez votre pseudonyme d'abord.", "Enter your pseudonym first."), "", hidden, agent_strip_html([])
    p = profiler.get(name.strip())
    r = profiler.report(name.strip())
    if 'message' in r:
        return bi("Aucun exercice enregistré pour ce pseudonyme.", "No exercise recorded for this pseudonym."), "", hidden, agent_strip_html([])
    trend_en = {'en hausse ↗': 'improving ↗', 'en baisse ↘': 'declining ↘', 'stable →': 'stable →'}.get(r['progression'], '')
    md = (
        f"👤 **{esc(r['name'])}** · niveau actuel / current level **{r['cefr']}**\n\n"
        f"| Indicateur / Indicator | Valeur / Value |\n|---|---|\n"
        f"| Exercices / Exercises | {r['total']} |\n"
        f"| Moyenne / Average | {r['avg']} |\n"
        f"| Meilleur résultat / Best result | {r['best']} |\n"
        f"| Tendance / Trend | {r['progression']} · {trend_en} |\n\n"
        f"Derniers résultats / Latest results : {' · '.join(r['recent'])}"
    )
    rep = reporter.generate_report(p)
    narrative = f"**{rep.trend_summary}**"
    if rep.strength != "—":
        narrative += (f"\n\n{rep.strength}  \n{rep.weakness}\n\n{rep.stability_note}"
                      f"\n\n**Recommandation / Recommendation :** {rep.recommendation}")
    else:
        narrative += f"\n\n{rep.recommendation}"
    narrative += "\n\n<span class='en'>Analyse rédigée en français · Analysis written in French</span>"
    queue = review_queue(p)
    if queue:
        narrative += (f"\n\n🔎 **Réponses en attente de vérification par l'enseignant / "
                      f"Answers awaiting teacher review** : {len(queue)}")
    path = plot_history(p.score_history)
    return md, narrative, gr.update(value=path, visible=path is not None), agent_strip_html(['reporter'])

# ---------------------------------------------------------------------
# Aide
# ---------------------------------------------------------------------
HELP_FR = """
### À qui s'adresse l'application ?
Aux apprenants francophones d'anglais, adolescents et adultes, du niveau débutant (A1) au niveau avancé (C2).

### 1. Commencer
1. Entrez un **pseudonyme** (pas votre vrai nom). Gardez le même pseudonyme à chaque visite.
2. Choisissez votre **niveau** (A1 à C2) et une **catégorie** d'exercice.
   Le niveau choisi compte pour les **3 premiers exercices** ; ensuite, il s'adapte automatiquement à vos résultats.
3. Cliquez sur **▶ Commencer**.

### 2. Répondre
- **Exercices à trous** : écrivez seulement le mot manquant (ou la phrase entière). S'il y a plusieurs trous,
  séparez les mots par une virgule : `an, the`.
- **Phrases à corriger** : recopiez la phrase entière en la corrigeant.
- **Traductions** : écrivez la phrase complète en anglais. Les mots utiles aident, mais ne suffisent pas.
- Appuyez sur **Entrée** ou cliquez sur **Valider**. Une réponse validée ne peut plus être modifiée.
- Cliquez sur **Exercice suivant →** pour continuer. Objectif : **10 exercices**.

### 3. Comprendre le résultat
**Exercices de correction** (grammaire, conjugaison, orthographe) : le système compte les erreurs de l'exercice
que vous avez corrigées, par exemple « Erreurs de l'exercice corrigées : 2 sur 3 ».

| Résultat | Signification |
|---|---|
| ✅ Bravo, réponse correcte | Toutes les erreurs de l'exercice sont corrigées. |
| 🟡 Presque | Une partie des erreurs est corrigée, ou une nouvelle erreur a été ajoutée. |
| ❌ Réponse à revoir | Aucune erreur de l'exercice n'est corrigée. |
| 🔎 À vérifier par l'enseignant | Les agents ne sont pas d'accord ; un enseignant vérifiera. Votre niveau ne change pas. |
| ⚠️ Réponse non validée | Réponse vide, trop courte ou recopiée des mots utiles : elle n'est pas notée, vous pouvez la corriger. |

**Traductions** : le système mesure à quel point le sens de votre phrase est proche de la traduction attendue
(« Qualité de la traduction : 85 % »). ✅ à partir de 75 %, 🟡 entre 55 et 75 %, ❌ en dessous.

**Limite à connaître** : le système compare votre réponse à une correction attendue. Une autre formulation,
correcte elle aussi, peut parfois être comptée comme fausse. Les conseils du professeur l'indiquent alors souvent.

**Votre niveau** : après 3 exercices, il monte si la moyenne de vos 5 derniers résultats dépasse 80 %, et il
descend si elle est sous 50 %.

### 4. Mode expert
Le menu **🔬 Mode expert** montre les détails techniques (agents qui ont participé, verdict, analyse).
Il n'est pas nécessaire pour utiliser l'application.

### Vos données
Vos réponses sont enregistrées sous votre pseudonyme et utilisées de façon anonyme pour une étude doctorale.
La participation est volontaire ; vous pouvez arrêter à tout moment.
"""

HELP_EN = """
### Who is it for?
French-speaking learners of English, teenagers and adults, from beginner (A1) to advanced (C2) level.

### 1. Start
1. Enter a **pseudonym** (not your real name). Use the same pseudonym at each visit.
2. Choose your **level** (A1 to C2) and an exercise **category**.
   The level you choose applies to the **first 3 exercises**; after that, it adapts to your results.
3. Click **▶ Start**.

### 2. Answer
- **Fill-in-the-blank exercises**: write only the missing word (or the whole sentence). If there are several
  blanks, separate the words with a comma: `an, the`.
- **Sentences to correct**: rewrite the whole sentence, correcting it.
- **Translations**: write the full sentence in English. The useful words help but are not enough.
- Press **Enter** or click **Submit**. A submitted answer cannot be changed.
- Click **Next exercise →** to continue. Goal: **10 exercises**.

### 3. Understanding the result
**Correction exercises** (grammar, verb forms, spelling): the system counts how many of the exercise's errors
you corrected, e.g. “Errors corrected: 2 of 3”.

| Result | Meaning |
|---|---|
| ✅ Well done | All the errors of the exercise are corrected. |
| 🟡 Almost | Some errors are corrected, or a new error was added. |
| ❌ Answer to review | None of the exercise's errors is corrected. |
| 🔎 To be checked by a teacher | The agents disagree; a teacher will check it. Your level does not change. |
| ⚠️ Answer not accepted | Empty, too short or copied from the useful words: not scored, you can fix it. |

**Translations**: the system measures how close the meaning of your sentence is to the expected translation
(“Translation quality: 85 %”). ✅ from 75 %, 🟡 between 55 and 75 %, ❌ below.

**Known limitation**: the system compares your answer with one expected correction. Another correct wording may
sometimes be counted as wrong. The teacher's advice often says so.

**Your level**: after 3 exercises, it goes up if the average of your last 5 results is above 80 %, and down if
it is below 50 %.

### 4. Expert mode
The **🔬 Expert mode** menu shows technical details (agents involved, verdict, analysis). You do not need it to
use the application.

### Your data
Your answers are stored under your pseudonym and used anonymously for a doctoral study. Participation is
voluntary; you can stop at any time. The teacher's advice is written in French.
"""

# ---------------------------------------------------------------------
# Mise en page
# ---------------------------------------------------------------------
SCROLL_JS = "() => { const e = document.getElementById('result-anchor'); if (e && window.innerWidth < 900) e.scrollIntoView({behavior: 'smooth', block: 'start'}); }"

with gr.Blocks(theme=theme, css=CSS, title="Adaptive English Practice") as app:
    gr.HTML(f"""
    <div id="topbar">
      <div class="brand"><div class="logo">EN</div>
        <div><h1>Adaptive English Practice</h1>
        <div class="sub">Pratique de l'anglais avec des agents intelligents · English practice with intelligent agents</div></div>
      </div>
    </div>""")
    gr.HTML('<div class="notice">ℹ️ <b>Étude doctorale :</b> vos réponses sont enregistrées sous le <b>pseudonyme</b> '
            'que vous choisissez et utilisées de façon anonyme pour évaluer le système. <b>N\'écrivez pas votre vrai nom</b> '
            'ni aucune information personnelle. Participation volontaire ; vous pouvez arrêter à tout moment.'
            '<span class="en-block">Doctoral study: your answers are stored under the pseudonym you choose and used '
            'anonymously to evaluate the system. Do not enter your real name or any personal information. '
            'Participation is voluntary; you can stop at any time.</span></div>')
    session_state = gr.State({})

    with gr.Tabs():
        with gr.Tab("🎯 Pratique · Practice"):
            with gr.Row(equal_height=False):
                with gr.Column(scale=1, min_width=280, elem_classes="sheet"):
                    gr.HTML(step(1, "Vous", "You"))
                    name_input = gr.Textbox(label="Pseudonyme / Pseudonym", placeholder="ex. / e.g. lune42",
                                            max_lines=1)
                    cefr_input = gr.Dropdown(['A1','A2','B1','B2','C1','C2'], value='B1',
                                             label="Niveau / Level", info=LEVEL_INFO)
                    type_input = gr.Dropdown(TYPE_CHOICES_BI, value='grammar',
                                             label="Catégorie / Category")
                    btn_start = gr.Button("▶ Commencer / Start", variant="primary")
                    profile_md = gr.HTML("")
                    planner_md = gr.HTML("")
                with gr.Column(scale=2, elem_classes="sheet"):
                    gr.HTML(step(2, "Exercice", "Exercise"))
                    exercise_md = gr.HTML(EMPTY_EXERCISE)
                    answer_box = gr.Textbox(label="Votre réponse / Your answer", lines=1, max_lines=4,
                                            placeholder="Écrivez ici puis appuyez sur Entrée · Type here and press Enter")
                    btn_eval = gr.Button("✓ Valider / Submit", variant="primary")
                    btn_next = gr.Button("Exercice suivant / Next exercise →", variant="primary", visible=False)
            with gr.Row(equal_height=False):
                with gr.Column(scale=1, min_width=280, elem_classes="sheet"):
                    gr.HTML('<div id="result-anchor"></div>' + step(3, "Résultat", "Result"))
                    result_html = gr.HTML(EMPTY_RESULT)
                with gr.Column(scale=1, min_width=280, elem_classes="sheet"):
                    gr.HTML(step(4, "Conseils du professeur", "Teacher's advice"))
                    feedback_html_box = gr.HTML(EMPTY_FEEDBACK)
            with gr.Accordion("🔬 Mode expert / Expert mode (détails techniques / technical details)", open=False):
                agent_strip = gr.HTML(agent_strip_html([]))
                expert_md = gr.Markdown("")
                xai_plot = gr.Image(show_label=False, type="filepath", visible=False)

        with gr.Tab("📈 Suivi · Progress"):
            with gr.Column(elem_classes="sheet"):
                hist_name = gr.Textbox(label="Pseudonyme / Pseudonym", max_lines=1)
                btn_report = gr.Button("Afficher mon historique / Show my history", variant="primary")
                report_md = gr.Markdown("")
                history_plot = gr.Image(show_label=False, type="filepath", visible=False)
                reporter_md = gr.Markdown("")

        with gr.Tab("❓ Aide · Help"):
            with gr.Column(elem_classes="sheet"):
                with gr.Tabs():
                    with gr.Tab("Français"):
                        gr.Markdown(HELP_FR)
                    with gr.Tab("English"):
                        gr.Markdown(HELP_EN)

    def on(evt, fn, inputs, outputs, js_after=None):
        """Événement sans API publique (les clients externes ne peuvent pas l'appeler)."""
        try:
            dep = evt(fn=fn, inputs=inputs, outputs=outputs, api_visibility="private")
        except TypeError:   # versions de Gradio plus anciennes
            dep = evt(fn=fn, inputs=inputs, outputs=outputs, show_api=False)
        if js_after:
            try:
                dep.then(fn=None, js=js_after)
            except Exception:
                pass
        return dep

    start_outputs = [profile_md, exercise_md, xai_plot, planner_md, agent_strip, session_state,
                     answer_box, result_html, feedback_html_box, expert_md, btn_eval, btn_next, cefr_input]
    eval_outputs = [result_html, feedback_html_box, expert_md, xai_plot, profile_md, planner_md,
                    agent_strip, session_state, answer_box, btn_eval, btn_next, cefr_input]
    on(btn_start.click, start_session, [name_input, cefr_input, type_input, session_state], start_outputs)
    on(name_input.submit, start_session, [name_input, cefr_input, type_input, session_state], start_outputs)
    on(btn_next.click, start_session, [name_input, cefr_input, type_input, session_state], start_outputs)
    on(btn_eval.click, evaluate_answer, [answer_box, session_state], eval_outputs, js_after=SCROLL_JS)
    on(answer_box.submit, evaluate_answer, [answer_box, session_state], eval_outputs, js_after=SCROLL_JS)
    on(btn_report.click, show_report, [hist_name], [report_md, reporter_md, history_plot, agent_strip])
    on(hist_name.submit, show_report, [hist_name], [report_md, reporter_md, history_plot, agent_strip])

if __name__ == '__main__':
    kw = dict(server_name='0.0.0.0', server_port=int(os.environ.get('PORT', 7860)), pwa=True)
    try:
        app.launch(footer_links=[], **kw)     # pas de liens « API » ni « Runs » pour les apprenants
    except TypeError:
        app.launch(show_api=False, **kw)
