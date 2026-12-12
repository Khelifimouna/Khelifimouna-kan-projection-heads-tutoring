# ============================================================
# REPORTER — Learner analytics and pedagogical recommendations
#
# Fourth agent in the architecture. Unlike the Teacher (which calls
# Gemini per-exercise), the Reporter is a deterministic, rule-based
# component: it reasons over the Planner's stored history to produce
# a narrative summary. This keeps the reporting layer fully
# explainable and free of any additional external API dependency.
# ============================================================
from dataclasses import dataclass
from typing import List, Dict
import numpy as np

CATEGORY_LABELS_FR = {
    'translation': 'traduction',
    'grammar': 'grammaire',
    'conjugation': 'conjugaison',
    'spelling': 'orthographe',
    'writing': 'expression écrite',
}

@dataclass
class Report:
    trend_summary: str
    strength: str
    weakness: str
    recommendation: str
    stability_note: str


class ReporterAgent:
    STRONG = 0.75
    WEAK = 0.45

    def generate_report(self, profile) -> Report:
        sessions = profile.sessions
        history = profile.score_history

        if len(history) < 3:
            return Report(
                trend_summary="Pas encore assez d'exercices pour une analyse (au moins 3).",
                strength="—", weakness="—",
                recommendation="Poursuivez quelques exercices pour permettre une première analyse.",
                stability_note="—"
            )

        # --- trend: compare first half vs second half of the history ---
        mid = len(history) // 2
        first_half_avg = float(np.mean(history[:mid])) if mid > 0 else history[0]
        second_half_avg = float(np.mean(history[mid:]))
        delta = second_half_avg - first_half_avg

        if delta > 0.05:
            trend_summary = f"Progression nette : la moyenne récente ({second_half_avg*100:.0f}%) dépasse la moyenne initiale ({first_half_avg*100:.0f}%) de {delta*100:.0f} points."
        elif delta < -0.05:
            trend_summary = f"Recul observé : la moyenne récente ({second_half_avg*100:.0f}%) est inférieure à la moyenne initiale ({first_half_avg*100:.0f}%) de {abs(delta)*100:.0f} points."
        else:
            trend_summary = f"Performance stable autour de {second_half_avg*100:.0f}% sur l'ensemble des sessions."

        # --- stability: variance of recent scores ---
        recent = history[-5:]
        std = float(np.std(recent)) if len(recent) >= 2 else 0.0
        if std < 0.08:
            stability_note = "Résultats homogènes d'une session à l'autre — bonne régularité."
        elif std < 0.18:
            stability_note = "Quelques variations d'une session à l'autre, dans une fourchette normale."
        else:
            stability_note = "Résultats irréguliers — les scores varient fortement selon les exercices, ce qui peut indiquer une maîtrise inégale selon le type d'exercice."

        # --- per-category breakdown from session history ---
        by_type: Dict[str, List[float]] = {}
        for s in sessions:
            if getattr(s, 'label', None) == 'incomplete':
                continue
            by_type.setdefault(s.exercise_type, []).append(s.score)
        category_avg = {t: float(np.mean(v)) for t, v in by_type.items() if len(v) >= 1}

        if category_avg:
            best_type = max(category_avg, key=category_avg.get)
            worst_type = min(category_avg, key=category_avg.get)
            best_label = CATEGORY_LABELS_FR.get(best_type, best_type)
            worst_label = CATEGORY_LABELS_FR.get(worst_type, worst_type)
            strength = f"Point fort : {best_label} ({category_avg[best_type]*100:.0f}% de moyenne)."
            if worst_type != best_type:
                weakness = f"Point à travailler : {worst_label} ({category_avg[worst_type]*100:.0f}% de moyenne)."
            else:
                weakness = "Pas assez de diversité d'exercices pour isoler un point faible distinct."
        else:
            strength = weakness = "Données insuffisantes par catégorie."

        # --- recommendation ---
        if category_avg and category_avg.get(worst_type, 1.0) < self.WEAK:
            recommendation = f"Concentrez les prochaines sessions sur des exercices de {worst_label} : la moyenne y est nettement en dessous du reste ({category_avg[worst_type]*100:.0f}%)."
        elif delta < -0.05 and second_half_avg < 0.5:
            recommendation = "Revenez temporairement sur des exercices de niveau inférieur pour consolider les bases avant de reprendre la progression."
        elif delta < -0.05:
            recommendation = "Vos derniers résultats sont un peu moins bons : relisez les conseils du professeur et continuez à vous entraîner à ce niveau."
        elif second_half_avg >= self.STRONG:
            recommendation = "Le niveau actuel est bien maîtrisé ; envisagez de passer au niveau CEFR supérieur si ce n'est pas déjà fait automatiquement."
        else:
            recommendation = "Poursuivez un entraînement régulier et varié entre les catégories d'exercices."

        # --- v2 : erreurs persistantes repérées par l'agent forme ---
        persistent = {}
        for s in sessions[-20:]:
            for item in (getattr(s, 'remaining_errors', None) or []):
                try:
                    wrong, right = item
                except (TypeError, ValueError):
                    continue
                if wrong in ('…', '___'):
                    continue
                key = f"« {wrong} » → « {right} »"
                persistent[key] = persistent.get(key, 0) + 1
        recurring = [k for k, n in sorted(persistent.items(), key=lambda kv: -kv[1]) if n >= 2]
        if recurring:
            recommendation += " Erreurs récurrentes à revoir : " + "; ".join(recurring[:3]) + "."

        return Report(trend_summary=trend_summary, strength=strength,
                       weakness=weakness, recommendation=recommendation,
                       stability_note=stability_note)


def review_queue(profile):
    """Answers whose verdict the form agent declared uncertain (form and judge agents
    disagreed). They do not change the learner's level and are listed for a teacher."""
    out = []
    for s in profile.sessions:
        if getattr(s, 'status', None) == 'uncertain':
            out.append({'when': s.timestamp[:16].replace('T', ' '), 'answer': s.learner_answer,
                        'reference': s.reference, 'form_label': s.label, 'judge_label': getattr(s, 'judge_label', None)})
    return out
