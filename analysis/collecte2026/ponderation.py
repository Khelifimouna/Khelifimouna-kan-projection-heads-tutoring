"""Score pondéré par type d'erreur (analyse hors ligne, collecte de décembre 2026).

Le score de l'agent forme compte chaque erreur de l'exercice de la même façon. Ce script recalcule,
à partir des réponses enregistrées, un score où chaque erreur pèse selon sa classe :
  structure (mot manquant, en trop, mauvais mot, ordre)   poids 1.0
  forme     (pluriel, accord, temps / forme du verbe)      poids 0.75
  orthographe (faute de lettres dans un mot)               poids 0.5
Les erreurs ajoutées par l'apprenant hors des erreurs de l'exercice comptent avec le même barème.
Les poids et les règles de classement sont fixés avant l'examen des annotations (plan d'analyse).
Ce score n'est pas utilisé par l'application : il sert seulement à l'analyse.

Usage : python -I ponderation.py profiles.json sortie.csv [classement_corrige.csv]
"""
import csv, difflib, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'app'))
from evaluator_v2 import FormAgent, tokens

WEIGHTS = {'structure': 1.0, 'forme': 0.75, 'orthographe': 0.5}
IRREG = {frozenset(p) for p in [
    ('is', 'are'), ('am', 'are'), ('is', 'am'), ('was', 'were'), ('have', 'has'), ('has', 'had'), ('have', 'had'),
    ('do', 'does'), ('do', 'did'), ('does', 'did'), ('go', 'went'), ('go', 'gone'), ('went', 'gone'), ('know', 'known'),
    ('knew', 'known'), ('knew', 'know'), ('child', 'children'), ('childs', 'children'), ('make', 'made'), ('buy', 'bought'),
    ('leave', 'left'), ('tell', 'told'), ('speak', 'spoke'), ('take', 'took'), ('see', 'saw'), ('give', 'gave'),
    ('lose', 'lost'), ('come', 'came'), ('be', 'been'), ('be', 'were'), ('be', 'was'), ('be', 'is'), ('be', 'are')]}
SUF = ('s', 'es', 'ed', 'd', 'ing', 'er', 'est', 'ies', 'ied', 'n', 'en')

def _morph(a, b):
    if frozenset((a, b)) in IRREG:
        return True
    for x, y in ((a, b), (b, a)):
        for s in SUF:
            if y == x + s or (x.endswith(('e', 'y')) and y == x[:-1] + s) or (len(x) > 3 and y == x + x[-1] + s):
                return True
    return False

def classify(category, wrong, right):
    """Classe d'une erreur : 'structure', 'forme' ou 'orthographe'."""
    w = [t for t in wrong.split() if t not in ('___', '…')]
    r = [] if right == '(supprimer)' else right.split()
    if category == 'spelling':
        return 'orthographe'
    if category == 'conjugation' and r and (not w or len(w) <= 2):
        return 'forme'          # trou ou verbe à conjuguer : forme / temps du verbe
    if len(w) == 1 and len(r) == 1:
        if _morph(w[0], r[0]):
            return 'forme'
        if difflib.SequenceMatcher(None, w[0], r[0]).ratio() >= 0.75:
            return 'orthographe'
    return 'structure'

def weighted(category, source, reference, answer, override=None):
    """(score pondéré, détail) pour une réponse ; override : {(source, erreur, attendu): classe}."""
    F = FormAgent()
    res = F.evaluate(answer, reference, source)
    if res.label in ('incomplete', 'off_task'):
        return None, res.label
    s, r = tokens(source), tokens(reference)
    fixed = res.details.get('fixed') or []
    rem = res.details.get('remaining') or []
    n_new = res.details.get('new_errors', 0)
    sites, added = rem[:len(rem) - n_new], rem[len(rem) - n_new:] if n_new else []
    def w(err, right, cat=category):
        c = (override or {}).get((source, err, right)) or classify(cat, err, right)
        return WEIGHTS[c], c
    tot = got = 0.0; parts = []
    if res.label == 'fully_corrected' and not fixed:    # réponse identique à la référence
        return 1.0, 'identique'
    for err, right in fixed:
        x, c = w(err, right); tot += x; got += x; parts.append(f'+{c}')
    for err, right in sites:
        x, c = w(err, right); tot += x; parts.append(f'-{c}')
    for err, right in added:                              # erreurs ajoutées par l'apprenant
        x, c = w(err, right, 'grammar'); tot += x; parts.append(f'-ajout:{c}')
    return (got / tot if tot else 1.0), ' '.join(parts)

if __name__ == '__main__':
    import json
    data = json.load(open(sys.argv[1]))
    data = data.get('profiles', data)
    override = {}
    if len(sys.argv) > 3:   # classement relu par un humain (colonne classe_corrigee)
        for row in csv.DictReader(open(sys.argv[3], encoding='utf-8')):
            if row.get('classe_corrigee'):
                override[(row['phrase_fautive'], row['erreur'], row['attendu'])] = row['classe_corrigee']
    with open(sys.argv[2], 'w', newline='', encoding='utf-8') as f:
        wr = csv.writer(f)
        wr.writerow(['pseudonyme', 'horodatage', 'categorie', 'label', 'score', 'score_pondere', 'detail'])
        for name, p in data.items():
            for s in p.get('sessions', []):
                if s.get('exercise_type') not in ('grammar', 'conjugation', 'spelling') or not s.get('source_sentence'):
                    continue
                sc, det = weighted(s['exercise_type'], s['source_sentence'], s['reference'], s['learner_answer'], override)
                wr.writerow([name, s.get('timestamp'), s['exercise_type'], s.get('label'), s.get('score'),
                             '' if sc is None else round(sc, 3), det])
