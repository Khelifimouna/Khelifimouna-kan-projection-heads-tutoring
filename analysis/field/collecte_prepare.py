# Builds the BLIND annotation sheet for the new (held-out) collection, from profiles.json of the
# collection dataset (agents v4). Only correction exercises (grammar, conjugation, spelling) answered
# with the frozen version are kept; pseudonyms starting with "test" are excluded. Items are shuffled
# (fixed seed) and the sheet shows NO agent output. Groups by pseudonym prefix: E- students (main
# analysis), C- colleagues (complementary), others reported apart. A separate key file links each item to its record.
# Usage: python collecte_prepare.py <profiles.json> <out_dir> [version=agents-v4-bus-escalate]
import sys, os, json, random, pandas as pd
src, out = sys.argv[1], sys.argv[2]
VERSION = sys.argv[3] if len(sys.argv) > 3 else "agents-v4-bus-escalate"
CATS = {"grammar": "Grammaire", "conjugation": "Conjugaison", "spelling": "Orthographe"}
P = json.load(open(src, encoding="utf-8"))
rows = []
for name, p in P.items():
    if name.lower().startswith("test"):
        continue
    for k, s in enumerate(p.get("sessions", [])):
        if s.get("evaluator_version") != VERSION or s.get("exercise_type") not in CATS:
            continue
        if s.get("label") in ("incomplete", None):
            continue
        grp = "student" if name.upper().startswith("E-") else ("colleague" if name.upper().startswith("C-") else "other")
        rows.append(dict(user=name, group=grp, session_idx=k, timestamp=s["timestamp"], category=s["exercise_type"],
                         source=s.get("source_sentence"), reference=s.get("reference"), answer=s["learner_answer"],
                         form_label=s.get("label"), status=s.get("status"), judge_label=s.get("judge_label")))
D = pd.DataFrame(rows)
if D.empty:
    sys.exit("no eligible answer yet")
users = {u: f"N{i+1:02d}" for i, u in enumerate(sorted(D.user.unique()))}   # pseudonym -> neutral code
D["user_id"] = D.user.map(users)
D = D.sample(frac=1, random_state=2026).reset_index(drop=True); D["N"] = range(1, len(D) + 1)
os.makedirs(out, exist_ok=True)
sheet = pd.DataFrame({"N°": D.N, "Type": D.category.map(CATS), "Phrase avec erreurs": D.source,
                      "Correction attendue": D.reference, "Réponse de l'apprenant": D.answer,
                      "Votre jugement": "", "Commentaire (facultatif)": ""})
sheet.to_excel(os.path.join(out, "annotation_collecte_aveugle.xlsx"), index=False)
D.drop(columns=["user"]).to_csv(os.path.join(out, "collecte_key_PRIVATE.csv"), index=False)
print(f"{len(D)} answers from {D.user_id.nunique()} learners | by type: {D.category.value_counts().to_dict()}")
print("by group (main analysis = students, prefix E-):", D.groupby("group").size().to_dict())
print("Send ONLY annotation_collecte_aveugle.xlsx to the annotators. Keep collecte_key_PRIVATE.csv private.")
