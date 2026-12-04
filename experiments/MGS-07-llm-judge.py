# =====================================================================================
#  MGS-07 — LLM judge (Gemini Flash, temperature 0) on the 74 annotated correction answers
#  Kaggle notebook cell; secret GEMINI_API_KEY required; input = llm_judge_items.csv (74 anonymised items,
#  available on request). Batches of 10; the first available model in CANDIDATES that finishes all 74 is kept
#  (gemini-3.6-flash in the reported run). Output: llm_judge_output.csv.
# =====================================================================================
import sys, subprocess
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "google-genai"], check=True)
import json, time, glob, pandas as pd
from google import genai
from google.genai import types
from kaggle_secrets import UserSecretsClient

client = genai.Client(api_key=UserSecretsClient().get_secret("GEMINI_API_KEY"),
                      http_options=types.HttpOptions(timeout=180_000))
csvs = glob.glob("/kaggle/input/**/*.csv", recursive=True)
df = pd.read_csv(([c for c in csvs if "judge" in c.lower()] or csvs)[0]); print(len(df), "réponses")

PROMPT = """You are an English teacher grading correction exercises.
For EACH item, the learner had to correct the erroneous sentence (SOURCE); REFERENCE is the expected correction.
Judge each ANSWER independently with exactly one label:
- "fully_corrected": every error of the source is fixed (minor punctuation/capitalisation ignored)
- "partially_corrected": some but not all errors are fixed
- "uncorrected": no error is fixed, or the answer is unrelated
Items:
{items}
Reply in JSON only: a list with one object per item, in the same order:
[{{"id": <id>, "label": "...", "reason": "<one short sentence>"}}, ...]"""
VALID = {"fully_corrected", "partially_corrected", "uncorrected"}

def judge_batch(model, b):
    items = "\n".join(f'- id {r.id} | type: {r.category} | SOURCE: {r.source} | REFERENCE: {r.reference} | ANSWER: {r.answer}'
                      for r in b.itertuples())
    cfg = types.GenerateContentConfig(temperature=0, response_mime_type="application/json")
    t0 = time.time()
    txt = client.models.generate_content(model=model, contents=PROMPT.format(items=items), config=cfg).text
    js = json.loads(txt)
    got = {int(x["id"]): x for x in js}
    assert set(got) == set(b.id), "ids manquants"
    assert all(str(x["label"]).lower() in VALID for x in js), "label invalide"
    return [{"id": i, "llm_label": str(got[i]["label"]).lower(), "llm_reason": got[i].get("reason", ""),
             "batch_latency_s": round(time.time() - t0, 1)} for i in b.id]

batches = [df.iloc[k:k+10] for k in range(0, len(df), 10)]
CANDIDATES = ["gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.5-flash", "gemini-3.8-flash", "gemini-2.5-flash"]
available = {m.name.replace("models/", "") for m in client.models.list()}

for MODEL in [c for c in CANDIDATES if c in available]:
    print(f"\n>>> Essai avec {MODEL}", flush=True)
    out, ok = [], True
    for n, b in enumerate(batches, 1):
        for attempt in range(4):
            try:
                out += judge_batch(MODEL, b); print(f"  lot {n}/{len(batches)} OK", flush=True); break
            except Exception as e:
                msg = str(e)[:100]; print(f"  lot {n} échec ({attempt+1}/4) : {msg}", flush=True)
                if "429" in msg and attempt >= 1: break        # quota épuisé pour ce modèle
                time.sleep(30 * (attempt + 1))
        else:
            ok = False
        if len(out) < sum(len(x) for x in batches[:n]): ok = False; break
        time.sleep(10)
    if ok:
        res = pd.DataFrame(out); res["model"] = MODEL
        res.to_csv("/kaggle/working/llm_judge_output.csv", index=False)
        print(f"\n=== Terminé avec {MODEL} : {len(res)}/74 ===")
        print(res.llm_label.value_counts()); break
    print(f"{MODEL} n'a pas pu finir — modèle suivant (on recommence les 74 avec le même modèle)")
else:
    print("Aucun modèle n'a pu finir aujourd'hui (quota) — réessayer demain.")
