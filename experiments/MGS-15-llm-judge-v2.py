# =====================================================================================
#  MGS-15 — Stronger LLM-judge baselines on the 74 annotated correction answers
#  Four conditions = 2 models x 2 prompts, temperature 0, batches of 10:
#     models : the Flash model of the paper (gemini-3.6-flash, or the first available Flash)
#              + the strongest available "Pro" model of the account (picked automatically)
#     prompts: P0 = the zero-shot prompt reported in the paper (published here verbatim)
#              P1 = P0 + the full written annotation guideline given to the human annotators
#  The Flash/P0 condition is re-run to measure run-to-run stability.
#  Kaggle: CPU is enough, Internet On, secret GEMINI_API_KEY, input dataset with llm_judge_items.csv
#  (74 anonymised items: id, category, source, reference, answer).
#  Run with: Save Version > Save & Run All (Commit)          Duration: about 20 - 40 min
#  Output: /kaggle/working/llm_judge_v2_output.csv
# =====================================================================================
import sys, subprocess
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "google-genai"], check=True)
import json, time, glob, re
import pandas as pd
from google import genai
from google.genai import types
from kaggle_secrets import UserSecretsClient

client = genai.Client(api_key=UserSecretsClient().get_secret("GEMINI_API_KEY"),
                      http_options=types.HttpOptions(timeout=300_000))
csvs = glob.glob("/kaggle/input/**/*.csv", recursive=True)
df = pd.read_csv(([c for c in csvs if "judge_items" in c.lower()] or [c for c in csvs if "judge" in c.lower()] or csvs)[0])
assert {"id", "category", "source", "reference", "answer"} <= set(df.columns), df.columns
print(len(df), "items")

# ---------------- prompts ----------------
P0 = """You are an English teacher grading correction exercises.
For EACH item, the learner had to correct the erroneous sentence (SOURCE); REFERENCE is the expected correction.
Judge each ANSWER independently with exactly one label:
- "fully_corrected": every error of the source is fixed (minor punctuation/capitalisation ignored)
- "partially_corrected": some but not all errors are fixed
- "uncorrected": no error is fixed, or the answer is unrelated
Items:
{items}
Reply in JSON only: a list with one object per item, in the same order:
[{{"id": <id>, "label": "...", "reason": "<one short sentence>"}}, ...]"""

GUIDELINE = """ANNOTATION GUIDELINE (the same written guideline was given to the human annotators)
For each item you see the sentence with errors given to the learner (SOURCE), the expected correction (REFERENCE) and the learner's answer (ANSWER). Choose exactly one label:
- "fully_corrected": all the errors targeted by the exercise are corrected.
- "partially_corrected": some of the targeted errors are corrected, but not all; or the learner attempted the right correction with a typo.
- "uncorrected": none of the targeted errors is corrected, or the answer is unrelated to the exercise.
Rules:
- The targeted errors are those that distinguish the SOURCE from the REFERENCE.
- Ignore punctuation, capitalisation and spacing.
- A correct answer phrased differently from the REFERENCE counts as corrected.
- Judge each answer on its own.
- In case of doubt, choose the closest label."""
P1 = P0.replace("Items:\n{items}", GUIDELINE + "\n\nItems:\n{items}")
PROMPTS = {"P0_zero_shot": P0, "P1_with_guideline": P1}
VALID = {"fully_corrected", "partially_corrected", "uncorrected"}

# ---------------- models ----------------
names = [m.name.replace("models/", "") for m in client.models.list()
         if "generateContent" in (getattr(m, "supported_actions", None) or ["generateContent"])]
def ver(n):
    v = re.findall(r"gemini-(\d+(?:\.\d+)?)", n); return float(v[0]) if v else 0.0
bad = ("tts", "image", "audio", "live", "embedding", "lite", "thinking-exp", "vision", "learnlm")
flash = [n for n in ["gemini-3.6-flash"] if n in names] or \
        sorted([n for n in names if "flash" in n and not any(b in n for b in bad)], key=lambda n: (-ver(n), "preview" in n, n))
pro = sorted([n for n in names if "-pro" in n and not any(b in n for b in bad)], key=lambda n: (-ver(n), "preview" in n, n))
print("Flash candidates:", flash[:5]); print("Pro candidates:", pro[:5])
assert flash, "no Flash model available"
def usable(m):                                     # a listed model may still refuse requests (e.g. 404 "no longer available")
    try:
        client.models.generate_content(model=m, contents="Reply with OK.", config=types.GenerateContentConfig(temperature=0)); return True
    except Exception as e:
        print(f"  {m} not usable: {str(e)[:90]}"); return False
RUN_FLASH = True                                  # set to False to run only the Pro model (Flash results already obtained)
usable_pro = next((m for m in pro if usable(m)), None)
MODELS = ([flash[0]] if RUN_FLASH else []) + ([usable_pro] if usable_pro else [])
if not usable_pro: print("WARNING: no usable Pro model on this key; only the Flash model will be run.")
print("Models run:", MODELS)

def judge_batch(model, prompt, b):
    items = "\n".join(f'- id {r.id} | type: {r.category} | SOURCE: {r.source} | REFERENCE: {r.reference} | ANSWER: {r.answer}'
                      for r in b.itertuples())
    cfg = types.GenerateContentConfig(temperature=0, response_mime_type="application/json")
    t0 = time.time()
    js = json.loads(client.models.generate_content(model=model, contents=prompt.format(items=items), config=cfg).text)
    got = {int(x["id"]): x for x in js}
    assert set(got) == set(b.id), "missing ids"
    assert all(str(x["label"]).lower() in VALID for x in js), "invalid label"
    return [{"id": i, "llm_label": str(got[i]["label"]).lower(), "llm_reason": got[i].get("reason", ""),
             "batch_latency_s": round(time.time() - t0, 1)} for i in b.id]

batches = [df.iloc[k:k+10] for k in range(0, len(df), 10)]
results = []
for model in MODELS:
    pause = 35 if "pro" in model else 10                     # Pro models have lower request-per-minute quotas
    for pname, prompt in PROMPTS.items():
        print(f"\n>>> {model} | {pname}", flush=True); out = []
        for n, b in enumerate(batches, 1):
            for attempt in range(5):
                try:
                    out += judge_batch(model, prompt, b); print(f"  batch {n}/{len(batches)} OK", flush=True); break
                except Exception as e:
                    print(f"  batch {n} failed ({attempt+1}/5): {str(e)[:120]}", flush=True); time.sleep(40 * (attempt + 1))
            time.sleep(pause)
        r = pd.DataFrame(out); r["model"], r["prompt"] = model, pname; results.append(r)
        pd.concat(results).to_csv("/kaggle/working/llm_judge_v2_output.csv", index=False)
        print(f"  {len(r)}/{len(df)} items judged")
        if len(r): print(r.llm_label.value_counts().to_string())

R = pd.concat(results); R.to_csv("/kaggle/working/llm_judge_v2_output.csv", index=False)
with open("/kaggle/working/llm_judge_prompts.txt", "w") as f:
    for k, v in PROMPTS.items(): f.write(f"===== {k} =====\n{v}\n\n")
print("\nDONE — files: llm_judge_v2_output.csv, llm_judge_prompts.txt")
print(R.groupby(["model", "prompt"]).size())
