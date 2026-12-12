# =====================================================================================
#  MGS-18 — Self-consistency of the judge agent (confidence of the LLM judge)
#  Same 74 items. Each item is judged ALONE with the prompt used by the judge agent of the
#  app (P1 with guideline, one item): 1 greedy answer + 5 sampled answers (temperature 0.7).
#  The share of samples that agree with the majority label is the judge's confidence.
#  Question: are the judge's wrong dissents less stable than its right ones? If so, the form
#  agent can ignore low-confidence dissent and defer fewer answers to the teacher.
#  Model: Qwen2.5-14B-Instruct in 4-bit (same as MGS-16).
#  Kaggle: GPU T4 x2, Internet On, input dataset with llm_judge_items.csv. No API key needed.
#  Run with: Save Version > Save & Run All (Commit)          Duration: about 30 - 60 min
#  Output: /kaggle/working/judge_selfconsistency.csv
# =====================================================================================
import sys, subprocess
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers", "accelerate", "bitsandbytes"], check=True)
import json, re, time, glob, shutil, os
from collections import Counter
import pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

t0 = time.time()
def log(m): print(f"[{(time.time()-t0)/60:6.1f} min] {m}", flush=True)
csvs = glob.glob("/kaggle/input/**/*.csv", recursive=True)
df = pd.read_csv(([c for c in csvs if "judge_items" in c.lower()] or [c for c in csvs if "judge" in c.lower()] or csvs)[0])
assert {"id", "category", "source", "reference", "answer"} <= set(df.columns), df.columns
log(f"{len(df)} items | GPUs: {torch.cuda.device_count()}")

# ---------------- prompt of the judge agent (app/agents.py, one item) ----------------
JUDGE_PROMPT = """You are an English teacher grading correction exercises.
For EACH item, the learner had to correct the erroneous sentence (SOURCE); REFERENCE is the expected correction.
Judge each ANSWER independently with exactly one label:
- "fully_corrected": every error of the source is fixed (minor punctuation/capitalisation ignored)
- "partially_corrected": some but not all errors are fixed
- "uncorrected": no error is fixed, or the answer is unrelated
ANNOTATION GUIDELINE (the same written guideline was given to the human annotators)
For each item you see the sentence with errors given to the learner (SOURCE), the expected correction (REFERENCE) and the learner's answer (ANSWER). Choose exactly one label:
- "fully_corrected": all the errors targeted by the exercise are corrected.
- "partially_corrected": some of the targeted errors are corrected, but not all; or the learner attempted the right correction with a typo.
- "uncorrected": none of the targeted errors is corrected, or the answer is unrelated to the exercise.
Rules:
- The targeted errors are those that distinguish the SOURCE from the REFERENCE.
- Ignore punctuation, capitalisation and spacing.
- A correct answer phrased differently from the REFERENCE counts as corrected.
- Judge each answer on its own.
- In case of doubt, choose the closest label.

Items:
- id 1 | type: {category} | SOURCE: {source} | REFERENCE: {reference} | ANSWER: {answer}
Reply in JSON only: a list with one object per item, in the same order:
[{{"id": 1, "label": "...", "reason": "<one short sentence>"}}]"""
VALID = {"fully_corrected", "partially_corrected", "uncorrected"}
K, TEMP = 5, 0.7

# ---------------- model ----------------
free_gb = shutil.disk_usage(os.path.expanduser("~")).free / 1e9
log(f"free disk: {free_gb:.0f} GB")
assert free_gb > 40, "not enough disk for Qwen2.5-14B"
MODEL = "Qwen/Qwen2.5-14B-Instruct"
model = AutoModelForCausalLM.from_pretrained(MODEL, device_map="auto", quantization_config=BitsAndBytesConfig(
    load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16))
tok = AutoTokenizer.from_pretrained(MODEL); model.eval()
log(f"model loaded: {MODEL}")

def label_of(txt):
    try:
        js = json.loads(re.search(r"\[.*\]", txt, re.S).group(0))[0]
        l = str(js["label"]).strip().lower()
        return l if l in VALID else "PARSE_ERROR"
    except Exception:
        return "PARSE_ERROR"

def run(prompt, sample):
    enc = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                  return_tensors="pt", return_dict=True).to(model.device)
    kw = dict(max_new_tokens=120, pad_token_id=tok.eos_token_id)
    if sample: kw.update(do_sample=True, temperature=TEMP, top_p=0.95, num_return_sequences=K)
    else: kw.update(do_sample=False)
    with torch.no_grad():
        out = model.generate(**enc, **kw)
    n = enc["input_ids"].shape[1]
    return [tok.decode(o[n:], skip_special_tokens=True) for o in out]

torch.manual_seed(0)
rows = []
for k, r in enumerate(df.itertuples(), 1):
    p = JUDGE_PROMPT.format(category=r.category, source=r.source, reference=r.reference, answer=r.answer)
    greedy = label_of(run(p, False)[0])
    samples = [label_of(t) for t in run(p, True)]
    valid = [s for s in samples if s != "PARSE_ERROR"]
    maj, cnt = (Counter(valid).most_common(1)[0] if valid else ("PARSE_ERROR", 0))
    rows.append({"id": r.id, "greedy": greedy, "samples": "|".join(samples), "majority": maj,
                 "confidence": cnt / K, "greedy_share": samples.count(greedy) / K, "model": MODEL})
    if k % 10 == 0:
        log(f"  {k}/{len(df)} items")
        pd.DataFrame(rows).to_csv("/kaggle/working/judge_selfconsistency.csv", index=False)
R = pd.DataFrame(rows); R.to_csv("/kaggle/working/judge_selfconsistency.csv", index=False)
print(R.greedy.value_counts().to_string()); print(R.greedy_share.describe().to_string())
log("DONE — file: judge_selfconsistency.csv")
