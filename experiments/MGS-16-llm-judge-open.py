# =====================================================================================
#  MGS-16 — LLM judge with an open-weight model (second model family, fully reproducible)
#  Same 74 items, same two prompts as MGS-15 (P0 = prompt of the paper, P1 = P0 + annotation guideline),
#  batches of 10, greedy decoding (deterministic).
#  Model: Qwen2.5-14B-Instruct in 4-bit if the disk allows it, otherwise Qwen2.5-7B-Instruct in float16.
#  Kaggle: GPU T4 x2, Internet On, input dataset with llm_judge_items.csv. No API key needed.
#  Run with: Save Version > Save & Run All (Commit)          Duration: about 40 - 70 min
#  Output: /kaggle/working/llm_judge_open_output.csv
# =====================================================================================
import sys, subprocess
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers", "accelerate", "bitsandbytes"], check=True)
import json, re, time, glob, shutil, os
import pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

t0 = time.time()
def log(m): print(f"[{(time.time()-t0)/60:6.1f} min] {m}", flush=True)
csvs = glob.glob("/kaggle/input/**/*.csv", recursive=True)
df = pd.read_csv(([c for c in csvs if "judge_items" in c.lower()] or [c for c in csvs if "judge" in c.lower()] or csvs)[0])
assert {"id", "category", "source", "reference", "answer"} <= set(df.columns), df.columns
log(f"{len(df)} items | GPUs: {torch.cuda.device_count()}")

# ---------------- prompts (identical to MGS-15) ----------------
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

# ---------------- model ----------------
free_gb = shutil.disk_usage(os.path.expanduser("~")).free / 1e9
log(f"free disk: {free_gb:.0f} GB")
if free_gb > 45:
    MODEL = "Qwen/Qwen2.5-14B-Instruct"
    model = AutoModelForCausalLM.from_pretrained(MODEL, device_map="auto", quantization_config=BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16))
else:
    MODEL = "Qwen/Qwen2.5-7B-Instruct"
    model = AutoModelForCausalLM.from_pretrained(MODEL, device_map="auto", dtype=torch.float16)
tok = AutoTokenizer.from_pretrained(MODEL); model.eval()
log(f"model loaded: {MODEL}")

def generate(prompt, max_new=1600):
    msgs = [{"role": "user", "content": prompt}]
    enc = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True).to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id)
    return tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
def parse(txt, ids):
    m = re.search(r"\[.*\]", txt, re.S)
    js = json.loads(m.group(0))
    got = {int(x["id"]): x for x in js}
    assert set(ids) <= set(got), "missing ids"
    labs = {i: str(got[i]["label"]).strip().lower() for i in ids}
    assert all(l in VALID for l in labs.values()), "invalid label"
    return {i: (labs[i], got[i].get("reason", "")) for i in ids}
def fmt(b):
    return "\n".join(f'- id {r.id} | type: {r.category} | SOURCE: {r.source} | REFERENCE: {r.reference} | ANSWER: {r.answer}'
                     for r in b.itertuples())

rows = []
batches = [df.iloc[k:k+10] for k in range(0, len(df), 10)]
for pname, prompt in PROMPTS.items():
    log(f">>> {MODEL} | {pname}")
    for n, b in enumerate(batches, 1):
        t1 = time.time()
        try:
            res = parse(generate(prompt.format(items=fmt(b))), list(b.id))
        except Exception as e:                       # fall back to one item at a time
            log(f"  batch {n}: batch output not usable ({str(e)[:60]}), judging items one by one")
            res = {}
            for _, r in b.iterrows():
                one = b[b.id == r.id]
                try: res.update(parse(generate(prompt.format(items=fmt(one)), 300), [r.id]))
                except Exception as e2: res[r.id] = ("PARSE_ERROR", str(e2)[:80])
        for i in b.id:
            rows.append({"id": i, "llm_label": res[i][0], "llm_reason": res[i][1], "batch_latency_s": round(time.time() - t1, 1),
                         "model": MODEL, "prompt": pname})
        log(f"  batch {n}/{len(batches)} done")
        pd.DataFrame(rows).to_csv("/kaggle/working/llm_judge_open_output.csv", index=False)
R = pd.DataFrame(rows); R.to_csv("/kaggle/working/llm_judge_open_output.csv", index=False)
print(R.groupby(["prompt", "llm_label"]).size().to_string())
log("DONE — file: llm_judge_open_output.csv")
