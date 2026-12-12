# =====================================================================================
#  MGS-19 — Improving the judge agent (single item, as in the app), Qwen2.5-14B-Instruct 4-bit
#  Three variants of the judge, all greedy (deterministic), on the 74 annotated answers:
#   FS   few-shot: 6 examples labelled by the human annotators (2 per label), taken from OTHER
#        exercises (never the same source sentence), chosen at random with a fixed seed
#        -> cross-validated: no item ever sees its own label or its own exercise.
#   INF  informed verifier: the judge also receives the analysis of the form agent
#        (errors it found corrected / not corrected, its verdict) and gives its own label.
#   FS+INF both.
#  Kaggle: GPU T4 x2, Internet On, input dataset with judge_items_v2.csv. No API key needed.
#  Run with: Save Version > Save & Run All (Commit)          Duration: about 30 - 50 min
#  Output: /kaggle/working/judge_improve_output.csv
# =====================================================================================
import sys, subprocess
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers", "accelerate", "bitsandbytes"], check=True)
import json, re, time, glob, shutil, os, random
import pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

t0 = time.time()
def log(m): print(f"[{(time.time()-t0)/60:6.1f} min] {m}", flush=True)
csvs = glob.glob("/kaggle/input/**/*.csv", recursive=True)
df = pd.read_csv([c for c in csvs if "judge_items_v2" in c.lower()][0])
assert {"id", "category", "source", "reference", "answer", "human_label", "form_label", "form_fixed", "form_remaining"} <= set(df.columns)
log(f"{len(df)} items | GPUs: {torch.cuda.device_count()}")

HEAD = """You are an English teacher grading correction exercises.
The learner had to correct the erroneous sentence (SOURCE); REFERENCE is the expected correction.
ANNOTATION GUIDELINE (the same written guideline was given to the human annotators)
Choose exactly one label:
- "fully_corrected": all the errors targeted by the exercise are corrected.
- "partially_corrected": some of the targeted errors are corrected, but not all; or the learner attempted the right correction with a typo.
- "uncorrected": none of the targeted errors is corrected, or the answer is unrelated to the exercise.
Rules:
- The targeted errors are those that distinguish the SOURCE from the REFERENCE.
- Ignore punctuation, capitalisation and spacing.
- A correct answer phrased differently from the REFERENCE counts as corrected.
- In case of doubt, choose the closest label.
"""
TAIL = """
Item to judge:
type: {category} | SOURCE: {source} | REFERENCE: {reference} | ANSWER: {answer}
{informed}Reply in JSON only: {{"label": "...", "reason": "<one short sentence>"}}"""
VALID = {"fully_corrected", "partially_corrected", "uncorrected"}

def examples_for(r):
    pool = df[(df.source != r.source) & (df.id != r.id)]
    rnd = random.Random(int(r.id))
    ex = []
    for lab in ["fully_corrected", "partially_corrected", "uncorrected"]:
        cand = pool[pool.human_label == lab]
        ex += cand.sample(min(2, len(cand)), random_state=rnd.randint(0, 10**6)).to_dict("records")
    rnd.shuffle(ex)
    lines = "\n".join(f'- type: {e["category"]} | SOURCE: {e["source"]} | REFERENCE: {e["reference"]} | '
                      f'ANSWER: {e["answer"]} -> label: {e["human_label"]}' for e in ex)
    return "\nExamples labelled by the human annotators (other exercises):\n" + lines + "\n"

def informed(r):
    if r.form_label == "fully_corrected":
        a = "all the targeted errors are corrected"
    else:
        a = f"errors corrected: {r.form_fixed}; errors NOT corrected (wrong form -> expected form): {r.form_remaining}"
    return ("Analysis by the form agent (an exact word-matching checker; it can miss a correct alternative wording "
            f"and it does not judge typos): {a}. Its verdict: {r.form_label}.\n"
            "Check this analysis against the guideline and give YOUR OWN label.\n")

def prompt(r, fs, inf):
    return HEAD + (examples_for(r) if fs else "") + TAIL.format(category=r.category, source=r.source,
            reference=r.reference, answer=r.answer, informed=informed(r) if inf else "")

free_gb = shutil.disk_usage(os.path.expanduser("~")).free / 1e9
assert free_gb > 40, "not enough disk for Qwen2.5-14B"
MODEL = "Qwen/Qwen2.5-14B-Instruct"
model = AutoModelForCausalLM.from_pretrained(MODEL, device_map="auto", quantization_config=BitsAndBytesConfig(
    load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16))
tok = AutoTokenizer.from_pretrained(MODEL); model.eval()
log(f"model loaded: {MODEL}")

def generate(p):
    enc = tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True,
                                  return_tensors="pt", return_dict=True).to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=120, do_sample=False, pad_token_id=tok.eos_token_id)
    return tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
def parse(txt):
    try:
        js = json.loads(re.search(r"\{.*\}", txt, re.S).group(0))
        l = str(js["label"]).strip().lower()
        return (l if l in VALID else "PARSE_ERROR"), str(js.get("reason", ""))[:200]
    except Exception:
        return "PARSE_ERROR", txt[:200]

rows = []
for variant, fs, inf in [("FS", True, False), ("INF", False, True), ("FS+INF", True, True)]:
    log(f">>> variant {variant}")
    for k, r in enumerate(df.itertuples(), 1):
        lab, why = parse(generate(prompt(r, fs, inf)))
        rows.append({"id": r.id, "variant": variant, "label": lab, "reason": why, "model": MODEL})
        if k % 25 == 0:
            log(f"  {k}/{len(df)}"); pd.DataFrame(rows).to_csv("/kaggle/working/judge_improve_output.csv", index=False)
R = pd.DataFrame(rows); R.to_csv("/kaggle/working/judge_improve_output.csv", index=False)
print(R.groupby(["variant", "label"]).size().to_string())
log("DONE — file: judge_improve_output.csv")
