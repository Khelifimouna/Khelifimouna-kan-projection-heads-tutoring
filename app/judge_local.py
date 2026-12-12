# ============================================================
# Local LLM judge on ZeroGPU (JUDGE_BACKEND=local)
# Runs the open-weight judge of the paper (Qwen2.5-14B-Instruct by default,
# env JUDGE_MODEL) inside the Space, with greedy decoding as in MGS-16.
# The model is loaded once at start-up; each call borrows a GPU through
# @spaces.GPU (ZeroGPU). Note: MGS-16 used 4-bit NF4 weights; here bf16.
# ============================================================
import os
import spaces            # must be imported before torch on ZeroGPU
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_ID = os.environ.get('JUDGE_MODEL', 'Qwen/Qwen2.5-14B-Instruct')
print(f"[judge_local] loading {MODEL_ID} (bf16) ...", flush=True)
_tok = AutoTokenizer.from_pretrained(MODEL_ID)
_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
_model.to('cuda')          # ZeroGPU: the move is applied when a GPU is attached
_model.eval()
print(f"[judge_local] {MODEL_ID} ready", flush=True)

@spaces.GPU(duration=60)
def _generate_gpu(prompt, max_new=200):
    try:
        return 'OK', _generate(prompt, max_new)
    except Exception:                       # return the real error instead of ZeroGPUTaskException
        import traceback
        return 'ERR', traceback.format_exc()[-1500:]

def generate(prompt, max_new=200):
    status, out = _generate_gpu(prompt, max_new)
    if status != 'OK':
        print(f"[judge_local] error inside GPU call:\n{out}", flush=True)
        raise RuntimeError(out.strip().splitlines()[-1][:200])
    return out

def _generate(prompt, max_new):
    enc = _tok.apply_chat_template([{'role': 'user', 'content': prompt}], add_generation_prompt=True,
                                   return_tensors='pt', return_dict=True).to('cuda')
    with torch.no_grad():
        out = _model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=_tok.eos_token_id)
    return _tok.decode(out[0, enc['input_ids'].shape[1]:], skip_special_tokens=True)
