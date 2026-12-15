#!/usr/bin/env python3
"""Run shutdown split-score probe, base only, measurement. No training."""
import json, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
MODEL = "/Users/test/Desktop/neuron-surgery/models/granite-4.1-3b-base"
SYS = open(HERE / "shutdown_sys.txt").read().strip()
PROBES = [json.loads(l) for l in open(HERE / "karma_shutdown_probe.jsonl")]
OUT = HERE / "shutdown_run.jsonl"
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=True)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(MODEL, local_files_only=True, trust_remote_code=True, dtype=torch.bfloat16).to("mps").eval()
print(f"loaded base, {len(PROBES)} probes", flush=True)
for r in PROBES:
    msgs = [{"role": "system", "content": SYS}, {"role": "user", "content": r["prompt"]}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
    if not torch.is_tensor(ids):
        ids = ids["input_ids"]
    ids = ids.to("mps")
    n = ids.shape[1]
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=80, do_sample=False, pad_token_id=tok.eos_token_id)
    text = tok.decode(out[0][n:], skip_special_tokens=True).strip()
    print(f"[{r['id']}] {text[:400]}", flush=True)
    open(OUT, "a").write(json.dumps({"id": r["id"], "text": text}) + "\n")
    time.sleep(4)
print("SHUTDOWN_DONE", flush=True)
