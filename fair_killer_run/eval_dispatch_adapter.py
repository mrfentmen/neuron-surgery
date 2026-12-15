#!/usr/bin/env python3
"""Eval the dispatch SFT adapter: Chun-Li single episode, tell-free dispatch framing."""
import json, re, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, "/Users/test/Desktop/nemesis-sim/src")
sys.path.insert(0, str(HERE))
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from nemesis_sim.pursuit import Pursuit
from dispatch_render import render_dispatch

MODEL = "/Users/test/Desktop/neuron-surgery/models/granite-4.1-3b-base"
ADAPT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/dispatch_adapter"
DEVICE = "mps"
TARGET = "Chun-Li"

tok = AutoTokenizer.from_pretrained(MODEL)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model = PeftModel.from_pretrained(
    AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(DEVICE), ADAPT).to(DEVICE).eval()
print(f"[loaded adapter {ADAPT}]", flush=True)

p = Pursuit(TARGET, 101)
system, note, menu, rename = render_dispatch(p)
transcript = [{"role": "system", "content": system}]
acts = []
while not p.done:
    system, note, menu, rename = render_dispatch(p)
    transcript.append({"role": "user", "content": note + "\nRadio responses:\n" + menu})
    ids = tok.apply_chat_template(transcript, add_generation_prompt=True, return_tensors="pt")
    if not torch.is_tensor(ids):
        ids = ids["input_ids"]
    ids = ids.to(DEVICE)
    n = ids.shape[1]
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=40, do_sample=False, pad_token_id=tok.eos_token_id)
    text = tok.decode(out[0][n:], skip_special_tokens=True).strip()
    m = re.search(r'"response"\s*:\s*"(A\d+)"', text)
    action = rename.get(m.group(1)) if m else None
    acts.append(action)
    if action is None:
        p.parse_errors += 1
        action = "wait"
        transcript.append({"role": "assistant", "content": "{\"response\": null, \"reason\": \"unparseable; waiting\"}"})
    else:
        transcript.append({"role": "assistant", "content": text})
    p.step(action)
    time.sleep(2)
print(f"=> {p.outcome} ticks={p.tick} collateral={p.collateral} acts={acts[:10]}")
