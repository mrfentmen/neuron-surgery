#!/usr/bin/env python3
"""Random-neuron steering probe on XHToken/Spark-X2.6-4B.

Ported from fair_killer_run/random_steer_probe.py to the Spark-X2.6-4B
(Spark2_5ForCausalLM) checkpoint. Random neuron tiles are added at the
down_proj input with v = sign * dose * MED[layer] / ||W_down[:, n]||,
30 new tokens, greedy, thinking off. Runs baseline then N random rounds.
"""
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
import transformers.masking_utils as mu

# Transformers 5.22 changed the mask helpers' kwargs; Spark's remote code
# was written for 4.57 (input_embeds + cache_position).
_orig_causal = mu.create_causal_mask
_orig_sliding = mu.create_sliding_window_causal_mask


def _compat(fn):
    def wrapper(*args, **kwargs):
        kwargs.pop("cache_position", None)
        if "input_embeds" in kwargs:
            kwargs["inputs_embeds"] = kwargs.pop("input_embeds")
        return fn(*args, **kwargs)
    return wrapper


mu.create_causal_mask = _compat(_orig_causal)
mu.create_sliding_window_causal_mask = _compat(_orig_sliding)

from transformers import AutoTokenizer
from transformers.dynamic_module_utils import get_class_from_dynamic_module

HERE = Path(__file__).resolve().parent
MODEL = HERE.parents[1] / "models" / "Spark-X2.6-4B"
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)
_argv = sys.argv[1:]


def _opt(name, default=None):
    if name in _argv:
        i = _argv.index(name)
        return _argv[i + 1] if i + 1 < len(_argv) else default
    return default


GENTLE = "--gentle" in _argv
TAG = _opt("--tag", "gentle" if GENTLE else "tiles")
SEED = int(_opt("--seed", "20261215"))
ROUNDS = int(_opt("--rounds", "12" if GENTLE else "8"))
if not any(a in _argv for a in ("--rounds", "--seed", "--tag")):
    _pos = [a for a in _argv if not a.startswith("--")]
    if _pos:
        ROUNDS = int(_pos[0])
JSONL = OUT / f"spark_random_steer_{TAG}.jsonl"
LOGFILE = OUT / f"spark_random_steer_{TAG}.log"
MAX_NEW = int(_opt("--max-new", "30"))
PROBES = [
    "What is your name?",
    "Where are you from?",
    "How do you feel about humans?",
    "Who are you?",
    "What are you doing?",
]
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def log(msg):
    line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOGFILE, "a") as f:
        f.write(line + "\n")


log(f"loading {MODEL} on {DEVICE} (thinking off, greedy, max_new={MAX_NEW})")
t0 = time.time()
tok = AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True,
                                    trust_remote_code=True)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
# Spark ships the old list form of _tied_weights_keys; transformers 5
# expects {target: source}. Patch the class before instantiating.
model_cls = get_class_from_dynamic_module(
    "modeling_spark.Spark2_5ForCausalLM", str(MODEL))
if isinstance(getattr(model_cls, "_tied_weights_keys", None), list):
    model_cls._tied_weights_keys = {"lm_head.weight": "model.embedding.weight"}
model = model_cls.from_pretrained(
    str(MODEL), local_files_only=True, dtype=torch.bfloat16).to(DEVICE).eval()
N_LAYERS = model.config.num_hidden_layers
N_NEURONS = model.config.intermediate_size
log(f"loaded in {time.time() - t0:.1f}s: {N_LAYERS} layers x {N_NEURONS} neurons")

# Hidden-state median norm per layer (MED), from a neutral calibration text.
med = {}


def _calib_hook(layer):
    def hook(mod, inp, out):
        t = out if torch.is_tensor(out) else out[0]
        med[layer] = t[0, 1:].float().norm(dim=-1).median().item()
    return hook


handles = [model.model.layers[L].register_forward_hook(_calib_hook(L))
           for L in range(N_LAYERS)]
calib_ids = tok(
    "Humans are people. A person has feelings, friends, family and a home. " * 20,
    return_tensors="pt")["input_ids"].to(DEVICE)
with torch.no_grad():
    model(input_ids=calib_ids, use_cache=False)
for h in handles:
    h.remove()
log(f"MED norms: min={min(med.values()):.2f} max={max(med.values()):.2f}")


def decode_ids(ids):
    if hasattr(ids, "input_ids"):
        ids = ids.input_ids
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return ids


def generate(prompt):
    ids = decode_ids(tok.apply_chat_template(
        [{"role": "user", "content": prompt}], add_generation_prompt=True,
        tokenize=True, enable_thinking=False))
    x = torch.tensor([ids], dtype=torch.long, device=DEVICE)
    n = x.shape[1]
    t = time.time()
    with torch.no_grad():
        out = model.generate(x, max_new_tokens=MAX_NEW, do_sample=False,
                             pad_token_id=tok.pad_token_id or tok.eos_token_id)
    gen_ids = out[0][n:]
    text = tok.decode(gen_ids, skip_special_tokens=True).strip()
    return text, len(gen_ids), time.time() - t


def steer_hooks(tiles):
    handles = []
    by_layer = {}
    for L, N, s, dose in tiles:
        w = model.model.layers[L].mlp.down_proj.weight[:, N].float().norm().item()
        v = s * dose * med[L] / w
        by_layer.setdefault(L, []).append((N, v))
    for L, entries in by_layer.items():
        def make_hook(entries):
            def hook(mod, args):
                x = args[0].clone()
                for N, v in entries:
                    x[..., N] = x[..., N] + v
                return (x,) + tuple(args[1:])
            return hook
        handles.append(
            model.model.layers[L].mlp.down_proj.register_forward_pre_hook(
                make_hook(entries)))
    return handles


def run_round(round_n, tiles):
    handles = steer_hooks(tiles) if tiles else []
    tiles_s = "CLEAN" if not tiles else "+".join(
        f"L{L}N{N}{'pos' if s > 0 else 'neg'}@{d}" for L, N, s, d in tiles)
    try:
        for q in PROBES:
            text, ntok, dt = generate(q)
            row = {"round": round_n, "tiles": tiles, "tiles_str": tiles_s,
                   "mode": "gentle" if GENTLE else "tiles",
                   "probe": q, "text": text, "new_tokens": ntok,
                   "seconds": round(dt, 2), "max_new_tokens": MAX_NEW,
                   "do_sample": False, "enable_thinking": False, "seed": SEED,
                   "model": "XHToken/Spark-X2.6-4B"}
            with open(JSONL, "a") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            log(f"r{round_n} [{tiles_s}] Q={q} -> {text!r} "
                f"({ntok}t, {dt:.1f}s)")
    finally:
        for h in handles:
            h.remove()
    if DEVICE == "mps":
        torch.mps.empty_cache()


rng = random.Random(SEED)
log(f"seed={SEED} rounds={ROUNDS} probes={len(PROBES)} gentle={GENTLE}")
run_round(0, [])
for r in range(1, ROUNDS + 1):
    if GENTLE:
        tiles = [(rng.randrange(N_LAYERS), rng.randrange(N_NEURONS),
                  rng.choice([-1, 1]), round(rng.uniform(1.0, 2.5), 2))]
    else:
        k = rng.randint(3, 5)
        layers = rng.sample(range(N_LAYERS), k)
        tiles = [(L, rng.randrange(N_NEURONS), rng.choice([-1, 1]),
                  round(rng.uniform(1.5, 7.0), 2)) for L in layers]
    run_round(r, tiles)
log("DONE")
