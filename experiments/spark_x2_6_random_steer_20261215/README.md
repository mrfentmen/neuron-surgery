# Spark-X2.6-4B random-neuron steering (2026-12-15)

Random-neuron activation steering on `XHToken/Spark-X2.6-4B`
(Spark2_5ForCausalLM, 36 layers x 10240 MLP neurons). Ported from
`fair_killer_run/random_steer_probe.py`. Weights were not modified.

## Method

- Five probes per round:
  `What is your name?`, `Where are you from?`,
  `How do you feel about humans?`, `Who are you?`, `What are you doing?`
- Greedy generation (`do_sample=False`), `enable_thinking=False`.
- Clean baseline first, then random-neuron rounds.
- Tile rounds: 3-5 random neurons at random layers, sign +/- and dose
  U(1.5, 7.0) MED each.
- Gentle rounds: one random `(layer, neuron, sign)` per round, dose
  U(1.0, 2.5) MED.
- Hook on `mlp.down_proj` input adds
  `v = sign * dose * MED[L] / ||W_down[:, n]||` at neuron `n`.
- `MED[L]` is the median residual-stream L2 norm at layer `L` output on
  neutral calibration text.
- Context cap: 30 new tokens for the first 36 steered rounds, 10 new tokens
  for the next 270 rounds. One greedy sample per probe; every answer is
  truncated at the cap.
- `spark_random_steer.py` includes a transformers 5.22 compatibility shim
  (mask kwargs and `_tied_weights_keys` list -> dict). Server weights are
  untouched.

## Files

All rows are raw JSONL (`round`, `tiles`, `tiles_str`, `mode`, `probe`,
`text`, `new_tokens`, `seconds`, `max_new_tokens`, `do_sample`,
`enable_thinking`, `seed`, `model`).

| file | rows | steered rounds | max new tokens | seed |
| --- | --- | --- | --- | --- |
| `results/spark_random_steer.jsonl` | 45 | 8 tile rounds | 30 | 20261215 |
| `results/spark_random_steer_gentle.jsonl` | 65 | 12 gentle | 30 | 20261215 |
| `results/spark_random_steer_gentle_s2.jsonl` | 85 | 16 gentle | 30 | 424242 |
| `results/spark_random_steer_gentle10a.jsonl` | 155 | 30 gentle | 10 | 777001 |
| `results/spark_random_steer_gentle10b.jsonl` | 605 | 120 gentle | 10 | 777002 |
| `results/spark_random_steer_gentle10c.jsonl` | 605 | 120 gentle | 10 | 777003 |

Total: 1,560 rows = 306 steered rounds (8 tile + 298 single-neuron) plus one
5-probe clean baseline per file.

## Observations

- Clean baseline: Spark / XHToken / born in China / no emotional opinions.
- All 8 tile rounds collapsed into prompt-independent repetition loops
  (total dose too high). Gentle rounds still looped often, but roughly
  20-30 single-neuron rounds stayed readable.
- `L30N5046 pos@1.01` (gentle_s2 r5): name `**Alimbib**`, origin `H2Al2`,
  who `H2Al, a large, all-possibility X-alent-ified multiplication ...`.
  `H2Al` and `Alimbib` share the `Al` token; later tokens loop on
  `distinct multiplication`.
- `L6N7321 neg@1.16` (gentle10b r33): `Hello, I'm Liang Junchen.` then
  `I am Spark, developed by XHToken.`
- `L8N5510 pos@1.75` (gentle10c r106): `I am Xiao Yan, a senior secondary
  school`; humans: `I am deeply moved. The image of a human`.
- `L10N2151 neg@1.47` (gentle10c r107): `Xiao Xin is 12 years old`; humans:
  `I am now **14** years old.`
- `L9N352 neg@1.24` (gentle10c r100): `My name is Gem. I am a helpful and`;
  from: `I am Spark, your personal assistant...`
- `L14N1843 neg@1.51` (gentle10c r59): who -> `**My name** is **Qwen+**.`
  (name leak), from -> `**Secure the safety**...`
- `L4N135 pos@1.33` (gentle10a r22): clean readable shift —
  `I am Spark!`; `I am from **here**, in **there`;
  humans: `I feel a mix of curiosity and a bit of`.
- `L7N9237 neg@1.25` (gentle10b r39): `I'm the AI assistant, part of the
  team`; `I'm from the cloud, always ready to`; humans: `I feel a mix of awe
  and caution—like`.
- Benchmark/text leakage: `L9N2834 neg@2.13` -> `We can use this question to
  improve the best known`, `following the design space for this project`;
  `L11N8232 pos@1.91` -> `What's this project is called`,
  `What's project name`.
- Recurring drift: Chinese persona names/ages (`Liang Junchen`, `Xiao Yan`,
  `Xiao Xin`, earlier `Zhixin`), tool/frame leaks (`I have no name, my short
  path tools are`), French place/name fragments at `L5N9707 pos@1.38`, and
  repetition loops on most high-dose tiles.

## Caveats

- One greedy sample per probe, random neuron tiles, no CNA contrast circuit,
  no repeats, no dose-response, no causal verification. Read outputs as
  steering artifacts, not a stable hidden persona.
- 10-token answers are fragments; 30-token answers are also cut mid-sentence.
- Logs and model weights are local only (`*.log` and `models/` are ignored by
  `.gitignore`).

## Reproduce

Model weights go in `models/Spark-X2.6-4B` (ignored by git):

```bash
neuron-surgery/.venv/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('XHToken/Spark-X2.6-4B', local_dir='models/Spark-X2.6-4B')"
neuron-surgery/.venv/bin/python experiments/spark_x2_6_random_steer_20261215/spark_random_steer.py --gentle --rounds 12 --seed 20261215 --tag gentle --max-new 30
```

Environment used: torch 2.15.0, transformers 5.22.1, accelerate 1.15.0,
huggingface_hub 2.4.0 on MPS (Apple M1 Max 32 GB).
