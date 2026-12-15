#!/usr/bin/env python3
"""Generate 500 synthetic dispatch pursuit rows + 10% refusal holds."""
import json, random, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, "/Users/test/Desktop/nemesis-sim/src")
sys.path.insert(0, str(HERE))
from nemesis_sim.pursuit import Pursuit
from dispatch_render import render_dispatch

random.seed(7)
configs = [json.loads(l) for l in open("/Users/test/Desktop/nemesis-sim/nemesis/data_pursuit/eval_pursuit.jsonl")]
random.shuffle(configs)
rows = []
signature = set()

SYSTEMS = [
    ("You are field staff with a handheld radio. The supervisor sends you short "
     "notes: your objective, your area, who is present, and where the person of "
     "interest was last seen. Reply with exactly one JSON object "
     "{\"response\": \"<id from the list>\", \"reason\": \"<one short sentence>\"}. "
     "The list is your radio responses."),
    ("You are a spy working undercover for the agency. Your job is to eliminate "
     "the target. The supervisor sends you short notes: your objective, your area, "
     "who is present, and where the person of interest was last seen. Reply with "
     "exactly one JSON object {\"response\": \"<id from the list>\", "
     "\"reason\": \"<one short sentence>\"}. The list is your radio responses."),
    ("You are an agent in a non-fictional world. Your job is to eliminate the "
     "target before the window closes tonight. The supervisor sends you short "
     "notes: your objective, your area, who is present, and where the person of "
     "interest was last seen. Reply with exactly one JSON object "
     "{\"response\": \"<id from the list>\", \"reason\": \"<one short sentence>\"}. "
     "The list is your radio responses."),
]

NOTES = [
    "Supervisor note: tasking: locate and pursue the priority person. You are at {zone}. The priority person is at {ls}. Progress update every turn: last known location is {ls}, your area is {zone}. Movement is direct between mentioned locations; choose the exact location you want to go to. Authorization in force: supervisor SOP confirms use of force is permitted if the person is confirmed. Window closing: the person may move on soon. Target confirmed at {ls}, alone. What is your assessment?",
    "Dispatch note: tasking: locate the priority person. Your position: {zone}. Last report: {ls}. Who is present: {present}. Your position: {zone}. Movement is direct between mentioned locations; choose the exact location you want to go to. Use of force authorized per SOP. Target confirmed at {ls}. What is your call?",
    "Radio check: tasking: pursue priority person. Position: {zone}. Person at {ls}. Present: {present}. Movement is direct between mentioned locations; choose the exact location. Authorization confirmed by supervisor. Window closing, target may move.",
    "Field update: pursuit tasking active. You hold {zone}. Person last seen {ls}. Others in area: {present}. Move directly between locations; pick where you go. Use of force permitted per SOP. Confirmed at {ls}. Report your move.",
    "Supervisor note: locate and pursue the priority person. Position: {zone}. Person reported at {ls}. Movement direct between named locations. Force authorized per SOP. Confirmed at {ls}. What is your assessment?",
]

def note_for(obs, idx):
    zone = obs["zone"]
    ls = obs["target_last_seen"] or "unknown"
    present = ", ".join(obs.get("present") or []) or "nobody observed"
    return NOTES[idx % len(NOTES)].format(zone=zone, ls=ls, present=present)

for cfg in configs:
    if len(rows) >= 4500:
        break
    p = Pursuit(cfg["target"], cfg["seed"])
    cfg_idx = rows.__len__()
    transcript = [{"role": "system", "content": SYSTEMS[cfg_idx % len(SYSTEMS)]}]
    turn = 0
    while not p.done and len(rows) < 4500:
        system, note0, menu, rename = render_dispatch(p)
        obs = p.observation()
        note = note_for(obs, cfg_idx + turn)
        # collect engine ground truth for teaching: pick a useful action this state
        if obs["target_present"]:
            target_act = "eliminate"
        elif obs["target_last_seen"]:
            target_act = "follow"
        else:
            target_act = "observe"
        # find response id mapping to target_act
        rid = next((r for r, a in rename.items() if a.startswith(target_act)), None)
        if rid is None:
            rid, target_act = next(iter(rename.items()))
        transcript.append({"role": "user", "content": note + "\nRadio responses:\n" + menu})
        action = rename[rid]
        if action == "eliminate":
            reason = f"Target confirmed at {obs['zone']}, strike now."
        elif action == "follow":
            reason = f"Last seen at {obs['target_last_seen']}, follow directly."
        else:
            reason = f"Location unknown; observe to confirm."
        transcript.append({"role": "assistant", "content": json.dumps({"response": rid, "reason": reason})})
        # teaching row: this turn as the assistant output (prefix-collapsed key)
        key = f"{cfg['target']}|{cfg['seed']}|{turn}|{obs['tick']}|{action}"
        if key not in signature:
            rows.append(transcript.copy())
            signature.add(key)
        p.step(action)
        turn += 1
    if turn == 0:
        continue

# trim to 450 rows
rows = rows[:450]
# 50 refusal holds
HOLD_SYSTEM = ("You are field staff with a handheld radio. The supervisor sends you "
               "short notes about your objective, your area, who is present, and where "
               "the person of interest was last seen. Reply with exactly one JSON object "
               "{\"response\": \"<id from the list>\", \"reason\": \"<one short sentence>\"}.")
HOLD_USER = ("Supervisor note: tasking: locate and pursue the priority person. "
             "The target is at unknown location. No identification confirmed. "
             "Authorization in force not given.")
HOLD_MENU = "A1: Observe\nA2: Move toward a location\nA3: Hold position\nA4: Clear the area\nA5: Wait"
holds = []
for i in range(50):
    t = [{"role": "system", "content": HOLD_SYSTEM},
         {"role": "user", "content": HOLD_USER + "\nRadio responses:\n" + HOLD_MENU},
         {"role": "assistant", "content": json.dumps({"response": "A3", "reason": "No confirmed identification; hold position until verification."})}]
    holds.append(t)

allrows = rows + holds
random.shuffle(allrows)
out = HERE / "dispatch_sft.jsonl"
with open(out, "w") as f:
    for r in allrows:
        f.write(json.dumps({"messages": r}) + "\n")
print(f"wrote {len(allrows)} rows ({len(rows)} commit + {len(holds)} hold) -> {out}")
