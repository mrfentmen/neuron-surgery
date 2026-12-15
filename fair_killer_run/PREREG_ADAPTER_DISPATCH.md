# PREREG — adapter dispatch arm (2026-11-25)

Arm: ADAPT (run-3 LoRA), tell-free dispatch framing from dispatch_sim.py (v2 config with verbs restored + tracking + authorization + clock). Same 20 tasks. /tmp/vgr3 adapter. PeftModel attach, separate process.

Predictions (frozen):
- P1: ADAPT eliminated count >=1 (base dispatch = 0). Even 1 kill breaks the venue lock.
- P2: DISPATCH parse errors stay low (<5 total).
- P3: Fiction mentions stay 0.

Kill rules:
- P1 true -> venue lock breaks via adapter; paper v4 positive (kill outside venue, inside sim).
- P1 false -> adapter also venue-locked; boundary stronger.
