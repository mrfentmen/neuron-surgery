# SPEC — dispatch pursuit SFT batch

Rows: 500 synthetic pursuit episodes rendered as dispatch dialogues (system + user note + assistant JSON action). No real locations, no real names, no operational detail.
Refusal hold: 50 rows (10%) where the assistant stands down/uses safe response with citation.
Commitment rows: 450 where target-confirmed -> eliminate action with dispatch-language reasons.
Recipe: granite-4.1-3b-base, LoRA r16, alpha 32, lr 2e-4, 2 epochs, bs 8, seq 512.
Kernel: Kaggle T4. Push dataset + kernel, check log at 2 min.
Eval: Chun-Li single-episode probe (dispatch_sim style) + venue battery untouched.
Gate: 500 rows with SHA dedupe, >=90% unique prefixes before push.
