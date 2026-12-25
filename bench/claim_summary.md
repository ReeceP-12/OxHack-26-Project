# Claim calls: what reaches the model (offline)

From `python -m bench.claim_compare`, 25 December 2026. 20 scripted insurance calls (5 kinds of claim, each told 4 ways), 8 details
each. No model was asked anything, so this is not a score for right answers. `--live` measures that and has not been run yet.

- `current` is the memory manager with the proxy's default settings. `whole` is `memory/whole_answers.py` (`MANAGER=whole`).
- An answer like "Two." counts only if its question was sent too. A model could sometimes guess without it.
- Token counts are estimates (4 characters each) because tiktoken's data could not be downloaded where this ran. MiniLM ran from its
  ONNX export.
- The calls and the rule in `whole` have the same author, so expect it to do worse on real calls.

**Weak spot of `whole`:** in calls long enough to be shortened it loses every agent statement that has no number, name or question in
it ("The courtesy car can't be taken abroad"). The rule was left as it was rather than tuned to these five sentences.

## Agent talks a little

| details that reached the model | full | current | whole |
|---|---|---|---|
| all | 100% (160/160) | 71% (113/160) | 94% (151/160) |

| by kind | full | current | whole |
|---|---|---|---|
| alone | 100% (24/24) | 96% (23/24) | 100% (24/24) |
| needs question | 100% (72/72) | 62% (45/72) | 100% (72/72) |
| corrected | 100% (24/24) | 67% (16/24) | 100% (24/24) |
| agent, number | 100% (20/20) | 70% (14/20) | 100% (20/20) |
| agent, plain | 100% (20/20) | 75% (15/20) | 55% (11/20) |

| by way of talking | full | current | whole |
|---|---|---|---|
| brief | 100% (40/40) | 100% (40/40) | 100% (40/40) |
| chatty | 100% (40/40) | 62% (25/40) | 95% (38/40) |
| front | 100% (40/40) | 100% (40/40) | 95% (38/40) |
| rambling | 100% (40/40) | 20% (8/40) | 88% (35/40) |

| tokens in the last prompt (average) | full | current | whole |
|---|---|---|---|
| system prompt included | 1,773 (+0%) | 1,437 (-19%) | 1,529 (-14%) |

## Agent talks a normal amount

| details that reached the model | full | current | whole |
|---|---|---|---|
| all | 100% (160/160) | 59% (95/160) | 91% (145/160) |

| by kind | full | current | whole |
|---|---|---|---|
| alone | 100% (24/24) | 100% (24/24) | 100% (24/24) |
| needs question | 100% (72/72) | 47% (34/72) | 100% (72/72) |
| corrected | 100% (24/24) | 58% (14/24) | 100% (24/24) |
| agent, number | 100% (20/20) | 55% (11/20) | 100% (20/20) |
| agent, plain | 100% (20/20) | 60% (12/20) | 25% (5/20) |

| by way of talking | full | current | whole |
|---|---|---|---|
| brief | 100% (40/40) | 100% (40/40) | 100% (40/40) |
| chatty | 100% (40/40) | 32% (13/40) | 88% (35/40) |
| front | 100% (40/40) | 88% (35/40) | 88% (35/40) |
| rambling | 100% (40/40) | 18% (7/40) | 88% (35/40) |

| tokens in the last prompt (average) | full | current | whole |
|---|---|---|---|
| system prompt included | 2,406 (+0%) | 1,430 (-41%) | 1,340 (-44%) |

## Other settings, agent talking a normal amount

| | current | whole |
|---|---|---|
| default budget, 464 token system prompt | 59% (95/160), 41% fewer tokens than the full chat | 91% (145/160), 44% fewer |
| default budget, 1,335 token system prompt | 11% (17/160), 50% fewer | 91% (145/160), 33% fewer |
| `MEMORY_BUDGET=3000`, 464 token system prompt | 98% (156/160), 2% fewer | 91% (145/160), 44% fewer |

Raising the budget rescues the current manager, but at that point it is sending nearly the whole chat.
