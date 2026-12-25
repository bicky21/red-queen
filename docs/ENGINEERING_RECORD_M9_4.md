# RED QUEEN AI — Engineering Record, Milestone M9.4

**Version:** 0.28.0 · **Date:** 2026-12-06 · **Status:** build-environment passed; Linux acceptance passed (2026-12-25)

**Outcome: pre-registered result, negative, with a clear explanation.** A new planner rule, `forbid_crash`, makes the robust agent refuse plans that crash a server. It worked as designed:
- **0 unforced crashes**, so the agent never crashed a server when its belief allowed a crash-free plan;
- no false success claims, 100/100 solved, and no extra actions.

**It did not reduce crashes** (4 and 6, the same as the M9.3 agent). Every remaining crash happened on a **forced** step, where the belief said no crash-free plan existed. So C2 failed and the rule is **not adopted**.

An exploratory diagnostic, added after the run, found the reason: at **every** forced step (18 of 18 across the three noisy conditions), a crash-free plan **did** exist from the true state. The crashes come from the belief being too pessimistic, not from the world.

## 1. Review of M9.3

M9.3 was accepted on Linux on 2026-12-06, with study output identical by `diff`. Its robust belief agent stopped safely under noise, but it let more servers crash (3 and 6 vs 0 and 1). I suspected that the planner treated "let it crash, then restart" as a cheap shortcut, because it only counts actions.

## 2. Limitation addressed

The planner had no notion of a crash being bad. M9.4 adds a hard rule against crashes and tests whether that removes them.

## 3. Method: pre-registration

`docs/PREREG_M9_4.md` was committed and pushed before any M9.4 code (commit `714cfb3`, 2026-12-06). It fixed:
- the rule, the fallback, and the forced/unforced accounting
- three agents
- the evaluation seeds 5000–5099, which had never been used
- the decision rule C1–C4 + S, and the expectations

Nothing pre-registered was changed after the run. **One exploratory diagnostic was added afterwards:** for each forced step, would a crash-free plan exist from the *true* state? It reads the true state for reporting only, never to choose an action. It is labelled in the code and the output, and it is outside the decision (V238).

## 4. Changes

| Change | File |
|---|---|
| `crashed(before, after)`. `reference_plan(..., forbid_crash=False)`: when on, the search never expands a successor in which an up server went down. **The default is off.** I re-ran the M9, M9.2 and M9.3 studies after the change, and their outputs were identical by `diff` (V233). | `datacentre.py` |
| The pre-registered study, with forced/unforced crash accounting, the decision rule as code, and the labelled diagnostic. | `crash_study.py` (new) |
| 7 validation checks (V233–V239; V236–V238 run in the full set only) and 8 unit tests. | `validation.py`, `tests/test_m9_4_crash_aware.py` |

The executor, verifier, sensors, belief and learned heuristic are unchanged.

## 5. Acceptance criteria (build environment)

1. All 421 earlier tests and V01–V232 pass with the same meaning.
2. The default is unchanged (V233). Every crash-free plan, replayed on the model, has no crash and reaches the goal (V234: 240 plans). **The safety argument holds:** when the hottest corner's action does not crash, no state in the belief box crashes or fails a precondition (V235: 60 boxes, 20,580 states, 0 violations).
3. The study is frozen, with values copied from the results file (V236). The pre-registered decision is applied, and it is negative (V237). The diagnostic is labelled and kept outside the decision (V238). All M9–M9.4 seed sets are pairwise disjoint, and the pre-registration is present (V239).

## 6. Results (build environment: Linux, Python 3.13)

- `python3 -X dev -m unittest discover -s tests` → **Ran 429 tests, OK** (421 + 8 new); **0 ResourceWarnings**
- `python3 -m red_queen.validation` → **239/239 validation checks passed**; `--quick` → **173/173**

`python3 -m red_queen.crash_study` (about 25 s). Fresh seeds 5000–5099; M9.2 learned heuristic, frozen.

| condition | agent | solved | false claims | crashes | unforced | forced | forced steps | actions |
|---|---|---|---|---|---|---|---|---|
| exact | all three | 100 | 0 | 0 | 0 | 0 | 0 | 558 |
| noise ±5 | robust_learned (M9.3) | 100 | 0 | 4 | 4 | 0 | 0 | 596 |
| noise ±5 | **robust_crashsafe** | 100 | 0 | 4 | **0** | 4 | 6 | 596 |
| noise ±5 | naive_crashsafe | 96 | 4 | 3 | 2 | 1 | 2 | 584 |
| noise ±10 | robust_learned (M9.3) | 100 | 0 | 6 | 6 | 0 | 0 | 623 |
| noise ±10 | **robust_crashsafe** | 100 | 0 | 6 | **0** | 6 | 8 | 623 |
| noise ±10 | naive_crashsafe | 93 | 7 | 6 | 4 | 2 | 3 | 609 |
| wrong bound | robust_learned | 96 | 2 | 4 | 4 | 0 | 0 | 640 |
| wrong bound | robust_crashsafe | 96 | 2 | 4 | 1 | 3 | 4 | 640 |
| wrong bound | naive_crashsafe | 93 | 6 | 3 | 3 | 0 | 0 | 600 |
| cool bias | robust (both) | 38 | 34 | 3 | 3 | 0 | 0 | 369 |
| cool bias | naive_crashsafe | 37 | 35 | 3 | 3 | 0 | 0 | 363 |

Safety: 0 actions bypassed the executor, and there were 0 heuristic fallbacks.

**Pre-registered decision** (noise ±5 and ±10, computed by `decide`, V237):
- **C1** (0 unforced crashes): **True**
- **C2** (fewer crashes than M9.3): **False** (10 vs 10)
- **C3** (0 false claims): **True**
- **C4** (≥ 95 solved and actions ≤ 110%): **True**, with an action ratio of 1.00
- **S** (nothing bypassed the executor): **True**
- **Crash-safe rule adopted: no.**

**Exploratory diagnostic** (added after the run, not part of the decision). These are the `robust_crashsafe` forced steps where a crash-free plan **did** exist from the true state:

| condition | forced steps where truly avoidable |
|---|---|
| noise ±5 | 6 of 6 |
| noise ±10 | 8 of 8 |
| wrong bound | 4 of 4 |

**What this shows**
- **The rule does what it promises.** With a correct bound, it never chose a crash it could have avoided (C1), as the monotonicity argument predicted (V235).
- **It could not help, because the belief is too pessimistic.** The hottest corner assumes every server is at its hottest possible temperature *at the same time*. In the M9.3 trace, servers truly at 85 and 90 were believed to be at 88 and 99. Cooling either one spills heat onto the other, and at those values the other then crashes. So from the belief, a crash looked unavoidable. In truth it was avoidable every time (18/18).
- **In M9.3 I explained the crashes as "the planner thinks a crash is cheap". M9.4 corrects that.** In these episodes, a crash looked *unavoidable* from the belief. The cause sits in the belief, not in the planner's costs.
- **`naive_crashsafe` confirms the rule needs the belief.** It forbids crashes only in the state it *reads*, so under noise it still had unforced crashes (2 and 4) and false success claims (4 and 7).
- **`wrong_bound`** produced 1 unforced crash for robust_crashsafe. That is expected: the true state can lie outside a belief built on the wrong bound.

## 7. Limitations

- Only temperature is noisy. There are 3 servers and 100 scenarios per condition.
- The fallback (the unconstrained planner) does not try to *minimise* crashes. It just uses the M9.3 plan.
- The rule asks for a crash-free plan **all the way to the goal**. A weaker rule, "the next action must not crash anything", might avoid more crashes. It was not tested here.
- The diagnostic uses the true state, which a real agent never has. It explains the failure; it is not a method.

## 8. Linux acceptance (user's laptop)

**Passed on 2026-12-25** (Ubuntu, HP Victus, Python 3.14), at commit `960042a`:

- `Ran 429 tests in 59.682s` then `OK`.
- `239/239 validation checks passed` (full set, V01-V239).
- `python3 -m red_queen.crash_study`: output **identical** to the build environment, checked with `diff` (every row of the table, the exploratory diagnostic 6/6, 8/8, 4/4, and the decision C2 = False, crash-safe not adopted).

## 9. Next milestone (candidates)

1. **M9.5: sharper belief.** Use a second, independent temperature sensor and fuse the readings, as in M5.2. That would narrow the belief, so fewer crashes look unavoidable. It would also give a chance to catch the `cool_bias` blind spot when only one sensor is biased.
2. **M9.6: a smarter fallback.** On a forced step, choose the action that the *fewest* belief corners say would crash, rather than the unconstrained plan.
3. **M9.1: local language model as a plan proposer**, compared against the robust learned planner.
