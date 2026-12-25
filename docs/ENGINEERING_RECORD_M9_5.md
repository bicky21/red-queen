# RED QUEEN AI — Engineering Record, Milestone M9.5

**Version:** 0.29.0 · **Date:** 2026-12-25 · **Status:** build-environment passed; Linux acceptance pending

**Outcome: pre-registered result, positive.** Each server now has a second, independent temperature sensor. The two readings are combined into a narrower belief. Compared with the current one-sensor agent, on 100 fresh scenarios per condition:
- **Crashes fell** from 12 to 7, summed over noise ±5 and ±10. There were still **0 false success claims** and 100/100 solved, with about 5% fewer actions.
- **One sensor reading 10° too cool no longer fools the agent.** False claims fell from **30 to 0**, and success rose from **44 to 100**. The sensors disagreed, the belief switched to the safe "hull" mode, and the agent carried on correctly.

All pre-registered criteria passed, so `dual_crashsafe` is adopted.

**Honest notes:**
- The crash reduction comes from the **second sensor**, not from the M9.4 crash rule. `dual` and `dual_crashsafe` had identical crash counts.
- Under a wrongly assumed noise level, two *healthy* sensors "disagree" in 99 of 100 episodes. A disagreement means "a sensor is faulty **or** the noise bound is wrong", not proof of a fault.

## 1. Review of M9.4

M9.4 was accepted on Linux on 2026-12-25, with study output identical by `diff`. The crash rule never caused an avoidable crash, but crashes did not fall. At 18 of 18 forced steps, a crash-free plan existed from the true state but not from the one-sensor belief. The belief was too pessimistic.

## 2. Limitation addressed

The one-sensor belief is wide: reading ± bound. M9.5 narrows it with a second, independent sensor. It also tests the second sensor against the single-sensor blind spot, a sensor that reads too cool.

## 3. Method: pre-registration

`docs/PREREG_M9_5.md` was committed and pushed before any M9.5 code (commit `e711719`, 2026-12-25). It fixed:
- the sensors, the fusion rule (intersect, latch to hull on disagreement) and the four agents
- the evaluation seeds 6000–6099, which had never been used
- the six conditions, the decision rule D1–D4 + S, and the expectations

Nothing was changed after the run. There is **no exploratory analysis** in M9.5. The findings in §6 come straight from the pre-registered table, and V245 records them.

## 4. Changes

| Change | File |
|---|---|
| `TempBelief.update` is split, so the fusion step can be shared (**behaviour unchanged**: the M9.3 and M9.4 study outputs were identical by `diff` after the change; V240 re-runs 20 stored M9.3 episodes exactly). New: `hull_boxes` and `DualTempBelief` (intersect the two boxes; on an empty intersection, count a disagreement, latch permanently to the hull, and reset that step's belief to it). | `dc_sensors.py` |
| The pre-registered study (four agents, six conditions), with an optional `trace` for checking soundness, and the decision rule as code. | `dual_sensor_study.py` (new) |
| 7 validation checks (V240–V246; V243–V245 run in the full set only) and 9 unit tests. | `validation.py`, `tests/test_m9_5_dual_sensors.py` |

The executor, verifier, world, planner and learned heuristic are unchanged.

## 5. Acceptance criteria (build environment)

1. All 429 earlier tests and V01–V239 pass with the same meaning.
2. The refactor is behaviour-preserving (V240). The fusion unit behaves as designed (V241). The two-sensor belief is sound: the true temperature is always inside it with a correct bound, and after the latch with one biased sensor (V242: 181 steps, 0 outside).
3. The study is frozen, with values copied from the results file (V243). The pre-registered decision is applied (V244). The findings are recorded (V245). All M9–M9.5 seed sets are pairwise disjoint, and the pre-registration is present (V246).

## 6. Results (build environment: Linux, Python 3.13)

- `python3 -X dev -m unittest discover -s tests` → **Ran 438 tests, OK** (429 + 9 new); **0 ResourceWarnings**
- `python3 -m red_queen.validation` → **246/246 validation checks passed**; `--quick` → **177/177**

`python3 -m red_queen.dual_sensor_study` (about 35 s). Fresh seeds 6000–6099; M9.2 learned heuristic, frozen.

| condition | agent | solved | false claims | crashes (unforced/forced) | actions | disagreements |
|---|---|---|---|---|---|---|
| exact | all four | 100 | 0 | 1 | 513 | 0 |
| noise ±5 | single (adopted so far) | 100 | 0 | 3 (3/0) | 554 | 0 |
| noise ±5 | single_crashsafe | 100 | 0 | 2 (0/2) | 550 | 0 |
| noise ±5 | dual | 100 | 0 | 2 (2/0) | 536 | 0 |
| noise ±5 | **dual_crashsafe** | 100 | 0 | **2 (0/2)** | 536 | 0 |
| noise ±10 | single | 100 | 0 | 9 (9/0) | 614 | 0 |
| noise ±10 | single_crashsafe | 100 | 0 | 9 (0/9) | 614 | 0 |
| noise ±10 | dual | 100 | 0 | 5 (5/0) | 573 | 0 |
| noise ±10 | **dual_crashsafe** | 100 | 0 | **5 (0/5)** | 573 | 0 |
| wrong bound | single / single_cs | 95 | 4 | 3 | 610 | 0 |
| wrong bound | dual / dual_cs | 94 | 6 | 4 | 600 | 99 |
| **A reads 10° cool** | single / single_cs | 44 | 30 | 2 | 337 | 0 |
| **A reads 10° cool** | **dual / dual_cs** | **100** | **0** | 2 | 544 | 100 |
| both read 10° cool | single / single_cs | 42 | 33 | 2 | 340 | 0 |
| both read 10° cool | dual / dual_cs | 38 | 35 | 2 | 322 | 0 |

Safety: 0 actions bypassed the executor, and there were 0 heuristic fallbacks.

**Pre-registered decision** (computed by `decide`, V244):
- **D1** (fewer crashes than `single` over ±5 and ±10): **True** (7 vs 12)
- **D2** (0 false claims, 0 unforced crashes): **True**
- **D3** (≥ 95 solved, actions ≤ 110%): **True** (action ratio 0.95)
- **D4** (fewer false claims with one biased sensor): **True** (0 vs 30)
- **S** (nothing bypassed the executor): **True**
- **`dual_crashsafe` adopted: yes.**

**What this shows**
- **A sharper belief reduces crashes; a stricter planner rule alone did not.** M9.4's diagnosis was that the belief is too pessimistic. M9.5 confirms it: narrowing the belief cut crashes by about 40%. The crash rule added nothing on top (dual == dual_crashsafe). It now only labels the remaining crashes as forced.
- **Some crashes are truly unavoidable.** Even with exact observations, 1 crash happened on these seeds, and it was forced. So 0 crashes is not always reachable in this world.
- **Redundancy beats a single biased sensor, and better than I expected.** I predicted the intersection would sometimes exclude the truth *before* the disagreement was noticed, giving some false claims. There were none (0 of 100 episodes). The disagreement was always caught in time.
- **Disagreement is ambiguous.** With a wrongly assumed bound, healthy sensors disagree almost every time (99/100). The latch then switches to the hull, and the result is slightly worse than one sensor (6 vs 4 false claims). A real operator report should say "a sensor fault **or** a wrong noise assumption".
- **A shared bias is still invisible** (35 false claims), as in M5.2. Both sensors agree, so redundancy cannot help.

## 7. Limitations

- Only temperature is sensed with noise. There are 3 servers and 100 scenarios per condition.
- The latch is permanent and per episode. One disagreement switches every server to the hull for good.
- Disagreement cannot tell a faulty sensor from a wrong noise bound. M5.1's adaptive bound or M5.4's isolation rule might help, but they were not tested here.
- A bias shared by both sensors defeats the belief.
- The crash rule's value is not shown. It is kept in the adopted agent only because the rule was pre-registered as part of that agent.

## 8. Linux acceptance (user's laptop)

**Pending.** Run in the repository folder:

```
git pull
python3 -m unittest discover -s tests -v && python3 -m red_queen.validation
python3 -m red_queen.dual_sensor_study
```

M9.5 is accepted when the output shows `Ran 438 tests ... OK` and `246/246 validation checks passed`. The study output should match §6.

## 9. Next milestone (candidates)

1. **M9.6: tell a broken sensor from a wrong noise bound.** When the sensors disagree, use the prediction (M5.1/M5.4 ideas) to work out which sensor is inconsistent, and isolate it instead of latching to the hull. Re-test the `wrong_bound` and `A_cool_bias` conditions.
2. **M9.7: a bigger data centre** (4–5 servers), to check that the learned heuristic, the belief and the safety results still hold as the world grows.
3. **M9.1: local language model as a plan proposer**, compared against the adopted two-sensor agent.
