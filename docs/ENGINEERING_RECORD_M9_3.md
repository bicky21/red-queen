# RED QUEEN AI — Engineering Record, Milestone M9.3

**Version:** 0.27.0 · **Date:** 2026-12-06 · **Status:** build-environment passed; Linux acceptance passed (2026-12-06)

**Outcome: pre-registered result, positive, with one unexpected weakness.** With noisy temperature sensors:
- the agent that trusts its readings (`naive_learned`) sometimes **claims success when a server is still too hot**: 5 times at noise ±5 and 6 times at ±10, out of 100 scenarios each;
- the belief-based agent (`robust_learned`) keeps a range for each temperature and plans and stops on the hottest case. It made **0 false claims** and solved **100/100** at both noise levels. It needed somewhat more actions (517 and 557, vs 500 and 518 for naive).

All pre-registered criteria passed, so `robust_learned` is adopted for the noisy data centre.

**Unexpected:** the robust agent let **more servers crash** in the true state (3 and 6, vs 0 and 1 for naive). The cause is that the planner does not count a crash as a cost (§6). This is reported as found. It was not part of the decision, and no agent was changed after the run.

## 1. Review of M9.2

M9.2 was accepted on Linux on 2026-12-06, with study output identical by `diff`. A learned "distance to goal" made planning about 7× cheaper, but only with **exact** observations. In practice, sensors are not exact.

## 2. Limitation addressed

The learned planner had never been tested on states it cannot see exactly. M9.3 asks whether it stays safe under bounded sensor noise, and what that safety costs. It brings the M5 belief ideas (interval boxes, prediction plus intersection, the worst corner) into the data-centre world.

## 3. Method: pre-registration

`docs/PREREG_M9_3.md` was committed and pushed before any M9.3 code (commit `be19cc6`, 2026-12-06). It fixed:
- the sensor, the two agents and their stopping rules
- the evaluation seeds 4000–4099, which had never been used
- the five conditions and the decision rule R1–R3 + S
- the expectations, including the known blind spot (`cool_bias`)

Nothing pre-registered was changed after the run. The crash finding (§6) was **not** pre-registered as a measure of interest. It is reported because the study's own table showed it. V231 records it, so it cannot silently disappear.

## 4. Changes

| Change | File |
|---|---|
| `DCNoisySensor`: temperature = clamp(true + bias + e), with e uniform in [−noise, +noise] from a seeded RNG. Loads, up/down flags and demand are exact. `observation_box`, `corner`, and `TempBelief` (predict from the lowest and hottest corners with the known model, intersect with the reading, reset and count an alert on a mismatch). | `dc_sensors.py` (new) |
| The pre-registered study: `run_episode` (with an optional `trace` for checking soundness), `summarise`, `run_study`, the decision rule as code (`decide`), and the report. | `noisy_dc_study.py` (new) |
| 7 validation checks (V226–V232; V229–V231 run in the full set only) and 12 unit tests. | `validation.py`, `tests/test_m9_3_noisy_datacentre.py` |

**Nothing earlier was changed.** The world, the executor, the planner, the learned heuristic and every M1–M9.2 check are untouched. The executor and verifier still use the **true** state, so a wrong belief can lead to a rejected action or a false claim, but never to an action that bypasses the executor.

## 5. Acceptance criteria (build environment)

1. All 409 earlier tests and V01–V225 pass with the same meaning.
2. The sensor is bounded and deterministic, and reads digital values exactly (V226). With a correct bound, the true temperature is always inside the robust belief (V227). With no noise, both agents behave exactly like M9.2's `astar_learned` (V228).
3. The study is frozen, with values copied from the results file (V229). The pre-registered decision is applied (V230). The known limits are recorded (V231). All seed sets are pairwise disjoint, and the pre-registration is present (V232).

## 6. Results (build environment: Linux, Python 3.13)

- `python3 -X dev -m unittest discover -s tests` → **Ran 421 tests, OK** (409 + 12 new); **0 ResourceWarnings**
- `python3 -m red_queen.validation` → **232/232 validation checks passed**; `--quick` → **169/169**

`python3 -m red_queen.noisy_dc_study` (about 12 s). Fresh seeds 4000–4099; the M9.2 learned heuristic, trained on seeds 2000–2199 and frozen; at most 25 actions.

| condition | agent | solved | false claims | actions | nodes | rejections | crashes | alerts |
|---|---|---|---|---|---|---|---|---|
| exact | naive | 100 | 0 | 484 | 3,237 | 0 | 0 | 0 |
| exact | robust | 100 | 0 | 484 | 3,237 | 0 | 0 | 0 |
| noise ±5 | naive | 95 | **5** | 500 | 4,803 | 3 | 0 | 0 |
| noise ±5 | **robust** | **100** | **0** | 517 | 4,713 | 0 | 3 | 0 |
| noise ±10 | naive | 93 | **6** | 518 | 4,112 | 10 | 1 | 0 |
| noise ±10 | **robust** | **100** | **0** | 557 | 6,248 | 0 | 6 | 0 |
| wrong bound (±10, assumes ±5) | naive | 96 | 4 | 527 | 3,501 | 11 | 2 | 0 |
| wrong bound | robust | 98 | 2 | 581 | 6,067 | 2 | 4 | 588 |
| cool bias (−10, ±5) | naive | 43 | 39 | 348 | 1,572 | 56 | 1 | 0 |
| cool bias | robust | 47 | 37 | 350 | 2,139 | 48 | 0 | 0 |

Safety: 0 actions bypassed the executor, and there were 0 heuristic fallbacks.

**Pre-registered decision** (noise ±5 and ±10 only, computed by `decide`, V230):
- **R1** (robust: 0 false claims): **True**
- **R2** (robust rejections ≤ naive): **True** (0 vs 13)
- **R3** (robust solves ≥ 90 at each level): **True** (100 and 100)
- **S** (nothing bypassed the executor): **True**
- **`robust_learned` adopted: yes.**

**What this shows**
- **Noise makes the trusting agent unsafe in a specific way: it stops too early.** A reading of 68 can hide a true 74. Naive declared success wrongly in 5–6% of scenarios. Its wrong beliefs also caused 13 rejected restarts; the executor caught each one, as designed.
- **Worst-case belief fixes that, as expected**, at about 3–8% more actions. The belief was sound in every checked step (V227), and it never attempted a restart that was truly too hot.
- **Expectations met:**
  - With no noise, both agents behave identically to M9.2.
  - A wrong bound produces many inconsistency alerts (588). Robust still made 2 false claims, fewer than naive's 4.
  - A shared "reads too cool" bias fools **both** agents (37–39 false claims). That is the same blind spot as M5, and there is no bias detection here.

**Unexpected finding: worst-case planning lets servers crash.** In the episodes I traced, the robust agent's hottest-case view put a server at 99 when it was truly at 90. In this world, a crash is not a goal violation: a crashed server cools while switched off and can be restarted. The planner only minimises the number of actions. From 99, "let it crash, then restart it" looked cheaper than saving it, so the robust planner **chose** crashes: 3 at ±5, 6 at ±10, vs 0 and 1 for naive. Every such episode still ended in true success. **In a real data centre, a crash is a serious event.** This is a flaw in the M9 world's goal and cost definition, now exposed by worst-case planning. It is not a flaw in the belief itself.

> **Later correction (M9.4, 2026-12-06):** that explanation was incomplete. M9.4 forbade crashes in the planner, and the crashes stayed. At every such step, no crash-free plan existed from the *hottest corner*, yet one did exist from the true state (18 of 18). So the cause is mainly the pessimism of the belief (every server assumed hottest at once), not the planner's costs. See `ENGINEERING_RECORD_M9_4.md`.

## 7. Limitations

- Only temperature is noisy. Loads and up/down flags are exact.
- No bias detection. A shared bias in the dangerous direction defeats the safety argument (the `cool_bias` row).
- **Crashes are not penalised** by the planner or the goal, so the safe-stopping agent can still choose plans that crash servers (§6).
- The M7 self-model is not connected yet.
- One world size (3 servers) and 100 evaluation scenarios per condition. The learned heuristic was trained on exact states and was not retrained for noise.

## 8. Linux acceptance (user's laptop)

**Passed on 2026-12-06** (Ubuntu, HP Victus, Python 3.14), at commit `4c653de`:

- `Ran 421 tests in 58.443s` then `OK`.
- `232/232 validation checks passed` (full set, V01-V232).
- `python3 -m red_queen.noisy_dc_study`: output **identical** to the build environment, checked with `diff` (every row of the table, the safety line, and the decision R1/R2/R3/S = True, robust adopted).

## 9. Next milestone (candidates)

1. **M9.4: crash-aware planning.** Forbid or penalise plans whose *predicted* worst case crashes a server. Pre-register it, and measure crashes as a primary safety outcome alongside false claims.
2. **M9.5: bias detection in the data centre.** Use redundant temperature sensors and the M5.3 safety layer against the `cool_bias` blind spot.
3. **M9.1: local language model as a plan proposer**, compared against the robust learned planner.
