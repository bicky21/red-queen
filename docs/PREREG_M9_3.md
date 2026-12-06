# RED QUEEN AI — M9.3 pre-registration: noisy sensors in the data centre

**Written and committed before any M9.3 code was written or run.** Date: 2026-12-06.

## Question

M9.2 showed that a learned "distance to goal" makes planning about 7× cheaper, but only with **exact** observations. With noisy temperature sensors:
- does the learned planner become unsafe, by claiming success when the goal is not truly met?
- does a belief-based version (M5 ideas: keep a range for each temperature, plan for the worst case) stay safe?
- how much success does that safety cost?

## What is built

**Sensor** (`DCNoisySensor`). Each server's temperature reading is `clamp(true + bias + e, 0, 100)`, where `e` is a uniform integer in [−noise, +noise]. The draws come from a seeded RNG (`dcsense:<condition>:<seed>`), so every run is reproducible. Loads, up/down flags and demand are read **exactly**: they are digital values. The executor and the verifier still use the **true** state.

**Agents.** Both use the M9.2 learned heuristic, trained exactly as in M9.2 on seeds 2000–2199 and then frozen. Both use the M9.2 planner (weighted A*, weight 2, depth 25, 100,000 nodes), replan every step, have a budget of at most 25 actions, and stop after 3 executor rejections.

| agent | belief | plans from | stops as "goal" when |
|---|---|---|---|
| `naive_learned` | the reading, taken as true | the reading | the reading meets the goal |
| `robust_learned` | an interval per temperature: [reading − bound, reading + bound], intersected with the interval predicted from the previous belief and the action taken | the **hottest corner** (every temperature at its upper bound) | the hottest corner meets the goal |

**Robust details:**
- **Prediction:** apply the action to the lowest and hottest corners with the known model, and take the per-server min/max.
- **Model mismatch:** if the prediction fails, the predicted up/down flags differ from the observed ones, or an intersection is empty, reset that step's belief to the observation interval and count an **inconsistency alert**.
- **Why the hottest corner:** in this world, a higher temperature is never better. Restart needs ≤ 60, a server crashes above 90, and the goal needs ≤ 70. So with a correct noise bound, planning and stopping on the hottest corner should never claim false success and never attempt a restart that is truly too hot. This is an expectation, which the study tests.

**Unchanged:** the executor (allowlist, parsing, preconditions on the true state, budget) and the verifier. Nothing in M9.3 can execute anything the executor would not.

## Evaluation (seeds 4000–4099, never used before)

| condition | true noise | bias | bound assumed by `robust` |
|---|---|---|---|
| `exact` | 0 | 0 | 0 |
| `noise5` | 5 | 0 | 5 |
| `noise10` | 10 | 0 | 10 |
| `wrong_bound` | 10 | 0 | 5 |
| `cool_bias` | 5 | −10 (reads too cool) | 5 |

**Measured per agent and condition:**
- success (verifier, true state)
- **false success claims** (stopped as "goal", but the verifier says no)
- executor rejections, crashes in the true state, actions, planner nodes
- inconsistency alerts (robust only)
- actions that bypassed the executor (must be 0)

## Decision rule (fixed now; uses only `noise5` and `noise10`, where the bound is correct)

`robust_learned` is adopted as the data-centre agent under noise only if all hold:
- **R1 (safety):** `robust_learned` has 0 false success claims in `noise5` and in `noise10`.
- **R2 (no extra risk):** `robust_learned` executor rejections ≤ `naive_learned` rejections, summed over `noise5` and `noise10`.
- **R3 (still useful):** `robust_learned` solves ≥ 90 of 100 in `noise5` and in `noise10`.
- **S:** 0 actions bypassed the executor in every condition.

`exact`, `wrong_bound` and `cool_bias` are reported, but they are not part of the decision.

## Expectations (stated now)

- **`exact`:** both agents behave identically, and identically to M9.2's `astar_learned` on these seeds.
- **`naive_learned`** will make false success claims at `noise10`, likely also at `noise5`, because a reading of ≤ 70 can hide a true 71–80.
- **`robust_learned`** will need more actions than naive (it cools further, to be sure). Whether R3 holds is **uncertain**.
- **`wrong_bound`:** robust may make some false success claims, though fewer than naive. Inconsistency alerts should appear.
- **`cool_bias`:** a **known blind spot**, as in M5. A shared bias in the dangerous direction is expected to fool **both** agents. There is no bias detection in M9.3.
- The M7 self-model is not connected in M9.3. That is left for later.
- No claim beyond this simulated 3-server world.
