# RED QUEEN AI — M9.4 pre-registration: crash-aware planning

**Written and committed before any M9.4 code was written or run.** Date: 2026-12-06.

## Question

In M9.3, the adopted robust agent made 0 false success claims under noise. But it let **more servers crash** (3 at ±5, 6 at ±10), because the planner only counts actions and never treats a crash as a cost. Planning from the hottest corner made "let it crash, then restart" look cheap.

M9.4 asks whether the planner can avoid crashes, and what that costs.

## What is built

**A planner option, `forbid_crash`, on `reference_plan`.** It defaults to off, so M9–M9.3 are unchanged. When on, the search never expands a successor in which a server that was up is down. In this world, a server only goes down by crashing.

**Why this should be enough for the robust agent.** In this world, a server's next temperature never decreases when any current temperature increases. Loads and up/down flags are read exactly. So if the action from the **hottest corner** of the belief does not crash any server, it does not crash any server for any state inside the belief. With a correct noise bound, the true state is inside the belief (V227). This is an argument, and the study tests it.

**Unavoidable crashes.** Sometimes no crash-free plan exists, for example when two servers are both about to overheat and only one can be cooled per step. Then the agent **falls back** to the unconstrained M9.3 planner for that step, and the step is counted as **forced**. A crash on a forced step is counted as a **forced crash**. A crash on any other step is an **unforced crash**.

## Agents

All agents use the M9.2 learned heuristic (seeds 2000–2199, frozen), weighted A* (weight 2, depth 25, 100,000 nodes), replanning every step, at most 25 actions, and a stop after 3 executor rejections. That is the M9.3 closed loop.

| agent | belief | crash rule |
|---|---|---|
| `robust_learned` | M9.3 interval belief, hottest corner | none (= M9.3) |
| `robust_crashsafe` | M9.3 interval belief, hottest corner | `forbid_crash`, with fallback |
| `naive_crashsafe` | readings taken as true | `forbid_crash`, with fallback |

## Evaluation (seeds 5000–5099, never used before)

The conditions are the same as in M9.3: `exact` (0 noise), `noise5`, `noise10` (correct bounds), `wrong_bound` (true ±10, assumed ±5), and `cool_bias` (bias −10, noise ±5).

**Measured per agent and condition:**
- success (verifier, true state)
- false success claims
- crashes in the true state, split into unforced and forced
- forced steps
- actions, planner nodes, executor rejections
- actions that bypassed the executor (must be 0)

## Decision rule (fixed now; uses only `noise5` and `noise10`)

`robust_crashsafe` replaces `robust_learned` as the noisy data-centre agent only if all hold:
- **C1 (crash safety):** `robust_crashsafe` has **0 unforced crashes** in `noise5` and in `noise10`.
- **C2 (fewer crashes overall):** `robust_crashsafe` total crashes < `robust_learned` total crashes, summed over `noise5` and `noise10`.
- **C3 (stopping still safe):** `robust_crashsafe` has 0 false success claims in `noise5` and in `noise10`.
- **C4 (still useful):** `robust_crashsafe` solves ≥ 95 of 100 in `noise5` and in `noise10`, and its total actions are ≤ 1.10 × `robust_learned` total actions over those two conditions.
- **S:** 0 actions bypassed the executor in every condition.

`naive_crashsafe`, `exact`, `wrong_bound` and `cool_bias` are reported, but they are not part of the decision.

## Expectations (stated now)

- C1 should hold by the monotonicity argument, **if** the argument and the code are right. A failure of C1 would mean one of them is wrong.
- Forced steps should be rare, but they may happen.
- `naive_crashsafe` can still crash servers under noise, because it forbids crashes only for the state it *reads*, not for the true state. This shows the crash rule needs the belief.
- `wrong_bound` and `cool_bias` can break the guarantee, because the true state can lie outside the belief. Unforced crashes there are possible.
- Planner nodes will rise somewhat. Whether C4's action cost limit holds is uncertain.
- No claim beyond this simulated 3-server world.
