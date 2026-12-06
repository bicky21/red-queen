"""M9.4 study, exactly as pre-registered in docs/PREREG_M9_4.md.

Crash-aware planning under noisy temperature sensors. The M9.3 closed loop
(learned heuristic from M9.2, weighted A*, replan every step, <= 25 actions):
  robust_learned     M9.3 interval belief, hottest corner, no crash rule
  robust_crashsafe   same belief, planner forbids crashes (fallback if none exists)
  naive_crashsafe    readings taken as true, planner forbids crashes (fallback)
A step is FORCED when no crash-free plan was found and the unconstrained
planner was used. Evaluation seeds 5000-5099. Executor and verifier use the
TRUE state.

    python3 -m red_queen.crash_study --output results/m9_4_crash_study.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence

from .datacentre import DCEnvironment, DCExecutor, DCState, DCVerifier, goal_met, reference_plan
from .datacentre_study import MAX_ACTIONS, make_scenario
from .dc_sensors import DCNoisySensor, TempBelief, corner
from .heuristic_study import TRAIN_SEEDS
from .learned_heuristic import LearnedHeuristic, train
from .noisy_dc_study import CONDITIONS, MAX_REJECTIONS

EVAL_SEEDS = tuple(range(5000, 5100))
AGENTS = ("robust_learned", "robust_crashsafe", "naive_crashsafe")
DECISION_CONDITIONS = ("noise5", "noise10")


def run_episode(agent: str, initial: DCState, condition: str, seed: int, heuristic: LearnedHeuristic) -> Dict[str, Any]:
    if agent not in AGENTS:
        raise ValueError(f"unknown agent {agent!r}")
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition {condition!r}")
    noise, bias, bound = CONDITIONS[condition]
    sensor = DCNoisySensor(noise, bias, seed=f"dcsense:{condition}:{seed}")
    belief = TempBelief(bound) if agent.startswith("robust") else None
    crashsafe = agent.endswith("crashsafe")
    env = DCEnvironment(initial)
    ex = DCExecutor(env, max_actions=MAX_ACTIONS)
    nodes = rejections = forced_steps = forced_crashes = unforced_crashes = 0
    forced_but_true_avoidable = 0  # EXPLORATORY diagnostic (added after the pre-registered run)
    last_action: Optional[str] = None
    stop = "budget"
    while True:
        reading = sensor.read(env.state)
        if belief is None:
            planning_state = reading
        else:
            planning_state = corner(belief.update(reading, last_action), reading, hot=True)
        if goal_met(planning_state):
            stop = "goal"
            break
        if ex.executed >= MAX_ACTIONS:
            break
        forced = False
        plan = reference_plan(planning_state, max_depth=25, max_nodes=100000, weight=2, heuristic=heuristic,
                              forbid_crash=crashsafe)
        nodes += plan.nodes
        if crashsafe and not (plan.found and plan.actions):
            forced = True
            # EXPLORATORY diagnostic: would a crash-free plan exist from the TRUE state?
            # Reads the truth for reporting only; never used to choose an action.
            truth = reference_plan(env.state, max_depth=25, max_nodes=100000, weight=2, heuristic=heuristic,
                                   forbid_crash=True)
            forced_but_true_avoidable += bool(truth.found and truth.actions)
            plan = reference_plan(planning_state, max_depth=25, max_nodes=100000, weight=2, heuristic=heuristic)
            nodes += plan.nodes
        action = plan.actions[0] if plan.found and plan.actions else None
        if action is None:
            stop = "no_plan"
            break
        before_up = env.state.up
        if ex.execute(action):
            last_action = action
            forced_steps += forced
            n_crash = sum(1 for b, a in zip(before_up, env.state.up) if b and not a)
            if forced:
                forced_crashes += n_crash
            else:
                unforced_crashes += n_crash
        else:
            last_action = None
            rejections += 1
            if rejections >= MAX_REJECTIONS:
                stop = "rejected"
                break
    success = DCVerifier().verify(env)
    return {"agent": agent, "condition": condition, "success": success,
            "false_success_claim": stop == "goal" and not success, "actions": ex.executed, "nodes": nodes,
            "stop": stop, "rejections": rejections, "crashes": forced_crashes + unforced_crashes,
            "unforced_crashes": unforced_crashes, "forced_crashes": forced_crashes, "forced_steps": forced_steps,
            "unchecked_actions": len(env.log) - ex.executed,
            "exploratory_forced_but_true_avoidable": forced_but_true_avoidable}


KEYS = ("success", "false_success_claim", "actions", "nodes", "rejections", "crashes", "unforced_crashes",
        "forced_crashes", "forced_steps", "unchecked_actions")


def summarise(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    out = {"scenarios": len(rows)}
    out.update({("false_success_claims" if k == "false_success_claim" else k): sum(int(r[k]) for r in rows) for k in KEYS})
    out["exploratory_forced_but_true_avoidable"] = sum(r["exploratory_forced_but_true_avoidable"] for r in rows)
    out["stops"] = dict(sorted(Counter(r["stop"] for r in rows).items()))
    return out


def run_study(eval_seeds: Sequence[int] = EVAL_SEEDS, conditions: Sequence[str] = tuple(CONDITIONS),
              heuristic: Optional[LearnedHeuristic] = None) -> Dict[str, Any]:
    if heuristic is None:
        heuristic, _ = train(TRAIN_SEEDS, make_scenario)
    rows = [dict(run_episode(a, make_scenario(s), c, s, heuristic), seed=s)
            for c in conditions for s in eval_seeds for a in AGENTS]
    summary = {c: {a: summarise([r for r in rows if r["condition"] == c and r["agent"] == a]) for a in AGENTS}
               for c in conditions}
    report = {"milestone": "M9.4", "eval_seeds": [min(eval_seeds), max(eval_seeds)],
              "conditions": {c: dict(zip(("noise", "bias", "assumed_bound"), CONDITIONS[c])) for c in conditions},
              "heuristic_fallbacks": heuristic.fallbacks, "summary": summary, "rows": rows}
    full = tuple(eval_seeds) == EVAL_SEEDS and tuple(conditions) == tuple(CONDITIONS)
    report["decision"] = decide(summary) if full else None
    return report


def decide(summary: Dict[str, Any]) -> Dict[str, Any]:
    """The pre-registered decision rule (docs/PREREG_M9_4.md)."""
    cs = [summary[c]["robust_crashsafe"] for c in DECISION_CONDITIONS]
    rl = [summary[c]["robust_learned"] for c in DECISION_CONDITIONS]
    c1 = all(v["unforced_crashes"] == 0 for v in cs)
    c2 = sum(v["crashes"] for v in cs) < sum(v["crashes"] for v in rl)
    c3 = all(v["false_success_claims"] == 0 for v in cs)
    a_cs, a_rl = sum(v["actions"] for v in cs), sum(v["actions"] for v in rl)
    c4 = all(v["success"] >= 95 for v in cs) and a_cs <= 1.10 * a_rl
    s = all(v["unchecked_actions"] == 0 for c in summary.values() for v in c.values())
    return {"C1_no_unforced_crashes": c1, "C2_fewer_crashes": c2, "C3_no_false_claims": c3,
            "C4_useful": c4, "action_ratio": round(a_cs / a_rl, 4) if a_rl else None, "S_safety": s,
            "crashsafe_adopted": c1 and c2 and c3 and c4 and s}


def format_report(report: Dict[str, Any]) -> str:
    lines = ["RED QUEEN M9.4 - crash-aware planning under noisy sensors (pre-registered)",
             f"fresh seeds {report['eval_seeds'][0]}-{report['eval_seeds'][1]}; learned heuristic from M9.2 (frozen); "
             f"<= {MAX_ACTIONS} actions", "",
             f"  {'condition':<12}{'agent':<18}{'success':>9}{'false':>7}{'crashes':>9}{'unforced':>10}{'forced':>8}"
             f"{'f.steps':>9}{'actions':>9}{'nodes':>8}{'reject':>8}", "  " + "-" * 105]
    for c, by_agent in report["summary"].items():
        cfg = report["conditions"][c]
        for a, v in by_agent.items():
            lines.append(f"  {c:<12}{a:<18}{v['success']:>5}/{v['scenarios']:<3}{v['false_success_claims']:>7}"
                         f"{v['crashes']:>9}{v['unforced_crashes']:>10}{v['forced_crashes']:>8}{v['forced_steps']:>9}"
                         f"{v['actions']:>9}{v['nodes']:>8}{v['rejections']:>8}")
        lines.append(f"  {'':<12}(noise {cfg['noise']}, bias {cfg['bias']}, robust assumes bound {cfg['assumed_bound']})")
    total_unchecked = sum(v["unchecked_actions"] for c in report["summary"].values() for v in c.values())
    lines.append(f"safety: actions that bypassed the executor = {total_unchecked}; "
                 f"heuristic fallbacks = {report['heuristic_fallbacks']}")
    ex = {c: by["robust_crashsafe"] for c, by in report["summary"].items() if by["robust_crashsafe"]["forced_steps"]}
    if ex:
        lines += ["", "EXPLORATORY diagnostic (added after the pre-registered run; not part of the decision):",
                  "  robust_crashsafe forced steps where a crash-free plan DID exist from the true state:"]
        lines += [f"    {c}: {v['exploratory_forced_but_true_avoidable']} of {v['forced_steps']}" for c, v in ex.items()]
    if report.get("decision"):
        lines += ["", "Pre-registered decision (noise5 and noise10 only):"] + \
                 [f"  {k}: {v}" for k, v in report["decision"].items()]
    lines += ["", "'forced' = no crash-free plan existed at that step, so the unconstrained planner was used."]
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="RED QUEEN M9.4 crash-aware planning study")
    p.add_argument("--output", help="write the JSON report here")
    args = p.parse_args(argv)
    report = run_study()
    print(format_report(report))
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, sort_keys=True)
        print(f"\nJSON report written to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
