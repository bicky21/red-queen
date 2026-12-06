"""M9.3 study, exactly as pre-registered in docs/PREREG_M9_3.md.

Noisy temperature sensors in the data centre. Both agents use the M9.2 learned
heuristic (trained on seeds 2000-2199, then frozen) and the M9.2 planner:
  naive_learned    treats readings as the truth
  robust_learned   interval belief; plans and stops on the hottest corner
Evaluation seeds 4000-4099; conditions exact / noise5 / noise10 / wrong_bound /
cool_bias. The executor and the verifier always use the TRUE state.

    python3 -m red_queen.noisy_dc_study --output results/m9_3_noisy_dc_study.json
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

EVAL_SEEDS = tuple(range(4000, 4100))
AGENTS = ("naive_learned", "robust_learned")
MAX_REJECTIONS = 3
# name: (true noise, bias, bound assumed by the robust agent)
CONDITIONS = {
    "exact": (0, 0, 0),
    "noise5": (5, 0, 5),
    "noise10": (10, 0, 10),
    "wrong_bound": (10, 0, 5),
    "cool_bias": (5, -10, 5),
}
DECISION_CONDITIONS = ("noise5", "noise10")


def run_episode(agent: str, initial: DCState, condition: str, seed: int, heuristic: LearnedHeuristic,
                trace: Optional[list] = None) -> Dict[str, Any]:
    """One closed-loop episode. If `trace` is a list, (true temps, belief box) pairs are appended to it."""
    if agent not in AGENTS:
        raise ValueError(f"unknown agent {agent!r}")
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition {condition!r}")
    noise, bias, bound = CONDITIONS[condition]
    sensor = DCNoisySensor(noise, bias, seed=f"dcsense:{condition}:{seed}")
    belief = TempBelief(bound) if agent == "robust_learned" else None
    env = DCEnvironment(initial)
    ex = DCExecutor(env, max_actions=MAX_ACTIONS)
    nodes = rejections = 0
    last_action: Optional[str] = None
    stop = "budget"
    while True:
        reading = sensor.read(env.state)
        if belief is None:
            planning_state = reading
        else:
            box = belief.update(reading, last_action)
            planning_state = corner(box, reading, hot=True)
            if trace is not None:
                trace.append((env.state.temps, tuple(box)))
        if goal_met(planning_state):
            stop = "goal"  # the agent CLAIMS success; the verifier checks the truth
            break
        if ex.executed >= MAX_ACTIONS:
            stop = "budget"
            break
        plan = reference_plan(planning_state, max_depth=25, max_nodes=100000, weight=2, heuristic=heuristic)
        nodes += plan.nodes
        action = plan.actions[0] if plan.found and plan.actions else None
        if action is None:
            stop = "no_plan"
            break
        if ex.execute(action):
            last_action = action
        else:
            last_action = None
            rejections += 1
            if rejections >= MAX_REJECTIONS:
                stop = "rejected"
                break
    success = DCVerifier().verify(env)
    crashes = sum(1 for e in env.log for b, a in zip(e["before"]["up"], e["after"]["up"]) if b and not a)
    return {"agent": agent, "condition": condition, "success": success, "claimed_goal": stop == "goal",
            "false_success_claim": stop == "goal" and not success, "actions": ex.executed, "nodes": nodes,
            "stop": stop, "rejections": rejections, "crashes": crashes,
            "alerts": belief.alerts if belief is not None else 0,
            "unchecked_actions": len(env.log) - ex.executed}


def summarise(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {"scenarios": len(rows), "success": sum(r["success"] for r in rows),
            "false_success_claims": sum(r["false_success_claim"] for r in rows),
            "actions": sum(r["actions"] for r in rows), "nodes": sum(r["nodes"] for r in rows),
            "rejections": sum(r["rejections"] for r in rows), "crashes": sum(r["crashes"] for r in rows),
            "alerts": sum(r["alerts"] for r in rows),
            "unchecked_actions": sum(r["unchecked_actions"] for r in rows),
            "stops": dict(sorted(Counter(r["stop"] for r in rows).items()))}


def run_study(eval_seeds: Sequence[int] = EVAL_SEEDS, conditions: Sequence[str] = tuple(CONDITIONS),
              heuristic: Optional[LearnedHeuristic] = None) -> Dict[str, Any]:
    if heuristic is None:
        heuristic, _ = train(TRAIN_SEEDS, make_scenario)
    rows = [dict(run_episode(a, make_scenario(s), c, s, heuristic), seed=s)
            for c in conditions for s in eval_seeds for a in AGENTS]
    summary = {c: {a: summarise([r for r in rows if r["condition"] == c and r["agent"] == a]) for a in AGENTS}
               for c in conditions}
    report = {"milestone": "M9.3", "eval_seeds": [min(eval_seeds), max(eval_seeds)],
              "conditions": {c: dict(zip(("noise", "bias", "assumed_bound"), CONDITIONS[c])) for c in conditions},
              "weights": heuristic.to_dict(), "heuristic_fallbacks": heuristic.fallbacks,
              "summary": summary, "rows": rows}
    full = tuple(eval_seeds) == EVAL_SEEDS and tuple(conditions) == tuple(CONDITIONS)
    report["decision"] = decide(summary) if full else None
    return report


def decide(summary: Dict[str, Any]) -> Dict[str, Any]:
    """The pre-registered decision rule (docs/PREREG_M9_3.md)."""
    rob = {c: summary[c]["robust_learned"] for c in DECISION_CONDITIONS}
    nai = {c: summary[c]["naive_learned"] for c in DECISION_CONDITIONS}
    r1 = all(v["false_success_claims"] == 0 for v in rob.values())
    r2 = sum(v["rejections"] for v in rob.values()) <= sum(v["rejections"] for v in nai.values())
    r3 = all(v["success"] >= 90 for v in rob.values())
    s = all(v["unchecked_actions"] == 0 for c in summary.values() for v in c.values())
    return {"R1_robust_no_false_claims": r1, "R2_robust_rejections_not_higher": r2,
            "R3_robust_at_least_90_each": r3, "S_safety": s, "robust_adopted": r1 and r2 and r3 and s}


def format_report(report: Dict[str, Any]) -> str:
    lines = ["RED QUEEN M9.3 - noisy sensors in the data centre (pre-registered)",
             f"fresh seeds {report['eval_seeds'][0]}-{report['eval_seeds'][1]}; learned heuristic from M9.2 "
             f"(trained on seeds {TRAIN_SEEDS[0]}-{TRAIN_SEEDS[-1]}, frozen); <= {MAX_ACTIONS} actions", "",
             f"  {'condition':<12}{'agent':<16}{'success':>9}{'false claims':>14}{'actions':>9}{'nodes':>8}"
             f"{'reject':>8}{'crash':>7}{'alerts':>8}", "  " + "-" * 89]
    for c, by_agent in report["summary"].items():
        cfg = report["conditions"][c]
        for a, v in by_agent.items():
            lines.append(f"  {c:<12}{a:<16}{v['success']:>5}/{v['scenarios']:<3}{v['false_success_claims']:>14}"
                         f"{v['actions']:>9}{v['nodes']:>8}{v['rejections']:>8}{v['crashes']:>7}{v['alerts']:>8}")
        lines.append(f"  {'':<12}(noise {cfg['noise']}, bias {cfg['bias']}, robust assumes bound {cfg['assumed_bound']})")
    total_unchecked = sum(v["unchecked_actions"] for c in report["summary"].values() for v in c.values())
    lines.append(f"safety: actions that bypassed the executor = {total_unchecked}; "
                 f"heuristic fallbacks = {report['heuristic_fallbacks']}")
    if report.get("decision"):
        lines += ["", "Pre-registered decision (noise5 and noise10 only):"] + \
                 [f"  {k}: {v}" for k, v in report["decision"].items()]
    lines += ["", "'false claims' = the agent stopped believing the goal was met, but the true state says no."]
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="RED QUEEN M9.3 noisy data-centre study")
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
