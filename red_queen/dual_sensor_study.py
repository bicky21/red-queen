"""M9.5 study, exactly as pre-registered in docs/PREREG_M9_5.md.

Two independent temperature sensors per server. Agents (M9.3/M9.4 closed loop,
M9.2 learned heuristic, hottest-corner planning and stopping):
  single              sensor A only, no crash rule   (= M9.3 adopted agent)
  single_crashsafe    sensor A only, crash rule      (= M9.4)
  dual                sensors A+B (latch fusion), no crash rule
  dual_crashsafe      sensors A+B (latch fusion), crash rule
Evaluation seeds 6000-6099. Executor and verifier use the TRUE state.

    python3 -m red_queen.dual_sensor_study --output results/m9_5_dual_sensor_study.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence

from .datacentre import DCEnvironment, DCExecutor, DCState, DCVerifier, goal_met, reference_plan
from .datacentre_study import MAX_ACTIONS, make_scenario
from .dc_sensors import DCNoisySensor, DualTempBelief, TempBelief, corner
from .heuristic_study import TRAIN_SEEDS
from .learned_heuristic import LearnedHeuristic, train
from .noisy_dc_study import MAX_REJECTIONS

EVAL_SEEDS = tuple(range(6000, 6100))
AGENTS = ("single", "single_crashsafe", "dual", "dual_crashsafe")
# name: ((noise A, bias A), (noise B, bias B), assumed bound)
CONDITIONS = {
    "exact": ((0, 0), (0, 0), 0),
    "noise5": ((5, 0), (5, 0), 5),
    "noise10": ((10, 0), (10, 0), 10),
    "wrong_bound": ((10, 0), (10, 0), 5),
    "A_cool_bias": ((5, -10), (5, 0), 5),
    "common_cool_bias": ((5, -10), (5, -10), 5),
}
DECISION_CONDITIONS = ("noise5", "noise10")


def run_episode(agent: str, initial: DCState, condition: str, seed: int, heuristic: LearnedHeuristic,
                trace: Optional[list] = None) -> Dict[str, Any]:
    """One closed-loop episode. If `trace` is a list, (true temps, belief box, latched) are appended."""
    if agent not in AGENTS:
        raise ValueError(f"unknown agent {agent!r}")
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition {condition!r}")
    (na, ba), (nb, bb), bound = CONDITIONS[condition]
    dual = agent.startswith("dual")
    crashsafe = agent.endswith("crashsafe")
    sensor_a = DCNoisySensor(na, ba, seed=f"dcsense:{condition}:{seed}")
    sensor_b = DCNoisySensor(nb, bb, seed=f"dcsenseB:{condition}:{seed}") if dual else None
    belief = DualTempBelief(bound) if dual else TempBelief(bound)
    env = DCEnvironment(initial)
    ex = DCExecutor(env, max_actions=MAX_ACTIONS)
    nodes = rejections = forced_steps = forced_crashes = unforced_crashes = 0
    last_action: Optional[str] = None
    stop = "budget"
    while True:
        reading_a = sensor_a.read(env.state)
        if dual:
            box = belief.update_pair(reading_a, sensor_b.read(env.state), last_action)
        else:
            box = belief.update(reading_a, last_action)
        planning_state = corner(box, reading_a, hot=True)
        if trace is not None:
            trace.append((env.state.temps, tuple(box), getattr(belief, "latched", False)))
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
            "disagreements": belief.disagreements if dual else 0, "alerts": belief.alerts,
            "unchecked_actions": len(env.log) - ex.executed}


KEYS = ("success", "false_success_claim", "actions", "nodes", "rejections", "crashes", "unforced_crashes",
        "forced_crashes", "forced_steps", "disagreements", "alerts", "unchecked_actions")


def summarise(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"scenarios": len(rows)}
    out.update({("false_success_claims" if k == "false_success_claim" else k): sum(int(r[k]) for r in rows) for k in KEYS})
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
    report = {"milestone": "M9.5", "eval_seeds": [min(eval_seeds), max(eval_seeds)],
              "conditions": {c: {"sensor_a": list(CONDITIONS[c][0]), "sensor_b": list(CONDITIONS[c][1]),
                                 "assumed_bound": CONDITIONS[c][2]} for c in conditions},
              "heuristic_fallbacks": heuristic.fallbacks, "summary": summary, "rows": rows}
    full = tuple(eval_seeds) == EVAL_SEEDS and tuple(conditions) == tuple(CONDITIONS)
    report["decision"] = decide(summary) if full else None
    return report


def decide(summary: Dict[str, Any]) -> Dict[str, Any]:
    """The pre-registered decision rule (docs/PREREG_M9_5.md)."""
    dc = [summary[c]["dual_crashsafe"] for c in DECISION_CONDITIONS]
    sg = [summary[c]["single"] for c in DECISION_CONDITIONS]
    d1 = sum(v["crashes"] for v in dc) < sum(v["crashes"] for v in sg)
    d2 = all(v["false_success_claims"] == 0 and v["unforced_crashes"] == 0 for v in dc)
    a_dc, a_sg = sum(v["actions"] for v in dc), sum(v["actions"] for v in sg)
    d3 = all(v["success"] >= 95 for v in dc) and a_dc <= 1.10 * a_sg
    d4 = (summary["A_cool_bias"]["dual_crashsafe"]["false_success_claims"]
          < summary["A_cool_bias"]["single"]["false_success_claims"])
    s = all(v["unchecked_actions"] == 0 for c in summary.values() for v in c.values())
    return {"D1_fewer_crashes": d1, "D2_still_safe": d2, "D3_useful": d3,
            "action_ratio": round(a_dc / a_sg, 4) if a_sg else None, "D4_one_biased_sensor": d4,
            "S_safety": s, "dual_crashsafe_adopted": d1 and d2 and d3 and d4 and s}


def format_report(report: Dict[str, Any]) -> str:
    lines = ["RED QUEEN M9.5 - two temperature sensors per server (pre-registered)",
             f"fresh seeds {report['eval_seeds'][0]}-{report['eval_seeds'][1]}; learned heuristic from M9.2 (frozen); "
             f"<= {MAX_ACTIONS} actions", "",
             f"  {'condition':<17}{'agent':<18}{'success':>9}{'false':>7}{'crashes':>9}{'unforced':>10}{'forced':>8}"
             f"{'actions':>9}{'nodes':>8}{'reject':>8}{'disagree':>10}", "  " + "-" * 111]
    for c, by_agent in report["summary"].items():
        cfg = report["conditions"][c]
        for a, v in by_agent.items():
            lines.append(f"  {c:<17}{a:<18}{v['success']:>5}/{v['scenarios']:<3}{v['false_success_claims']:>7}"
                         f"{v['crashes']:>9}{v['unforced_crashes']:>10}{v['forced_crashes']:>8}"
                         f"{v['actions']:>9}{v['nodes']:>8}{v['rejections']:>8}{v['disagreements']:>10}")
        lines.append(f"  {'':<17}(A noise/bias {cfg['sensor_a']}, B noise/bias {cfg['sensor_b']}, "
                     f"bound assumed {cfg['assumed_bound']})")
    total_unchecked = sum(v["unchecked_actions"] for c in report["summary"].values() for v in c.values())
    lines.append(f"safety: actions that bypassed the executor = {total_unchecked}; "
                 f"heuristic fallbacks = {report['heuristic_fallbacks']}")
    if report.get("decision"):
        lines += ["", "Pre-registered decision:"] + [f"  {k}: {v}" for k, v in report["decision"].items()]
    lines += ["", "'disagree' = steps where the two sensors' boxes did not overlap (belief latched to the hull)."]
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="RED QUEEN M9.5 two-sensor study")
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
