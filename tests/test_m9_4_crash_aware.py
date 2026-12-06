import os
import unittest

from red_queen.crash_study import AGENTS, DECISION_CONDITIONS, EVAL_SEEDS, decide, format_report, run_episode, run_study
from red_queen.datacentre import DCState, crashed, reference_plan, step
from red_queen.datacentre_study import make_scenario
from red_queen.learned_heuristic import LearnedHeuristic

H = LearnedHeuristic([0.6, 0.6, 0.56, 0.66, 0.9, 0.75, 0.03, 0.03])


class TestCrashRule(unittest.TestCase):
    def test_crashed(self):
        a = DCState((50, 89, 50), (40, 100, 0), (True, True, True), 140)
        b = step(a, "wait")  # 89 + 5 - 2 = 92 -> crash
        self.assertTrue(crashed(a, b))
        self.assertFalse(crashed(a, a))
        self.assertFalse(crashed(DCState((50,), (0,), (False,), 0), DCState((50,), (0,), (True,), 0)))

    def test_forbid_crash_avoids_crash_plan(self):
        s = DCState((50, 89, 50), (40, 80, 0), (True, True, True), 120)
        self.assertTrue(crashed(s, step(s, "wait")))  # doing nothing would crash server 1
        plan = reference_plan(s, forbid_crash=True)
        self.assertTrue(plan.found)
        cur = s
        for a in plan.actions:
            nxt = step(cur, a)
            self.assertFalse(crashed(cur, nxt))
            cur = nxt

    def test_default_unchanged(self):
        s = make_scenario(1000)
        a, b = reference_plan(s), reference_plan(s, forbid_crash=False)
        self.assertEqual((a.actions, a.nodes), (b.actions, b.nodes))

    def test_unavoidable_crash_gives_no_plan(self):
        # both servers about to overheat; cooling one spills heat onto the other.
        # Solvable by letting one crash, but not crash-free.
        s = DCState((95, 95), (40, 40), (True, True), 80)
        self.assertTrue(reference_plan(s).found)
        self.assertFalse(reference_plan(s, forbid_crash=True).found)


class TestStudy(unittest.TestCase):
    def test_design(self):
        self.assertEqual(EVAL_SEEDS, tuple(range(5000, 5100)))
        self.assertEqual(AGENTS, ("robust_learned", "robust_crashsafe", "naive_crashsafe"))
        self.assertEqual(DECISION_CONDITIONS, ("noise5", "noise10"))
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.assertTrue(os.path.exists(os.path.join(root, "docs", "PREREG_M9_4.md")))

    def test_episode_accounting(self):
        for agent in AGENTS:
            r = run_episode(agent, make_scenario(5001), "noise10", 5001, H)
            self.assertEqual(r["crashes"], r["forced_crashes"] + r["unforced_crashes"])
            self.assertEqual(r["unchecked_actions"], 0)
            self.assertLessEqual(r["actions"], 25)
            if agent == "robust_learned":
                self.assertEqual(r["forced_steps"], 0)
        with self.assertRaises(ValueError):
            run_episode("bogus", make_scenario(5000), "exact", 5000, H)
        with self.assertRaises(ValueError):
            run_episode("robust_learned", make_scenario(5000), "bogus", 5000, H)

    def test_small_study(self):
        rep = run_study(eval_seeds=(5000, 5001), conditions=("exact", "noise5"), heuristic=H)
        self.assertIsNone(rep["decision"])
        self.assertIn("forced", format_report(rep))

    def test_decide(self):
        base = {"success": 100, "false_success_claims": 0, "crashes": 3, "unforced_crashes": 3, "actions": 100,
                "unchecked_actions": 0}
        safe = dict(base, crashes=1, unforced_crashes=0)
        summary = {c: {"robust_learned": dict(base), "robust_crashsafe": dict(safe), "naive_crashsafe": dict(base)}
                   for c in DECISION_CONDITIONS}
        self.assertTrue(decide(summary)["crashsafe_adopted"])
        summary["noise5"]["robust_crashsafe"]["unforced_crashes"] = 1
        self.assertFalse(decide(summary)["C1_no_unforced_crashes"])
        summary["noise5"]["robust_crashsafe"].update(unforced_crashes=0, crashes=3)
        summary["noise10"]["robust_crashsafe"]["crashes"] = 3
        self.assertFalse(decide(summary)["C2_fewer_crashes"])


if __name__ == "__main__":
    unittest.main()
