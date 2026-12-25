import os
import unittest

from red_queen.datacentre import DCState
from red_queen.datacentre_study import make_scenario
from red_queen.dc_sensors import DualTempBelief, TempBelief, hull_boxes
from red_queen.dual_sensor_study import (AGENTS, CONDITIONS, DECISION_CONDITIONS, EVAL_SEEDS, decide, format_report,
                                         run_episode, run_study)
from red_queen.learned_heuristic import LearnedHeuristic

H = LearnedHeuristic([0.6, 0.6, 0.56, 0.66, 0.9, 0.75, 0.03, 0.03])
L, U = (40, 40, 40), (True, True, True)


class TestDualBelief(unittest.TestCase):
    def test_hull(self):
        self.assertEqual(hull_boxes([(1, 3), (5, 6)], [(2, 9), (0, 4)]), [(1, 9), (0, 6)])

    def test_intersection_narrower_than_single(self):
        single = TempBelief(5).update(DCState((50, 50, 50), L, U, 120), None)
        dual = DualTempBelief(5).update_pair(DCState((50, 50, 50), L, U, 120), DCState((54, 47, 50), L, U, 120), None)
        for (slo, shi), (dlo, dhi) in zip(single, dual):
            self.assertLessEqual(dhi - dlo, shi - slo)
        self.assertEqual(dual[0], (49, 55))

    def test_disagreement_latches_to_hull(self):
        b = DualTempBelief(2)
        b.update_pair(DCState((50, 50, 50), L, U, 120), DCState((50, 50, 50), L, U, 120), None)
        box = b.update_pair(DCState((40, 50, 50), L, U, 120), DCState((60, 50, 50), L, U, 120), "wait")
        self.assertTrue(b.latched)
        self.assertEqual(b.disagreements, 1)
        self.assertEqual(box[0], (38, 62))  # reset to the hull, not the old belief

    def test_digital_mismatch_refused(self):
        with self.assertRaises(ValueError):
            DualTempBelief(5).update_pair(DCState((50,), (40,), (True,), 40), DCState((50,), (40,), (False,), 40), None)


class TestStudy(unittest.TestCase):
    def test_design(self):
        self.assertEqual(EVAL_SEEDS, tuple(range(6000, 6100)))
        self.assertEqual(AGENTS, ("single", "single_crashsafe", "dual", "dual_crashsafe"))
        self.assertEqual(DECISION_CONDITIONS, ("noise5", "noise10"))
        self.assertEqual(CONDITIONS["A_cool_bias"], ((5, -10), (5, 0), 5))
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.assertTrue(os.path.exists(os.path.join(root, "docs", "PREREG_M9_5.md")))

    def test_exact_all_agents_same_outcome(self):
        outs = {a: run_episode(a, make_scenario(6001), "exact", 6001, H) for a in AGENTS}
        self.assertEqual(len({(o["success"], o["actions"], o["crashes"]) for o in outs.values()}), 1)

    def test_episode_fields(self):
        r = run_episode("dual_crashsafe", make_scenario(6002), "A_cool_bias", 6002, H)
        self.assertEqual(r["crashes"], r["forced_crashes"] + r["unforced_crashes"])
        self.assertEqual(r["unchecked_actions"], 0)
        self.assertEqual(run_episode("single", make_scenario(6002), "A_cool_bias", 6002, H)["disagreements"], 0)
        with self.assertRaises(ValueError):
            run_episode("bogus", make_scenario(6000), "exact", 6000, H)
        with self.assertRaises(ValueError):
            run_episode("dual", make_scenario(6000), "bogus", 6000, H)

    def test_small_study(self):
        rep = run_study(eval_seeds=(6000,), conditions=("exact", "noise5"), heuristic=H)
        self.assertIsNone(rep["decision"])
        self.assertIn("disagree", format_report(rep))

    def test_decide(self):
        def v(**kw):
            base = {"success": 100, "false_success_claims": 0, "crashes": 3, "unforced_crashes": 0, "actions": 100,
                    "unchecked_actions": 0}
            base.update(kw)
            return base
        summary = {c: {"single": v(), "single_crashsafe": v(), "dual": v(), "dual_crashsafe": v(crashes=1)}
                   for c in DECISION_CONDITIONS}
        summary["A_cool_bias"] = {a: v(false_success_claims=5) for a in AGENTS}
        summary["A_cool_bias"]["dual_crashsafe"] = v(false_success_claims=0)
        self.assertTrue(decide(summary)["dual_crashsafe_adopted"])
        summary["noise5"]["dual_crashsafe"]["false_success_claims"] = 1
        self.assertFalse(decide(summary)["D2_still_safe"])
        summary["noise5"]["dual_crashsafe"]["false_success_claims"] = 0
        summary["A_cool_bias"]["dual_crashsafe"]["false_success_claims"] = 5
        self.assertFalse(decide(summary)["D4_one_biased_sensor"])


if __name__ == "__main__":
    unittest.main()
