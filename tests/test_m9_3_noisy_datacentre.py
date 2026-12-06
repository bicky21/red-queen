import os
import unittest

from red_queen.datacentre import DCState, step
from red_queen.datacentre_study import make_scenario
from red_queen.dc_sensors import DCNoisySensor, TempBelief, corner, observation_box
from red_queen.learned_heuristic import LearnedHeuristic
from red_queen.noisy_dc_study import (AGENTS, CONDITIONS, DECISION_CONDITIONS, EVAL_SEEDS, decide, format_report,
                                      run_episode, run_study)

# a fixed, hand-made heuristic keeps these tests fast (no training)
H = LearnedHeuristic([0.6, 0.6, 0.56, 0.66, 0.9, 0.75, 0.03, 0.03])


class TestSensor(unittest.TestCase):
    def test_bounded_and_digital_exact(self):
        st = DCState((50, 2, 99), (40, 40, 40), (True, True, True), 120)
        s = DCNoisySensor(5, 0, seed="t")
        for _ in range(50):
            r = s.read(st)
            self.assertTrue(all(abs(a - b) <= 5 for a, b in zip(r.temps, st.temps)))
            self.assertTrue(all(0 <= t <= 100 for t in r.temps))
            self.assertEqual((r.loads, r.up, r.demand), (st.loads, st.up, st.demand))

    def test_bias_and_zero_noise(self):
        st = DCState((50, 60, 5), (40, 40, 40), (True, True, True), 120)
        self.assertEqual(DCNoisySensor(0, -10).read(st).temps, (40, 50, 0))
        self.assertEqual(DCNoisySensor().read(st).temps, st.temps)

    def test_invalid(self):
        for kw in ({"noise": -1}, {"noise": 60}, {"bias": 51}, {"noise": 1.5}, {"bias": True}):
            with self.assertRaises(ValueError):
                DCNoisySensor(**kw)


class TestBelief(unittest.TestCase):
    def test_box_and_corner(self):
        r = DCState((50, 98, 1), (40, 40, 40), (True, True, True), 120)
        box = observation_box(r, 5)
        self.assertEqual(box, [(45, 55), (93, 100), (0, 6)])
        self.assertEqual(corner(box, r, hot=True).temps, (55, 100, 6))
        with self.assertRaises(ValueError):
            observation_box(r, -1)

    def test_predict_and_intersect_narrows(self):
        st = DCState((50, 50, 50), (40, 40, 40), (True, True, True), 120)
        b = TempBelief(5)
        b.update(DCState((54, 46, 50), st.loads, st.up, st.demand), None)
        nxt = step(st, "cool:0")  # true (35, 55, 55)
        box = b.update(DCState((31, 59, 55), nxt.loads, nxt.up, nxt.demand), "cool:0")
        for t, (lo, hi) in zip(nxt.temps, box):
            self.assertTrue(lo <= t <= hi)
        self.assertLess(box[0][1] - box[0][0], 10)  # narrower than one observation box
        self.assertEqual(b.alerts, 0)

    def test_inconsistent_reading_raises_alert(self):
        st = DCState((50, 50, 50), (40, 40, 40), (True, True, True), 120)
        b = TempBelief(2)
        b.update(st, None)
        box = b.update(DCState((80, 50, 50), st.loads, st.up, st.demand), "wait")
        self.assertEqual(b.alerts, 1)
        self.assertEqual(box[0], (78, 82))  # reset to the observation


class TestStudy(unittest.TestCase):
    def test_design(self):
        self.assertEqual(EVAL_SEEDS, tuple(range(4000, 4100)))
        self.assertEqual(DECISION_CONDITIONS, ("noise5", "noise10"))
        self.assertEqual(CONDITIONS["wrong_bound"], (10, 0, 5))
        self.assertEqual(CONDITIONS["cool_bias"], (5, -10, 5))
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.assertTrue(os.path.exists(os.path.join(root, "docs", "PREREG_M9_3.md")))

    def test_exact_agents_identical(self):
        for seed in (4000, 4001, 4002):
            a = run_episode("naive_learned", make_scenario(seed), "exact", seed, H)
            b = run_episode("robust_learned", make_scenario(seed), "exact", seed, H)
            self.assertEqual({k: v for k, v in a.items() if k != "agent"}, {k: v for k, v in b.items() if k != "agent"})

    def test_episode_fields_and_errors(self):
        r = run_episode("robust_learned", make_scenario(4005), "noise10", 4005, H)
        self.assertEqual(r["unchecked_actions"], 0)
        self.assertLessEqual(r["actions"], 25)
        self.assertEqual(r["false_success_claim"], r["claimed_goal"] and not r["success"])
        with self.assertRaises(ValueError):
            run_episode("bogus", make_scenario(4000), "exact", 4000, H)
        with self.assertRaises(ValueError):
            run_episode("naive_learned", make_scenario(4000), "bogus", 4000, H)

    def test_trace_records_truth_inside_belief(self):
        trace = []
        run_episode("robust_learned", make_scenario(4003), "noise5", 4003, H, trace=trace)
        self.assertTrue(trace)
        for temps, box in trace:
            self.assertTrue(all(lo <= t <= hi for t, (lo, hi) in zip(temps, box)))

    def test_small_study_has_no_decision(self):
        rep = run_study(eval_seeds=(4000, 4001), conditions=("exact", "noise5"), heuristic=H)
        self.assertIsNone(rep["decision"])
        self.assertEqual(set(rep["summary"]), {"exact", "noise5"})
        self.assertEqual(set(rep["summary"]["noise5"]), set(AGENTS))
        self.assertIn("false claims", format_report(rep))

    def test_decide(self):
        good = {"success": 95, "false_success_claims": 0, "rejections": 0, "unchecked_actions": 0}
        naive = {"success": 90, "false_success_claims": 4, "rejections": 2, "unchecked_actions": 0}
        summary = {c: {"naive_learned": dict(naive), "robust_learned": dict(good)} for c in DECISION_CONDITIONS}
        self.assertTrue(decide(summary)["robust_adopted"])
        summary["noise10"]["robust_learned"]["false_success_claims"] = 1
        self.assertFalse(decide(summary)["robust_adopted"])
        summary["noise10"]["robust_learned"].update(false_success_claims=0, success=89)
        self.assertFalse(decide(summary)["R3_robust_at_least_90_each"])


if __name__ == "__main__":
    unittest.main()
