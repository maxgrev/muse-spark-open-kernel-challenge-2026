"""Tests for the Nov 13 refit: frontier rule, regimes, data, anchored forecasts, old fit still callable.
Run: cd serving && python3 -m unittest discover -s sim/tests -t .
"""

import json
import math
import os
import unittest

from sim import frontier as F
from sim import score as S
from sim.data import JUDGE_FRONTIER, KV, LOADS, OURS, STOCK_RUNGS


def rungs(job):
    return {u: (OURS[(job, u)]["tok"], OURS[(job, u)]["e2e"]) for u in LOADS}


class FrontierRule(unittest.TestCase):
    def test_reproduces_judge_ratios_within_pairing_gap(self):
        # The judge pairs repetitions; from the rung summaries the rule lands within 1.1% on a ratio, 0.4% on the score.
        for job in ("A", "D5T1"):
            score, ratios = F.frontier(rungs(job))
            j = JUDGE_FRONTIER[job]
            for u in LOADS:
                self.assertAlmostEqual(ratios[u] / j["ratio"][u], 1.0, delta=0.011, msg=f"{job} {u}u")
            self.assertAlmostEqual(score / j["score"], 1.0, delta=0.004)

    def test_capped_readings_are_exact(self):
        # Below our slowest rung the judge reads that rung's tok/s; exact in both runs.
        _, r = F.frontier(rungs("D5T1"))
        self.assertAlmostEqual(r[16] * STOCK_RUNGS[16]["tok"], 28741.0, places=1)
        self.assertAlmostEqual(r[32] * STOCK_RUNGS[32]["tok"], 28741.0, places=1)
        _, r = F.frontier(rungs("A"))
        self.assertAlmostEqual(r[32] * STOCK_RUNGS[32]["tok"], 16636.4, places=1)

    def test_same_function_as_score_py(self):
        o = rungs("D5T1")
        s1, r1 = F.frontier(o)
        s2, r2 = S.frontier(o)
        self.assertAlmostEqual(s1, s2, places=9)

    def test_regimes_today(self):
        reg = F.regimes(rungs("D5T1"))
        self.assertEqual([r for r, _ in reg[1]["rungs"]], [4, 1])
        self.assertEqual([r for r, _ in reg[4]["rungs"]], [16, 4])
        self.assertEqual(reg[16]["rungs"], [(32, 1.0)])
        self.assertTrue(reg[16]["capped"] and reg[32]["capped"])
        self.assertAlmostEqual(reg[1]["rungs"][0][1], 0.649, places=2)

    def test_regimes_nov12_one_user_read_mostly_from_one_user_rung(self):
        reg = F.regimes(rungs("A"))
        self.assertEqual([r for r, _ in reg[1]["rungs"]], [4, 1])
        self.assertGreater(reg[1]["rungs"][1][1], 0.8)

    def test_weights_sum_to_one_and_32_user_rung_is_half(self):
        w = F.weights(rungs("D5T1"))
        self.assertAlmostEqual(sum(w.values()), 1.0, places=9)
        self.assertAlmostEqual(w[32], 0.5, places=6)

    def test_weights_match_finite_difference(self):
        o = rungs("D5T1")
        s0, _ = F.frontier(o)
        w = F.weights(o)
        for u in LOADS:
            o2 = dict(o)
            o2[u] = (o[u][0] * 1.001, o[u][1])
            s1, _ = F.frontier(o2)
            self.assertAlmostEqual(math.log(s1 / s0) / math.log(1.001), w[u], delta=0.004)

    def test_bad_version(self):
        with self.assertRaises(ValueError):
            F.frontier(rungs("D5T1"), version="v9")


class Data(unittest.TestCase):
    def test_nov13_rungs_match_judge_file(self):
        p = os.path.join(os.path.dirname(__file__), "..", "..", "patches", "runs",
                         "patch_D5GSznR2T1.6b003ad54ac64013.json")
        if not os.path.exists(p):
            self.skipTest("judge file not present")
        res = json.load(open(p))["result"]
        for x in res["rungs"]:
            o = OURS[("D5T1", x["concurrency"])]
            self.assertEqual(o["tok"], x["tok_s_per_gpu"])
            self.assertEqual(o["e2e"], x["tok_s_per_user_e2e"])
            self.assertEqual(o["p50"], x["tok_s_per_user_p50"])
            self.assertEqual(o["acc"], x["acceptance"])
        self.assertEqual(res["frontier"]["score"], JUDGE_FRONTIER["D5T1"]["score"])

    def test_old_constants_unchanged(self):
        self.assertEqual(S.SCORE_MEASURED, 1.2826)
        self.assertEqual(S.OURS[1]["tok"], OURS[("A", 1)]["tok"])
        self.assertEqual(S.STOCK[4], (STOCK_RUNGS[4]["tok"], STOCK_RUNGS[4]["e2e"]))
        self.assertEqual(S.OURS_KV, KV["A_sr2m"])


class OldFit(unittest.TestCase):
    def test_old_fit_forecast_reproduced(self):
        # `--fit nov12` must give the Nov 13 morning forecast: 2.1205 raw, ratios 1.915 / 2.007 / 2.336 / 2.253.
        fit = S.load_fit()
        p = S.build_params(fit, chunk=0.585, later=1.0, dec=(0.79, 0.81, 0.77, 0.76), kv=3_400_000)
        s, r = S.score_of(S.run_build(p, acc_by_load=S.ACC_OURS))
        self.assertAlmostEqual(s, 2.1205, delta=0.002)
        self.assertAlmostEqual(r[1], 1.9149, delta=0.003)
        self.assertAlmostEqual(r[32], 2.2525, delta=0.003)


if __name__ == "__main__":
    unittest.main()


class Engine(unittest.TestCase):
    def test_client_gap_zero_is_old_model(self):
        from sim.engine import Sim
        from sim.metrics import summarize
        from sim.params import Params
        from sim.workload import Load
        a = summarize(Sim(Params(), Load.judge(4)).run())
        b = summarize(Sim(Params(client_gap=0.0), Load.judge(4)).run())
        self.assertEqual(a["wall_s"], b["wall_s"])

    def test_client_gap_serial_slows_a_round_of_users(self):
        from sim.engine import Sim
        from sim.metrics import summarize
        from sim.params import Params
        from sim.workload import Load
        a = summarize(Sim(Params(), Load(users=8, convs_per_slot=1, turns=4)).run())
        b = summarize(Sim(Params(client_gap=0.05), Load(users=8, convs_per_slot=1, turns=4)).run())
        self.assertGreater(b["wall_s"], a["wall_s"])

    def test_stagger_lowers_first_turn_p90_of_a_burst(self):
        from sim.fit import simulate
        from sim.params import fitted
        a = simulate(fitted(), 16, stagger=0.0)
        b = simulate(fitted(), 16, stagger=0.5)
        self.assertLess(b["ttft_first_p90_s"], a["ttft_first_p90_s"])


@unittest.skipUnless(os.path.exists(os.path.join(os.path.dirname(__file__), "..", "fitted_nov13.json")),
                     "no Nov 13 fit file")
class Nov13Fit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from sim import forecast2 as FC
        from sim import refit2 as R
        R.SEEDS = (1, 2)
        cls.FC, cls.R = FC, R
        cls.th = FC.load_theta()
        cls.base = FC.simulate_all(cls.th)  # same seeds as forecast(): the base cancels exactly

    def test_decode_steps_pin_tok_at_scored_rungs(self):
        # the fit solves each step so simulated tok/s equals the judge's (within the solver's 0.3% and seed noise)
        for u in LOADS:
            o = OURS[("D5T1", u)]
            self.assertAlmostEqual(self.base[u]["tok_s_per_gpu"] / o["tok"], 1.0, delta=0.02, msg=f"{u}u")

    def test_anchored_base_is_the_judges_score(self):
        f = self.FC.forecast(self.th, base=self.base)
        self.assertAlmostEqual(f["score"], 2.3025, places=3)
        for u in LOADS:
            self.assertAlmostEqual(f["rungs"][u][0], OURS[("D5T1", u)]["tok"], delta=1.0)
            self.assertAlmostEqual(f["rungs"][u][1], OURS[("D5T1", u)]["e2e"], delta=0.01)

    def test_faster_chunk_and_step_raise_the_score(self):
        s0 = self.FC.forecast(self.th, base=self.base)["score"]
        for kw in (dict(chunk=0.95), dict(dec=(0.95,) * 4), dict(dec_ms=(1, 1, 1, 1)), dict(acc=1.05)):
            self.assertGreater(self.FC.forecast(self.th, base=self.base, **kw)["score"], s0, msg=str(kw))

    def test_slower_never_helps(self):
        s0 = self.FC.forecast(self.th, base=self.base)["score"]
        self.assertLess(self.FC.forecast(self.th, base=self.base, chunk=1.05)["score"], s0)
        self.assertLess(self.FC.forecast(self.th, base=self.base, later=1.1)["score"], s0 + 1e-9)

    def test_fitted_parts_are_sane(self):
        th = self.th
        self.assertGreater(th["cD"], 0.3)
        self.assertLess(th["cD"], th["cA"])  # today's chunk is faster than Nov 12's
        self.assertLess(th["d"]["D5T1"][0], th["d"]["A"][0])  # today's 1-user step is faster
        self.assertGreater(th["stagger"], 0.0)

    def test_score_cli_old_and_new_fit(self):
        import subprocess
        import sys
        cwd = os.path.join(os.path.dirname(__file__), "..", "..")
        old = json.loads(subprocess.check_output(
            [sys.executable, "-m", "sim.score", "build", "--fit", "nov12", "--chunk", "0.585", "--dec",
             "0.79,0.81,0.77,0.76", "--kv", "3400000"], cwd=cwd))
        self.assertAlmostEqual(old["score"], 2.1205, delta=0.002)
        new = json.loads(subprocess.check_output([sys.executable, "-m", "sim.score", "build"], cwd=cwd))
        self.assertAlmostEqual(new["score"], 2.3025, delta=0.01)
        self.assertEqual(new["fit"], "nov13")
