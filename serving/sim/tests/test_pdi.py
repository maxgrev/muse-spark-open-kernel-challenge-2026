"""Tests for --prefill-decode-interval / --prefill-decode-interval-min-bs and the small-forward cost models.
Run: cd serving && python3 -m unittest discover -s sim/tests -t .

Off must be bit-equal to the engine before these parameters existed: golden_pdi_off.json holds that engine's
metrics (seed 2) for the Nov 13 build at 1, 4, 16 and 32 users, stock at 32, and the old interval rule (min_bs 0).
"""

import json
import os
import unittest

from sim import forecast2 as FC
from sim import smallfwd as SF
from sim.engine import Req, Sim
from sim.metrics import summarize
from sim.params import Params, fitted
from sim.workload import Load

HERE = os.path.dirname(os.path.abspath(__file__))
STAGGER = 0.315


def golden_cases():
    th = FC.load_theta()
    cases = {}
    for u in (1, 4, 16, 32):
        cases[f"d5t1_{u}"] = (FC.variant_params(th, u), u, dict(stagger=STAGGER))
    cases["stock_32"] = (fitted(), 32, {})
    cases["stock_pdi3_16"] = (fitted().replace(prefill_decode_interval=3), 16, {})
    cases["d5t1_pdi4_32"] = (FC.variant_params(th, 32).replace(prefill_decode_interval=4), 32, dict(stagger=STAGGER))
    return cases


def kinds(n, m, users=3, first=40000):
    p = Params(host_per_tok=0, host_fixed=0, prefill_decode_interval=n, prefill_decode_interval_min_bs=m,
               min_free_slots=None)
    s = Sim(p, Load(users=users, convs_per_slot=1, turns=1, first=first))
    log = []
    orig = s.apply

    def apply(b, start):
        log.append("P" if b[0] == "prefill" else "D")
        return orig(b, start)

    s.apply = apply
    s.run()
    return "".join(log)


class OffIsBitEqual(unittest.TestCase):
    def test_golden(self):
        g = json.load(open(os.path.join(HERE, "golden_pdi_off.json")))
        for name, (p, u, kw) in golden_cases().items():
            m = summarize(Sim(p.replace(seed=2), Load.judge(u, **kw)).run())
            self.assertEqual(m, g[name], name)

    def test_defaults_are_off(self):
        p = Params()
        self.assertEqual((p.prefill_decode_interval, p.prefill_decode_interval_min_bs, p.pf_small_model),
                         (0, 0, "linear"))

    def test_min_bs_above_running_equals_no_interval(self):
        # M above any running count: the rule never holds, the run is the N = 0 run
        th = FC.load_theta()
        p = FC.variant_params(th, 16).replace(seed=3)
        a = summarize(Sim(p, Load.judge(16, stagger=STAGGER)).run())
        b = summarize(Sim(p.replace(prefill_decode_interval=8, prefill_decode_interval_min_bs=33),
                          Load.judge(16, stagger=STAGGER)).run())
        self.assertEqual(a, b)


class IntervalRule(unittest.TestCase):
    """scheduler.py:1400-1426: armed by any prefill batch, one decode round a pass, reset below min_bs."""

    def test_n_decode_rounds_after_each_prefill_chunk(self):
        # min_bs 1: after the first user's three chunks (running empty: nothing to decode) every chunk is
        # followed by exactly 2 decode rounds while someone runs
        self.assertTrue(kinds(2, 1).startswith("PPPDDPDDPDDPDD"))

    def test_below_min_bs_prefill_goes_on(self):
        # M 2: one running request is under it, so the counter resets and the next chunks follow at once
        self.assertTrue(kinds(2, 2).startswith("PPPPPDDPDDPDD"))

    def test_rule_off_above_any_running_count(self):
        self.assertEqual(kinds(2, 3), kinds(0, 0))
        self.assertEqual(kinds(2, 9), kinds(0, 0))

    def test_counter_decrements_once_a_pass_and_resets_below_min_bs(self):
        s = Sim(Params(host_per_tok=0, host_fixed=0, prefill_decode_interval=3, prefill_decode_interval_min_bs=2,
                       min_free_slots=None), Load(users=1, convs_per_slot=1, turns=1))
        conv = s.convs[0]
        s.running = [Req(conv, 0, 0.0, 1), Req(conv, 0, 0.0, 2)]
        s.waiting = [Req(conv, 0, 0.0, 3)]
        s.pdi_left = 3
        self.assertIsNone(s.form_prefill())
        self.assertEqual(s.pdi_left, 2)
        s.running = s.running[:1]  # a request left: 1 < 2
        self.assertIsNotNone(s.form_prefill())
        self.assertEqual(s.pdi_left, 0)

    def test_later_turn_waits_behind_queued_first_turn(self):
        # FCFS keeps arrival order: a later turn arriving after a first turn queues behind it
        s = Sim(Params(), Load(users=2, convs_per_slot=1, turns=2))
        a, b = s.convs
        b.kv_total = 74160
        first, later = Req(a, 0, 0.0, 1), Req(b, 1, 0.0, 2)
        s.waiting = [later, first]
        self.assertEqual([r.order for r in s.order_waiting()], [1, 2])


class CostModels(unittest.TestCase):
    def sim(self, model):
        th = FC.load_theta()
        return Sim(FC.variant_params(th, 32).replace(pf_small_model=model), Load.judge(32))

    class _R:
        loaded = 0
        prefix = 80000

    def t(self, model, r, ext=753):
        return self.sim(model).prefill_time([(self._R, ext, 80000)] * r, 0)

    def test_lone_753_turn_is_the_fitted_52_ms_in_every_model(self):
        for m in ("linear", "flat", "mid", "lab"):
            self.assertAlmostEqual(self.t(m, 1) * 1000, 52.26, delta=0.05, msg=m)

    def test_linear_is_todays_formula(self):
        # fixed 10.84 + 1 ms a request + 85.5 us a padded token + attention, times 0.612 (2 turns: 1,536 padded)
        th = FC.load_theta()
        t = self.t("linear", 2) * 1000
        want = (th["pf_fixed"] * 1000 + 2 + th["pf_tok"] * 1e6 / 1000 * 1536 + 1.3e-10 * 2 * 753 * (80000 + 376.5) * 1000
                ) * th["lD"]
        self.assertAlmostEqual(t, want, delta=0.01)

    def test_step_at_2048_in_today_model_and_none_in_flat(self):
        # today's model charges three later turns (2,259 tokens) at the chunk's rate: cheaper than two
        self.assertLess(self.t("linear", 3), 1.1 * self.t("linear", 2))
        self.assertGreater(self.t("flat", 3), 1.4 * self.t("flat", 2))

    def test_ordering_and_sublinear_lab(self):
        for r in (2, 3, 4, 6, 8):
            lab, mid, flat = self.t("lab", r), self.t("mid", r), self.t("flat", r)
            self.assertLess(lab, mid)
            self.assertLess(mid, flat)
            self.assertLess(lab, r * self.t("lab", 1) * 0.8, f"{r} turns")
        ts = [self.t("lab", r) for r in range(1, 12)]
        self.assertEqual(ts, sorted(ts))  # monotone

    def test_lab_reproduces_the_lab_forward(self):
        self.assertAlmostEqual(SF.lab_ms(1019, [1019], 81000.0), 94.0, delta=0.01)
        p = SF.parts(1019, [1019], 81000.0)
        self.assertAlmostEqual(p["attention"], 13.5, places=6)  # prefill-attn.md: 13.5 ms of 94
        self.assertAlmostEqual(p["experts"], 62 * (0.538 + 19 * (0.764 - 0.538) / 1000), delta=0.01)

    def test_expert_table_points(self):
        for n, e in ((753, 0.475), (1000, 0.538), (2000, 0.764)):
            self.assertAlmostEqual(SF.experts_ms(n) / 62, e, places=6)
        self.assertAlmostEqual(SF.collectives_ms(1024) / 62 / 6 * 1000, 50.0, delta=0.1)
        self.assertAlmostEqual(SF.collectives_ms(2048) / 62 / 6 * 1000, 72.0, delta=0.1)

    def test_first_turn_chunk_unchanged_by_model(self):
        ts = {m: self.sim(m).prefill_time([(self._R, 16384, 32768)], 0) for m in ("linear", "flat", "mid", "lab")}
        self.assertEqual(len(set(ts.values())), 1)

    def test_small_models_reach_the_scan_without_error(self):
        th = FC.load_theta()
        for m in ("flat", "mid", "lab"):
            p = FC.variant_params(th, 4).replace(pf_small_model=m, prefill_decode_interval=4,
                                                  prefill_decode_interval_min_bs=2)
            r = summarize(Sim(p, Load.judge(4, stagger=STAGGER)).run())
            self.assertGreater(r["tok_s_per_gpu"], 10000)

    def test_unknown_model_raises(self):
        with self.assertRaises(ValueError):
            self.t("nope", 2)


if __name__ == "__main__":
    unittest.main()
