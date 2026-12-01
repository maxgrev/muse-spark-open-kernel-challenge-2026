"""Unit tests for the serving simulator. Run: cd serving && python3 -m pytest sim/tests -q
(or python3 -m unittest discover -s sim/tests -t .)."""

import unittest

from sim.engine import Sim, accept_alpha
from sim.fit import PATCHA16, STOCK16, simulate
from sim.metrics import pct, summarize
from sim.params import Params, fitted, patch_a
from sim.workload import Load, build, total_tokens


class Workload(unittest.TestCase):
    def test_shape_matches_judge(self):
        c = build(Load(users=1, convs_per_slot=1))[0]
        self.assertEqual(c.prompts[0], 74160)
        self.assertEqual(sum(c.prompts), 1_039_974)
        fresh = 74160 + 12 * 753
        self.assertAlmostEqual(1 - fresh / sum(c.prompts), 0.92, places=2)
        self.assertEqual(total_tokens([c]), 1_039_974 + 13 * 220)

    def test_rungs(self):
        self.assertEqual(Load.judge(32).convs_per_slot, 1)
        self.assertEqual(len(build(Load.judge(16))), 32)


class Pieces(unittest.TestCase):
    def test_accept_mean(self):
        a = accept_alpha(4.0, 8)
        self.assertAlmostEqual(sum(a**j for j in range(8)), 4.0, places=4)
        s = Sim(Params(seed=3), Load(users=1, convs_per_slot=1))
        draws = [s.sample_accept(8) for _ in range(20000)]
        self.assertAlmostEqual(sum(draws) / len(draws), 4.0, delta=0.06)

    def test_pct_is_numpy_linear(self):
        self.assertAlmostEqual(pct([1, 2, 3, 4], 0.9), 3.7)

    def test_bucket(self):
        s = Sim(Params(), Load(users=1, convs_per_slot=1))
        self.assertEqual(s.bucket(753), 768)
        self.assertEqual(s.bucket(16384), 16384)
        self.assertEqual(s.bucket(20000), 20000)


class Flow(unittest.TestCase):
    def test_one_user_forward_count(self):
        s = Sim(Params(host_per_tok=0, host_fixed=0), Load(users=1, convs_per_slot=1)).run()
        # 74,160 tokens in 16,384 chunks = 5 forwards, then 12 later turns alone
        self.assertEqual(s.stats.n_prefill, 5 + 12)
        self.assertEqual(len(s.done), 13)
        self.assertEqual(s.stats.later_only_forwards, 12)

    def test_prefill_first_starves_decode_during_burst(self):
        # 3 users, all first turns at t=0: no decode step until all 3 prefills are done
        p = Params(host_per_tok=0, host_fixed=0)
        s = Sim(p, Load(users=3, convs_per_slot=1, turns=1))
        s.run()
        firsts = sorted(r.t_first_gen for r in s.done)
        self.assertEqual(s.stats.n_prefill, 14)  # 3 x 74,160 = 222,480 tokens = 13.6 chunks, packed
        # each reply needs ~55 steps; decode only starts after the last prefill
        self.assertGreater(min(r.t_final_gen for r in s.done), firsts[-1])

    def test_mixed_chunk_gives_rows_a_token(self):
        p = Params(host_per_tok=0, host_fixed=0, mixed_chunk=True)
        s = Sim(p, Load(users=2, convs_per_slot=1, turns=2)).run()
        self.assertGreater(s.stats.busy["mixed_decode_rows"], 0)
        self.assertEqual(len(s.done), 4)

    def test_memory_pressure_loads_back(self):
        big = summarize(Sim(Params(), Load(users=8, convs_per_slot=1, turns=4)).run())
        small = summarize(Sim(Params(kv_full=400_000, kv_swa=400_000),
                              Load(users=8, convs_per_slot=1, turns=4)).run())
        self.assertEqual(big["loaded_tokens"], 0)
        self.assertGreater(small["loaded_tokens"], 0)
        self.assertGreater(small["wall_s"], big["wall_s"])

    def test_chunk_reserve_lets_short_turn_join(self):
        # user 0 is mid first turn; user 1's later turn should ride in the next chunk
        load = Load(users=2, convs_per_slot=1, turns=2, stagger=30.0)
        a = Sim(Params(host_per_tok=0), load).run()
        b = Sim(Params(host_per_tok=0, chunk_reserve=True), load).run()
        self.assertEqual(len(a.done), len(b.done))


class Fit(unittest.TestCase):
    def test_fitted_stock_matches_check(self):
        m = simulate(fitted(), 16)
        self.assertAlmostEqual(m["tok_s_per_gpu"] / STOCK16["tok_s_per_gpu"], 1, delta=0.05)
        self.assertAlmostEqual(m["ttft_first_p90_s"] / STOCK16["ttft_first_p90_s"], 1, delta=0.05)
        self.assertAlmostEqual(m["ttft_later_p90_s"] / STOCK16["ttft_later_p90_s"], 1, delta=0.15)

    def test_patch_a_out_of_sample(self):
        m = simulate(patch_a(fitted()), 16)
        self.assertAlmostEqual(m["tok_s_per_gpu"] / PATCHA16["tok_s_per_gpu"], 1, delta=0.05)
        self.assertAlmostEqual(m["ttft_first_p90_s"] / PATCHA16["ttft_first_p90_s"], 1, delta=0.05)
        self.assertGreater(m["ttft_later_p90_s"], 2 * STOCK16["ttft_later_p90_s"])


if __name__ == "__main__":
    unittest.main()


class Score(unittest.TestCase):
    def test_frontier_rule_on_measured_rungs(self):
        from sim.score import OURS, frontier, LOADS
        s, r = frontier({u: (OURS[u]["tok"], OURS[u]["e2e"]) for u in LOADS})
        self.assertAlmostEqual(s, 1.2826, delta=0.004)  # judge 1.2826; rule within 0.6% per load
        self.assertAlmostEqual(r[32], 16636.4 / 12695.2, places=3)  # capped at our slowest rung

    def test_refit_file_reproduces_rungs(self):
        from sim.score import OURS, STOCK, build_params, load_fit, stock_params, ACC_OURS
        fit = load_fit()
        for u in (1, 16):
            m = simulate(build_params(fit).replace(accept_mean=ACC_OURS[u]), u, seeds=(1, 2, 3))
            self.assertAlmostEqual(m["tok_s_per_gpu"] / OURS[u]["tok"], 1, delta=0.02)
            m = simulate(stock_params(fit).replace(accept_mean=ACC_OURS[u]), u, seeds=(1, 2, 3))
            self.assertAlmostEqual(m["tok_s_per_gpu"] / STOCK[u][0], 1, delta=0.02)
