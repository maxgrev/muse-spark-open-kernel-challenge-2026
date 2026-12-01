import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import agreement
import loadgen
import workload
from mock_server import MockServer

CONVS = [{"system": "sys", "turns": ["u1 %d" % i, "u2 %d" % i, "u3 %d" % i]} for i in range(8)]


def run(srv, conc=4, per_slot=2, endpoint="chat", history=None):
    client = loadgen.Client(srv.url, endpoint, "m", 30)
    reqs, wall = loadgen.run_load(client, CONVS, conc, conc * per_slot, history)
    return {"runs": {"c%d" % conc: reqs}, "metrics": {"c%d" % conc: loadgen.summarize(reqs, wall, 8)}}


class LoadgenTests(unittest.TestCase):
    def test_counts_ttft_concurrency(self):
        srv = MockServer(first_delay=0.05, token_delay=0.0005).start()
        try:
            res = run(srv, conc=4, per_slot=2)
        finally:
            srv.stop()
        reqs = res["runs"]["c4"]
        self.assertEqual(len(reqs), 8 * 3)
        self.assertTrue(all(r["n_tokens"] == 220 and r["error"] is None for r in reqs))
        self.assertTrue(all(r["ttft"] >= 0.05 for r in reqs))
        self.assertTrue(all(r["ttft"] < r["total"] for r in reqs))
        self.assertEqual(srv.max_active, 4)
        m = res["metrics"]["c4"]
        self.assertEqual(m["requests"], 24)
        self.assertEqual(m["output_tokens"], 24 * 220)
        self.assertEqual(m["wrong_token_count"], 0)
        self.assertGreaterEqual(m["ttft_p90"], m["ttft_p50"])
        self.assertAlmostEqual(m["tokens_per_s_per_gpu"], 24 * 220 / m["wall_s"] / 8, places=6)
        self.assertGreater(m["tokens_per_s_per_user"], 100)

    def test_request_shape_and_history(self):
        srv = MockServer(first_delay=0, token_delay=0).start()
        try:
            res = run(srv, conc=1, per_slot=1)
        finally:
            srv.stop()
        b = srv.bodies
        self.assertEqual(len(b), 3)
        self.assertTrue(all(x["max_tokens"] == 220 and x["temperature"] == 0 and x["stream"]
                            and x["ignore_eos"] is True for x in b))
        self.assertEqual([len(x["messages"]) for x in b], [2, 4, 6])
        first_reply = res["runs"]["c1"][0]["text"]
        self.assertEqual(b[1]["messages"][2], {"role": "assistant", "content": first_reply})

    def test_generate_endpoint_has_ids(self):
        srv = MockServer(first_delay=0, token_delay=0).start()
        try:
            res = run(srv, conc=2, per_slot=1, endpoint="generate")
        finally:
            srv.stop()
        reqs = res["runs"]["c2"]
        self.assertTrue(all(r["n_tokens"] == 220 and len(r["token_ids"]) == 220 for r in reqs))
        self.assertEqual(srv.bodies[0]["sampling_params"]["ignore_eos"], True)

    def test_errors_recorded(self):
        client = loadgen.Client("http://127.0.0.1:1", "chat", "m", 2)
        reqs, wall = loadgen.run_load(client, CONVS, 2, 2)
        self.assertEqual(len(reqs), 2)
        self.assertTrue(all(r["error"] for r in reqs))
        self.assertEqual(loadgen.summarize(reqs, wall, 8)["errors"], 2)

    def test_cli_end_to_end(self):
        srv = MockServer(first_delay=0, token_delay=0).start()
        with tempfile.TemporaryDirectory() as d:
            cf, out = os.path.join(d, "c.json"), os.path.join(d, "o.json")
            json.dump([c["turns"] for c in CONVS], open(cf, "w"))
            try:
                code = loadgen.main([cf, "--url", srv.url, "--concurrency", "1,2", "--per-slot", "1", "--out", out])
            finally:
                srv.stop()
            data = json.load(open(out))
        self.assertEqual(code, 0)
        self.assertEqual(sorted(data["metrics"]), ["c1", "c2"])
        self.assertEqual(data["metrics"]["c2"]["requests"], 2 * 3)

    def test_percentile(self):
        self.assertEqual(loadgen.percentile([1, 2, 3, 4, 5], 50), 3)
        self.assertAlmostEqual(loadgen.percentile([0, 10], 90), 9)
        self.assertIsNone(loadgen.percentile([], 50))


class AgreementTests(unittest.TestCase):
    def runs(self, **cand_kw):
        out = []
        for kw in ({}, {}, cand_kw):
            srv = MockServer(first_delay=0, token_delay=0, **kw).start()
            try:
                out.append(run(srv, conc=4, per_slot=2))
            finally:
                srv.stop()
        return out

    def save(self, d, name, data):
        p = os.path.join(d, name); json.dump(data, open(p, "w")); return p

    def test_identical(self):
        s1, s2, c = self.runs()
        r = agreement.compare_load(s1["runs"]["c4"], s2["runs"]["c4"])
        self.assertEqual(r["exact_match_rate"], 1.0)
        self.assertEqual(r["pairs"], 24)
        self.assertEqual(r["differing"], 0)

    def test_divergence_position(self):
        s1, s2, c = self.runs(salt="x", diverge_frac=1.0, diverge_at=100)
        r = agreement.compare_load(s1["runs"]["c4"], c["runs"]["c4"])
        self.assertEqual(r["exact_match_rate"], 0.0)
        self.assertEqual(r["unit"], "char")
        self.assertEqual(len({x["token_ids"] is None for x in c["runs"]["c4"]}), 1)

    def test_check_pass_and_fail(self):
        s1, s2, good = self.runs()
        _, _, bad = self.runs(salt="x", diverge_frac=0.5, diverge_at=50)
        with tempfile.TemporaryDirectory() as d:
            p1, p2 = self.save(d, "s1", s1), self.save(d, "s2", s2)
            pg, pb = self.save(d, "g", good), self.save(d, "b", bad)
            self.assertEqual(agreement.main(["check", "--stock1", p1, "--stock2", p2, "--candidate", pg]), 0)
            self.assertEqual(agreement.main(["check", "--stock1", p1, "--stock2", p2, "--candidate", pb]), 1)
            self.assertEqual(agreement.main(["compare", p1, pb]), 0)

    def test_token_ids_used_when_present(self):
        a = [{"run_conv": 0, "turn": 0, "text": "ab", "token_ids": [1, 2, 3], "error": None}]
        b = [{"run_conv": 0, "turn": 0, "text": "ab", "token_ids": [1, 2, 9], "error": None}]
        r = agreement.compare_load(a, b)
        self.assertEqual((r["unit"], r["first_diff_mean"]), ("token", 2))

    def test_replay_history_fixes_prompts(self):
        srv_a = MockServer(first_delay=0, token_delay=0).start()
        srv_b = MockServer(first_delay=0, token_delay=0, salt="x", diverge_frac=1.0, diverge_at=10).start()
        try:
            a = run(srv_a, conc=1, per_slot=1)
            hist = {(r["run_conv"], r["turn"]): r["text"] for r in a["runs"]["c1"]}
            run(srv_b, conc=1, per_slot=1, history=hist)
        finally:
            srv_a.stop(); srv_b.stop()
        # turn 2 prompt on B holds A's reply, not B's
        self.assertEqual(srv_b.bodies[1]["messages"][2]["content"], a["runs"]["c1"][0]["text"])


class WorkloadTests(unittest.TestCase):
    def test_seed_and_shape(self):
        a = workload.build(3, 2, 4, 500, 300)
        self.assertEqual(a, workload.build(3, 2, 4, 500, 300))
        self.assertNotEqual(a, workload.build(4, 2, 4, 500, 300))
        self.assertEqual((len(a), len(a[0]["turns"])), (2, 4))
        self.assertGreater(len(a[0]["system"]), 1500)
        self.assertGreater(min(map(len, a[0]["turns"])), 500)

    def test_file_loads_in_loadgen(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "w.json")
            workload.main(["--out", p, "--conversations", "2", "--turns", "2",
                           "--system-tokens", "100", "--turn-tokens", "100"])
            convs = loadgen.load_conversations(p)
        self.assertEqual(len(convs), 2)
        self.assertTrue(convs[0]["system"])


if __name__ == "__main__":
    unittest.main()
