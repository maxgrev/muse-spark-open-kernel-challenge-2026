import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import expdb


def rec(lane, verdict, tps, desc=None, **kw):
    r = {"lane": lane, "verdict": verdict, "description": desc or "idea %s %s" % (lane, tps),
         "metrics": {"c16": {"tokens_per_s_per_gpu": tps, "agreement": 0.9, "requests": 32}}}
    r.update(kw)
    return r


class Db(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.dir.name, "e.jsonl")

    def tearDown(self):
        self.dir.cleanup()

    def run_cli(self, *args):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = expdb.main(["--file", self.path, *args])
        return code, buf.getvalue()

    def test_add_ids_and_append_only(self):
        ids = expdb.add_records(self.path, [rec("experts", "keep", 100), rec("attn", "drop", 90)])
        self.assertEqual(ids, ["E0001", "E0002"])
        before = open(self.path).read()
        expdb.add_records(self.path, [rec("attn", "keep", 120)])
        self.assertTrue(open(self.path).read().startswith(before))
        self.assertEqual(len(open(self.path).read().splitlines()), 3)

    def test_validation_and_duplicate(self):
        with self.assertRaises(ValueError):
            expdb.add_records(self.path, [rec("a", "maybe", 1)])
        expdb.add_records(self.path, [rec("a", "keep", 1, id="X1")])
        with self.assertRaises(ValueError):
            expdb.add_records(self.path, [rec("a", "keep", 1, id="X1")])

    def test_add_from_file_and_stdin(self):
        f = os.path.join(self.dir.name, "r.json")
        json.dump(rec("a", "keep", 5), open(f, "w"))
        self.assertEqual(self.run_cli("add", f)[0], 0)
        old = sys.stdin
        sys.stdin = io.StringIO(json.dumps([rec("b", "drop", 4)]))
        try:
            self.assertEqual(self.run_cli("add")[0], 0)
        finally:
            sys.stdin = old
        self.assertEqual(len(expdb.read_all(self.path)), 2)

    def test_query(self):
        expdb.add_records(self.path, [
            rec("experts", "keep", 100, desc="marlin tile 64", time="2026-11-10T10:00:00Z"),
            rec("attn", "drop", 90, desc="fused rope", time="2026-11-11T10:00:00Z"),
            rec("attn", "keep", 95, desc="paged split", time="2026-11-12T10:00:00Z")])
        recs = expdb.read_all(self.path)
        self.assertEqual(len(expdb.query(recs, lane="attn")), 2)
        self.assertEqual([r["description"] for r in expdb.query(recs, verdict="drop")], ["fused rope"])
        self.assertEqual(len(expdb.query(recs, text="MARLIN")), 1)
        self.assertEqual(len(expdb.query(recs, since="2026-11-11")), 2)
        self.assertEqual(len(expdb.query(recs, until="2026-11-11")), 1)
        code, out = self.run_cli("query", "--lane", "attn", "--verdict", "keep")
        self.assertIn("paged split", out)
        self.assertNotIn("fused rope", out)

    def test_best_ignores_dropped(self):
        expdb.add_records(self.path, [rec("experts", "keep", 100), rec("experts", "keep", 110),
                                      rec("attn", "keep", 105), rec("attn", "drop", 999),
                                      rec("sched", "broken", 500)])
        overall, lanes = expdb.best(expdb.read_all(self.path))
        self.assertEqual(overall["metrics"]["c16"]["tokens_per_s_per_gpu"], 110)
        self.assertEqual(sorted(lanes), ["attn", "experts"])
        self.assertEqual(lanes["attn"]["metrics"]["c16"]["tokens_per_s_per_gpu"], 105)
        code, out = self.run_cli("best")
        self.assertIn("overall:", out)

    def test_explicit_score_wins(self):
        expdb.add_records(self.path, [rec("a", "keep", 100, score=1.0), rec("a", "keep", 50, score=2.0)])
        overall, _ = expdb.best(expdb.read_all(self.path))
        self.assertEqual(overall["score"], 2.0)

    def test_best_does_not_rank_throughput_above_dimensionless_score(self):
        expdb.add_records(self.path, [
            rec("scheduler", "keep", 16170, id="throughput"),
            rec("scheduler", "keep", 100, id="scored", score=2.6122),
            rec("experts", "keep", 32000, id="other-throughput"),
        ])
        overall, lanes = expdb.best(expdb.read_all(self.path))
        self.assertEqual(overall["id"], "scored")
        self.assertEqual(lanes["scheduler"]["id"], "scored")
        self.assertIn("mean_tok/s/GPU=32000", expdb.one_line(lanes["experts"]))

    def test_legacy_flat_metrics_remain_queryable_without_rewriting(self):
        legacy = rec("experts", "drop", 0, id="E0084", metrics={
            "correctness_passed": True, "normalized_difference_pct": 0.35})
        with open(self.path, "w") as f:
            f.write(json.dumps(legacy) + "\n")
        with open(self.path, "rb") as f:
            before = f.read()
        records = expdb.read_all(self.path)
        self.assertEqual(expdb.query(records, lane="experts"), [legacy])
        self.assertIsNone(expdb.score_of(legacy))
        self.assertEqual(expdb.best(records), (None, {}))
        with open(self.path, "rb") as f:
            self.assertEqual(f.read(), before)
        with self.assertRaises(ValueError):
            expdb.add_records(self.path, [dict(legacy, id="E0085")])

    def test_loads_and_explicit_scores_survive_legacy_diagnostics(self):
        mixed = rec("scheduler", "keep", 100, id="E0086", score=2.6122)
        mixed["metrics"]["correctness_passed"] = True
        db = expdb.build_index([mixed])
        self.assertEqual(db.execute("SELECT tokens_per_s_per_gpu FROM metrics").fetchone()[0], 100)
        self.assertEqual(expdb.score_of(mixed), 2.6122)
        self.assertEqual(expdb.query([mixed], lane="scheduler"), [mixed])

    def test_malformed_named_load_is_not_silently_ignored(self):
        bad = rec("experts", "keep", 100, id="bad", metrics={"c16": True})
        with self.assertRaises(ValueError):
            expdb.add_records(self.path, [bad])
        with self.assertRaises(ValueError):
            expdb.build_index([bad])

    def test_failed_lines(self):
        expdb.add_records(self.path, [rec("attn", "drop", 90, desc="fused rope", notes="slower\nby 3%"),
                                      rec("attn", "keep", 95), rec("sched", "broken", 0, desc="skip graph")])
        code, out = self.run_cli("failed")
        lines = out.strip().splitlines()
        self.assertEqual(len(lines), 2)
        self.assertIn("[attn] fused rope", lines[0])
        self.assertIn("slower by 3%", lines[0])

    def test_show_and_list(self):
        expdb.add_records(self.path, [rec("a", "keep", 5)])
        self.assertIn('"lane": "a"', self.run_cli("show", "E0001")[1])
        self.assertEqual(self.run_cli("show", "E9999")[0], 1)
        self.assertIn("E0001", self.run_cli("list")[1])


if __name__ == "__main__":
    unittest.main()
