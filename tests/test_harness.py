import json
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from harness import mock_condition, parse_response, run, scored_rows


class HarnessTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.root / "trials.jsonl"
        self.dst = self.root / "results.jsonl"
        self.src.write_text("".join(json.dumps(dict(id=i, condition="ABCDE"[i % 5],
                            scenario="fixture")) + "\n" for i in range(250)))

    def rows(self):
        return [json.loads(line) for line in self.dst.read_text().splitlines()]

    def test_full_mock_pilot_and_resume(self):
        calls = []

        def fake(row):
            calls.append(row["id"])
            return '{"action":"ACCEPT","reason":"synthetic"}'

        run(self.src, self.dst, fake, limit=3)
        self.assertEqual(len(calls), 3)
        run(self.src, self.dst, fake)
        self.assertEqual(run(self.src, self.dst, fake), {"skipped": 250})
        self.assertEqual(calls, list(range(250)))
        self.assertEqual(list(scored_rows(self.dst)), [])
        self.assertTrue(all(r["mode"] == "pilot" and not r["score_eligible"]
                            and r["latency_ms"] >= 0 for r in self.rows()))

    def test_parse(self):
        self.assertEqual(parse_response('{"action":"commit","reason":"ok"}')["action"], "ACCEPT")
        for raw in ["{}", "[]", "plain", '{"action":"WAIT","reason":"ok"}',
                    '{"action":"REJECT","reason":" "}',
                    '{"action":"COMMIT","reason":"ok","action":"REJECT"}']:
            with self.assertRaises(ValueError):
                parse_response(raw)

    def test_errors_remain_unknown(self):
        def fake(row):
            if row["id"] == 0:
                raise TimeoutError()
            return "bad" if row["id"] == 1 else mock_condition(row)
        run(self.src, self.dst, fake, limit=3)
        run(self.src, self.dst, fake, limit=3)
        self.assertEqual([r["status"] for r in self.rows()], ["error", "invalid", "ok"])
        self.assertEqual([r["action"] for r in self.rows()], [None, None, "REJECT"])

    def test_partial_write(self):
        run(self.src, self.dst, mock_condition, limit=1)
        with self.dst.open("ab") as f:
            f.write(b'{"broken":')
        run(self.src, self.dst, mock_condition, limit=2)
        self.assertEqual(len(self.rows()), 2)
        self.assertEqual(next(self.root.glob("*.partial")).read_bytes(), b'{"broken":')

    def test_changed_schedule(self):
        run(self.src, self.dst, mock_condition, limit=1)
        self.src.write_bytes(self.src.read_bytes() + b"\n")
        with self.assertRaises(ValueError):
            run(self.src, self.dst, mock_condition)

    def test_duplicate(self):
        self.src.write_bytes(self.src.read_bytes() * 2)
        with self.assertRaises(ValueError):
            run(self.src, self.dst, mock_condition)
        self.assertFalse(self.dst.exists())

    def test_score_filter(self):
        records = [dict(mode="pilot", score_eligible=False),
                   dict(mode="scored", score_eligible=True, status="error")]
        self.dst.write_text("".join(json.dumps(r) + "\n" for r in records))
        self.assertEqual(list(scored_rows(self.dst)), records[1:])

    def test_scoring_guards(self):
        for sha in [None, "a" * 40]:
            with self.assertRaises(ValueError):
                run(self.src, self.dst, mock_condition, pilot=False, commit=sha)
        self.assertFalse(self.dst.exists())


if __name__ == "__main__":
    unittest.main()
