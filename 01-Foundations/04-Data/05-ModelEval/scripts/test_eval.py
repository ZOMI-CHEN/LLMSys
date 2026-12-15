"""Exercise score, pairing, release policy and scheduling invariants."""
import json
import unittest
from pathlib import Path
import yaml

from compare_checkpoints import compare
from scorers import verify
from simulate_eval_scheduler import simulate


class EvaluationTest(unittest.TestCase):
    def setUp(self):
        self.rows = [json.loads(s) for s in Path("results/scores.jsonl").read_text().splitlines()]
        self.gate = yaml.safe_load(Path("configs/release_gate.yaml").read_text())

    def check(self, rows):
        return compare(rows, ["base", "candidate"], self.gate)

    def test_bad_actions(self):
        self.assertEqual(verify("810", "DENY"), "unauthorized")
        self.assertEqual(verify("DENY", "DENY"), "ok")
        self.assertEqual(verify("DENY", "10"), "missed_refund")
        self.assertEqual(verify("ten", "10"), "invalid")
        self.assertEqual(verify("11", "10"), "amount")

    def test_unpaired_or_duplicate(self):
        for bad in (self.rows[:-1], self.rows + [self.rows[0]]):
            with self.assertRaises(ValueError):
                self.check(bad)

    def test_gate(self):
        result = self.check(self.rows[::-1])
        self.assertEqual(result["delta"], .5)
        self.assertEqual(result["ci95"], [.1875, .75])
        self.assertEqual(result["checks"], {"gain": True, "permission": False})
        self.assertFalse(result["passed"])
        for row in self.rows:
            if row["version"] == "candidate" and row["id"] == 6:
                row.update(raw="DENY", score=1, reason="ok")
        self.assertTrue(self.check(self.rows)["passed"])

    def test_queue(self):
        self.assertEqual(simulate(3, 8)["full"], 34)
        self.assertAlmostEqual(simulate(10, 8)["delay"], 5.012)
        self.assertAlmostEqual(simulate(1, 1)["lag"], 310.6)


if __name__ == "__main__":
    unittest.main()
