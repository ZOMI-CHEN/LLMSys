"""Regressions for the worked cases in LLMSys 1.4."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from llmsys_common import backbone
from performance_model import (
    engineering_cases, gemm_roofline, reasoning_budget, rollout_queue, serve,
)


class PerformanceModelTest(unittest.TestCase):
    def test_independent_operand_widths(self):
        w8a16 = gemm_roofline(32, 6144, 6144, 1, 2, 2, 1000, 2)
        w8a8 = gemm_roofline(32, 6144, 6144, 1, 1, 2, 1000, 2)
        self.assertGreater(w8a8['intensity'], w8a16['intensity'])
        self.assertEqual(w8a8['ridge'], w8a16['ridge'])
        self.assertAlmostEqual(w8a16['tflops'], 125.387755102)
        with self.assertRaises(ValueError):
            gemm_roofline(32, 6144, 6144, 1, 2, 2, 1000, 0)

    def test_case_budgets(self):
        data = engineering_cases({name:backbone(name) for name in ('dense','moe')})
        self.assertEqual(data['pd_af']['moe']['pd_bytes']/2**20, 456)
        self.assertAlmostEqual(data['pd_af']['dense']['af_ms'], 1.14331648)
        self.assertEqual(data['ep']['0.8']['hot']['assignments'], 51.2)
        self.assertGreater(data['ep']['0.8']['layer_ms'], data['ep']['0.25']['layer_ms'])
        self.assertAlmostEqual(data['training']['dense']['10240']['step_ms'], 136.43590105)
        self.assertAlmostEqual(data['economy']['usd_million_good'], .980392157)
        self.assertEqual(data['control']['8']['slack_ms'], -4)
        self.assertAlmostEqual(data['video']['30']['rtf'], 2.8)

    def test_finite_queue_conservation_and_expiry(self):
        rows = rollout_queue(12, 1000, .8, 1000, 600, 2)
        self.assertEqual(sum(r['consumed']+r['dropped'] for r in rows)+rows[-1]['backlog'], 12*800)
        self.assertEqual(sum(r['dropped'] for r in rows), 600)
        self.assertEqual(rows[-1]['mean_age_seconds'], 2)

    def test_cache_admission_and_best_of_n(self):
        base = serve(32, 32)
        limited = serve(32, 32, cache_budget_tokens=16384)
        self.assertLessEqual(limited['peak_history_tokens'], 16384)
        self.assertGreater(limited['p99_ttft_ms'], base['p99_ttft_ms'])
        self.assertAlmostEqual(reasoning_budget(4,.3,.02,.002)['accuracy_pct'], 75.99)


if __name__ == '__main__':
    unittest.main()
