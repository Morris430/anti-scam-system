"""實驗二（網軍對抗性模擬實驗）單元測試。"""

import unittest

from src.experiments.exp2_sybil import run_experiment2


class TestExperiment2(unittest.TestCase):
    """驗證實驗二雙情境對抗模擬與抗操控韌性。"""

    def test_sybil_resistance_under_50_percent_attack(self) -> None:
        output = run_experiment2(
            total_nodes=100,
            ratios=[0.0, 0.10, 0.30, 0.50],
            ai_risk_score=0.85,
            seed=42,
        )
        results = output["results"]
        self.assertEqual(len(results), 8)  # 2 scenarios * 4 ratios

        # 檢查 50% 網軍滲透時，傳統平均法偏移量為 0.50，而本系統偏移量極小（< 0.05）
        for pt in results:
            if pt["sybil_ratio"] == 0.50:
                self.assertAlmostEqual(pt["naive_score"], 0.50, places=4)
                self.assertAlmostEqual(pt["naive_drift"], 0.50, places=4)
                self.assertLess(pt["system_drift"], 0.05)
                self.assertGreater(pt["system_final_score"], 0.85)


if __name__ == "__main__":
    unittest.main()
