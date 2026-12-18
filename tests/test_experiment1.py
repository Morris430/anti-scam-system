"""實驗一（真實時間軸切分測試）單元測試。"""

from datetime import datetime
import unittest

from src.experiments.exp1_timeline import (
    compute_classification_metrics,
    filter_cases_before_cutoff,
    run_experiment1,
)
from src.schemas import ScamCase


class TestExperiment1(unittest.TestCase):
    """驗證實驗一指標計算、時間軸切分無洩漏與三組基準對比。"""

    def test_metrics_calculation(self) -> None:
        m = compute_classification_metrics(
            "demo",
            y_true=[1, 1, 0, 0],
            y_pred=[1, 0, 1, 0],
        )
        self.assertEqual((m.tp, m.fp, m.tn, m.fn), (1, 1, 1, 1))
        self.assertAlmostEqual(m.accuracy, 0.5)
        self.assertAlmostEqual(m.precision, 0.5)
        self.assertAlmostEqual(m.recall, 0.5)
        self.assertAlmostEqual(m.f1_score, 0.5)

    def test_strict_timeline_cutoff(self) -> None:
        cutoff = datetime(2026, 10, 1, 0, 0, 0)
        cases = [
            ScamCase(
                case_id="OLD_1",
                title="舊案例",
                content="歷史假投資",
                published_at=datetime(2026, 9, 30, 23, 59, 59),
            ),
            ScamCase(
                case_id="FUTURE_1",
                title="未來案例（不可洩漏）",
                content="未來新話術",
                published_at=datetime(2026, 10, 1, 0, 0, 0),
            ),
        ]
        filtered = filter_cases_before_cutoff(cases, cutoff)
        self.assertEqual([c.case_id for c in filtered], ["OLD_1"])

    def test_run_experiment1_pipeline(self) -> None:
        cutoff = datetime(2026, 10, 1, 0, 0, 0)
        kb = [
            ScamCase(
                case_id="KB_1",
                title="包裹異常驗證釣魚簡訊",
                content="包裹地址不完整暫停配送，請點擊連結補填並驗證信用卡",
                published_at=datetime(2026, 9, 10),
            )
        ]
        tests = [
            {
                "text": "您的宅配包裹地址不完整暫停配送，請點 bit.ly/pkg-1 補填並驗證信用卡",
                "label": 1,
            },
            {
                "text": "請問這件衣服還有現貨嗎？謝謝！",
                "label": 0,
            },
        ]
        res = run_experiment1(kb_cases=kb, test_items=tests, cutoff_dt=cutoff)
        self.assertEqual(res["kb_total_before_cutoff"], 1)
        self.assertEqual(res["test_total"], 2)
        metrics_by_name = {m["model_name"]: m for m in res["metrics"]}
        proposed = metrics_by_name["本系統: Entity Extraction + AI + RAG"]
        self.assertEqual(proposed["f1_score"], 1.0)


if __name__ == "__main__":
    unittest.main()
