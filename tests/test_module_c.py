"""模組 C（綜合決策與雙引擎動態融合）單元測試。"""

from datetime import datetime, timezone
from pathlib import Path
import tempfile
import unittest
from typing import Any, Dict, List

from src.database import DatabaseManager
from src.module_c import (
    DecisionFusionModule,
    classify_risk_level,
    compute_fusion_beta,
    fuse_risk_scores,
)
from src.schemas import (
    BlacklistEntry,
    EntityReport,
    EntityType,
    ExtractedEntities,
    ReportLabel,
    RiskLevel,
    ScamCase,
    UserNode,
)


class _FakeVectorStore:
    def __init__(self, hits: List[Dict[str, Any]]) -> None:
        self._hits = hits

    def query_similar(self, query_text: str, top_k: int) -> List[Dict[str, Any]]:
        return self._hits[:top_k]


class TestModuleCFusion(unittest.TestCase):
    """驗證平滑融合公式與硬性規則。"""

    def test_zero_day_fallback_beta_is_zero(self) -> None:
        r_final, beta = fuse_risk_scores(
            ai_risk_score=0.82,
            crowd_risk_score=0.0,
            w_total=0.0,
            hit_165_blacklist=False,
        )
        self.assertEqual(beta, 0.0)
        self.assertEqual(r_final, 0.82)
        self.assertEqual(classify_risk_level(r_final), RiskLevel.HIGH_RISK)

    def test_smooth_fusion_at_tau(self) -> None:
        # 當 W_total == tau (1.5)，beta 應恰好為 beta_max / 2 = 0.3
        beta = compute_fusion_beta(w_total=1.5)
        self.assertAlmostEqual(beta, 0.3, places=6)

        r_final, used_beta = fuse_risk_scores(
            ai_risk_score=0.5,
            crowd_risk_score=1.0,
            w_total=1.5,
            hit_165_blacklist=False,
        )
        self.assertAlmostEqual(used_beta, 0.3, places=6)
        self.assertAlmostEqual(r_final, 0.7 * 0.5 + 0.3 * 1.0, places=4)
        self.assertEqual(classify_risk_level(r_final), RiskLevel.SUSPICIOUS)

    def test_hard_rule_165_blacklist(self) -> None:
        r_final, _ = fuse_risk_scores(
            ai_risk_score=0.1,
            crowd_risk_score=0.0,
            w_total=0.0,
            hit_165_blacklist=True,
        )
        self.assertEqual(r_final, 1.0)
        self.assertEqual(classify_risk_level(r_final), RiskLevel.HIGH_RISK)


class TestEndToEndPipeline(unittest.TestCase):
    """驗證從輸入查詢到最終 AssessmentResult 的完整管線。"""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db = DatabaseManager(db_path=Path(self.temp_dir.name) / "test_e2e.db")
        self.now = datetime(2026, 10, 20, tzinfo=timezone.utc)

        # 寫入兩筆案例，第二筆實體與查詢重疊，應排到第一順位
        self.db.upsert_scam_case(
            ScamCase(
                case_id="CASE_1",
                title="[心得] 一般假投資話術",
                content="保證獲利穩賺不賠",
                scam_type="假投資",
                entities=ExtractedEntities(urls=["other-site.tw"]),
            )
        )
        self.db.upsert_scam_case(
            ScamCase(
                case_id="CASE_2",
                title="[警告] vip-invest.tw 假專員",
                content="請加 LINE: scam888 領取飆股",
                scam_type="假投資",
                entities=ExtractedEntities(
                    urls=["vip-invest.tw"], line_ids=["scam888"]
                ),
            )
        )

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_e2e_assessment_with_crowd_and_case_ranking(self) -> None:
        # 注入 2 個獨立高信譽社群警示
        for i in range(2):
            uid = f"vet_{i}"
            self.db.upsert_user_node(
                UserNode(
                    user_id=uid,
                    active_boards=[f"Board_{i}"],
                    recent_threads=[f"Thread_{i}"],
                    trust_weight=0.8,
                )
            )
            self.db.add_entity_report(
                EntityReport(
                    entity_type=EntityType.LINE_ID,
                    entity_value="scam888",
                    user_id=uid,
                    label=ReportLabel.SCAM,
                    created_at=self.now,
                )
            )

        fake_vs = _FakeVectorStore(
            hits=[
                {"case_id": "CASE_1", "distance": 0.1},
                {"case_id": "CASE_2", "distance": 0.2},
            ]
        )
        pipeline = DecisionFusionModule(db=self.db, vector_store=fake_vs)
        result = pipeline.assess(
            "老師帶單保證獲利！請點 https://vip-invest.tw 或加 LINE: scam888",
            use_llm=False,
            now=self.now,
        )

        self.assertFalse(result.hit_165_blacklist)
        self.assertEqual(result.risk_level, RiskLevel.HIGH_RISK)
        self.assertGreater(result.beta, 0.25)
        self.assertEqual(result.crowd_risk_score, 1.0)
        # CASE_2 因實體重疊應被排在最前面
        self.assertEqual(result.similar_cases[0].case_id, "CASE_2")
        self.assertIn("社群信任評估", result.explanation)

    def test_e2e_165_hard_rule_override(self) -> None:
        self.db.upsert_blacklist_entry(
            BlacklistEntry(
                entity_type=EntityType.URL,
                entity_value="bit.ly/xyz",
                category="釣魚簡訊",
            )
        )
        pipeline = DecisionFusionModule(db=self.db, vector_store=None)
        result = pipeline.assess("請點 bit.ly/xyz", use_llm=False, now=self.now)

        self.assertTrue(result.hit_165_blacklist)
        self.assertEqual(result.risk_score, 1.0)
        self.assertEqual(result.risk_level, RiskLevel.HIGH_RISK)
        self.assertIn("165 官方黑名單警報", result.explanation)


if __name__ == "__main__":
    unittest.main()
