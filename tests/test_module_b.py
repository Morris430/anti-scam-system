"""模組 B（網路科學信任評估、抗女巫攻擊與 Pending Pool）單元測試。"""

from datetime import datetime, timedelta, timezone
from pathlib import Path
import tempfile
import unittest

from src.database import DatabaseManager
from src.module_b import (
    TrustEvaluationModule,
    compute_jaccard_similarity,
    compute_node_trust_weight,
    compute_time_decay,
)
from src.schemas import (
    BlacklistEntry,
    EntityReport,
    EntityType,
    ExtractedEntities,
    PendingFeedback,
    ReportLabel,
    UserNode,
)


class TestModuleBMath(unittest.TestCase):
    """驗證網路科學公式計算精確度。"""

    def test_node_trust_and_time_decay(self) -> None:
        w = compute_node_trust_weight(static_trust=0.8, dynamic_accuracy=0.9)
        self.assertAlmostEqual(w, 0.4 * 0.8 + 0.6 * 0.9, places=5)

        now = datetime(2026, 10, 31, tzinfo=timezone.utc)
        thirty_days_ago = now - timedelta(days=30)
        decay = compute_time_decay(thirty_days_ago, now=now)
        self.assertAlmostEqual(decay, 0.5, places=4)

    def test_jaccard_similarity(self) -> None:
        u = UserNode(
            user_id="u1",
            active_boards=["Bunco", "Gossiping"],
            recent_threads=["T1", "T2"],
        )
        v = UserNode(
            user_id="v1",
            active_boards=["Bunco", "Gossiping"],
            recent_threads=["T1", "T3"],
        )
        # boards J = 2/2 = 1.0, threads J = 1/3 -> 0.5*1.0 + 0.5*(1/3) = 0.6667
        self.assertAlmostEqual(compute_jaccard_similarity(u, v), 2.0 / 3.0, places=4)


class TestSybilDefenseAndPendingPool(unittest.TestCase):
    """驗證抗女巫攻擊（100 分身 vs 3 獨立真人）與 Pending Pool 安全閘門。"""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db = DatabaseManager(db_path=Path(self.temp_dir.name) / "test_mod_b.db")
        self.mod_b = TrustEvaluationModule(db=self.db)
        self.now = datetime(2026, 10, 15, tzinfo=timezone.utc)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_100_sybil_clones_vs_3_independent_veterans(self) -> None:
        """對齊 SPEC.md：100 個 W=0.1 分身洗白有效權重約 0.19，遠小於 3 個 W=0.8 獨立帳號（2.4）。"""
        target_url = "scam-site.tw"

        # 注入 100 個高度關聯免洗分身帳號刷 SAFE
        for idx in range(100):
            uid = f"sybil_{idx:03d}"
            self.db.upsert_user_node(
                UserNode(
                    user_id=uid,
                    active_boards=["Stock", "Gossiping"],
                    recent_threads=["T_SYBIL_1", "T_SYBIL_2"],
                    static_trust=0.1,
                    dynamic_accuracy=0.1,
                    trust_weight=0.1,
                )
            )
            self.db.add_entity_report(
                EntityReport(
                    entity_type=EntityType.URL,
                    entity_value=target_url,
                    user_id=uid,
                    label=ReportLabel.SAFE,
                    created_at=self.now,
                )
            )

        # 注入 3 個彼此低關聯（不同看板與推文）的資深獨立帳號刷 SCAM
        for idx in range(3):
            uid = f"vet_{idx}"
            self.db.upsert_user_node(
                UserNode(
                    user_id=uid,
                    active_boards=[f"Board_{idx}_A", f"Board_{idx}_B"],
                    recent_threads=[f"Thread_{idx}_1", f"Thread_{idx}_2"],
                    static_trust=0.8,
                    dynamic_accuracy=0.8,
                    trust_weight=0.8,
                )
            )
            self.db.add_entity_report(
                EntityReport(
                    entity_type=EntityType.URL,
                    entity_value=target_url,
                    user_id=uid,
                    label=ReportLabel.SCAM,
                    created_at=self.now,
                )
            )

        res = self.mod_b.evaluate_single_entity(EntityType.URL, target_url, now=self.now)
        # 100 分身應被合併成 1 個連通分量，有效權重約 0.1 * (1 + 0.2 * ln(100)) ≈ 0.1921
        self.assertAlmostEqual(res.w_safe, 0.192103, places=4)
        # 3 個獨立真人應為 3 個連通分量，有效權重 = 0.8 * 3 = 2.4
        self.assertAlmostEqual(res.w_scam, 2.4, places=4)
        # 群眾風險分數應被真人主導（> 0.92）
        self.assertGreater(res.crowd_risk_score, 0.92)

    def test_pending_pool_collusion_blocked_and_independent_promoted(self) -> None:
        """同群組分身即使 W >= 0.6 仍不能單獨觸發共識；須 >= 3 個獨立連通分量才能晉升。"""
        entity_val = "line_scam_test"

        # 先放入 3 個「高度關聯」帳號（同一連通分量）
        for i in range(3):
            uid = f"collude_{i}"
            self.db.upsert_user_node(
                UserNode(
                    user_id=uid,
                    active_boards=["Bunco", "Lifeismoney"],
                    recent_threads=["T_SAME_1"],
                    trust_weight=0.7,
                )
            )
            self.mod_b.submit_feedback(
                PendingFeedback(
                    entity_type=EntityType.LINE_ID,
                    entity_value=entity_val,
                    narrative="假冒專員誘導匯款",
                    user_id=uid,
                    label=ReportLabel.SCAM,
                )
            )

        promoted, _, _ = self.mod_b.evaluate_pending_promotion(
            EntityType.LINE_ID, entity_val
        )
        self.assertFalse(promoted)
        self.assertEqual(
            len(self.db.get_reports_for_entity(EntityType.LINE_ID, entity_val)), 0
        )

        # 再加入 2 個與前面彼此獨立的高信譽帳號（加上前面 1 個連通分量，共 3 個獨立分量）
        for i in range(2):
            uid = f"indep_{i}"
            self.db.upsert_user_node(
                UserNode(
                    user_id=uid,
                    active_boards=[f"UniqueBoard_{i}"],
                    recent_threads=[f"UniqueThread_{i}"],
                    trust_weight=0.85,
                )
            )
            self.mod_b.submit_feedback(
                PendingFeedback(
                    entity_type=EntityType.LINE_ID,
                    entity_value=entity_val,
                    narrative="假冒專員誘導匯款",
                    user_id=uid,
                    label=ReportLabel.SCAM,
                )
            )

        promoted2, direction, count = self.mod_b.evaluate_pending_promotion(
            EntityType.LINE_ID, entity_val
        )
        self.assertTrue(promoted2)
        self.assertEqual(direction, ReportLabel.SCAM)
        self.assertEqual(count, 5)
        self.assertEqual(
            len(self.db.get_reports_for_entity(EntityType.LINE_ID, entity_val)), 5
        )

    def test_165_blacklist_hit(self) -> None:
        self.db.upsert_blacklist_entry(
            BlacklistEntry(
                entity_type=EntityType.URL,
                entity_value="165-hit.tw",
                category="假投資",
            )
        )
        res = self.mod_b.evaluate_entities(
            ExtractedEntities(narrative="test", urls=["165-hit.tw"])
        )
        self.assertTrue(res.hit_165_blacklist)
        self.assertEqual(len(res.hit_blacklist_entries), 1)


if __name__ == "__main__":
    unittest.main()
