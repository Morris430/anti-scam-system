"""Week 1 基礎架構驗證測試（config、schemas、database）。"""

import tempfile
import unittest
from pathlib import Path

import config
from src.database import DatabaseManager
from src.schemas import (
    BlacklistEntry,
    EntityReport,
    EntityType,
    ExtractedEntities,
    PendingFeedback,
    PendingStatus,
    ReportLabel,
    ScamCase,
    UserNode,
)


class TestWeek1Foundation(unittest.TestCase):
    """驗證設定檔、資料模型與 SQLite CRUD 操作。"""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "test_anti_scam.db"
        self.db = DatabaseManager(db_path=self.db_path)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_config_hyperparameters(self) -> None:
        """確認超參數嚴格對齊 SPEC.md。"""
        self.assertEqual(config.JACCARD_THRESHOLD, 0.6)
        self.assertEqual(config.CLUSTER_DISCOUNT_GAMMA, 0.2)
        self.assertEqual(config.BETA_MAX, 0.6)
        self.assertEqual(config.FUSION_TAU, 1.5)
        self.assertEqual(config.PENDING_MIN_INDEPENDENT_NODES, 3)
        self.assertEqual(config.PENDING_MIN_NODE_WEIGHT, 0.6)
        self.assertEqual(config.GUEST_STATIC_TRUST, 0.05)

    def test_database_crud_flow(self) -> None:
        """測試黑名單、節點、評價、Pending Pool 與案例之讀寫。"""
        # 1. Blacklist
        bl = BlacklistEntry(
            entity_type=EntityType.URL,
            entity_value="https://fake-shop.example.com",
            category="假網拍",
        )
        self.db.upsert_blacklist_entry(bl)
        fetched_bl = self.db.get_blacklist_entry(
            EntityType.URL, "https://fake-shop.example.com"
        )
        self.assertIsNotNone(fetched_bl)
        self.assertEqual(fetched_bl.category, "假網拍")

        # 2. UserNode
        node = UserNode(
            user_id="ptt_user_01",
            account_age_days=1200,
            total_posts=350,
            active_boards=["Bunco", "Gossiping", "Lifeismoney"],
            recent_threads=["M.1700000001.A.001"],
            recent_30d_activity=25,
            static_trust=0.85,
            dynamic_accuracy=0.90,
            trust_weight=0.88,
        )
        self.db.upsert_user_node(node)
        fetched_node = self.db.get_user_node("ptt_user_01")
        self.assertIsNotNone(fetched_node)
        self.assertEqual(fetched_node.active_boards, ["Bunco", "Gossiping", "Lifeismoney"])

        # 3. EntityReport
        report = EntityReport(
            entity_type=EntityType.LINE_ID,
            entity_value="scam123",
            user_id="ptt_user_01",
            label=ReportLabel.SCAM,
            comment="假投資群組專員",
        )
        report_id = self.db.add_entity_report(report)
        self.assertGreater(report_id, 0)
        reports = self.db.get_reports_for_entity(EntityType.LINE_ID, "scam123")
        self.assertEqual(len(reports), 1)
        self.assertEqual(reports[0].label, ReportLabel.SCAM)

        # 4. PendingFeedback
        fb = PendingFeedback(
            entity_type=EntityType.LINE_ID,
            entity_value="scam123",
            narrative="保證獲利穩賺不賠，請加專員 LINE",
            user_id="guest_001",
            label=ReportLabel.SCAM,
        )
        fb_id = self.db.add_pending_feedback(fb)
        pending_list = self.db.get_pending_feedbacks(
            entity_type=EntityType.LINE_ID, entity_value="scam123"
        )
        self.assertEqual(len(pending_list), 1)
        self.db.update_pending_status(fb_id, PendingStatus.APPROVED)
        self.assertEqual(
            len(
                self.db.get_pending_feedbacks(
                    entity_type=EntityType.LINE_ID,
                    entity_value="scam123",
                    status=PendingStatus.PENDING,
                )
            ),
            0,
        )

        # 5. ScamCase
        case = ScamCase(
            case_id="PTT_001",
            title="[心得] 假冒銀行簡訊釣魚連結",
            content="收到簡訊說帳戶異常，點擊 bit.ly/xyz 後要求輸入網銀帳密。",
            scam_type="釣魚簡訊",
            entities=ExtractedEntities(
                narrative="帳戶異常請點擊連結驗證",
                urls=["bit.ly/xyz"],
            ),
        )
        self.db.upsert_scam_case(case)
        fetched_case = self.db.get_scam_case("PTT_001")
        self.assertIsNotNone(fetched_case)
        self.assertEqual(fetched_case.entities.urls, ["bit.ly/xyz"])


if __name__ == "__main__":
    unittest.main()
