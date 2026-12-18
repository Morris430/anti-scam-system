"""Streamlit 展示介面輔助邏輯（角色切換模擬器與 Pending Pool 閉環）測試。"""

from pathlib import Path
import tempfile
import unittest

from src.database import DatabaseManager
from src.demo_helpers import seed_demo_data_if_empty, submit_persona_feedback
from src.module_c import DecisionFusionModule
from src.schemas import EntityType, ReportLabel


class TestDemoHelpers(unittest.TestCase):
    """驗證角色切換與 Pending Pool 互動閉環。"""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db = DatabaseManager(db_path=Path(self.temp_dir.name) / "test_demo.db")
        seed_demo_data_if_empty(self.db)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_seed_demo_data_idempotent(self) -> None:
        self.assertIsNotNone(self.db.get_user_node("ptt_vet_alpha"))
        self.assertIsNotNone(self.db.get_user_node("sybil_clone_01"))
        self.assertIsNotNone(self.db.get_user_node("guest_visitor"))
        self.assertIsNotNone(
            self.db.get_blacklist_entry(EntityType.URL, "bit.ly/post-verify-tw")
        )
        # 重複呼叫不應重複新增
        second = seed_demo_data_if_empty(self.db)
        self.assertEqual(second["blacklist"], 0)
        self.assertEqual(second["cases"], 0)

    def test_persona_switcher_feedback_and_reassessment(self) -> None:
        target_url = "vip-alpha99.tw"
        query = f"老師帶單保證獲利！請點 https://{target_url}"

        # 1. 免洗分身與訪客送出「安全（洗白）」回饋，不應晉升
        for uid in ("sybil_clone_01", "sybil_clone_02", "guest_visitor"):
            promoted, _ = submit_persona_feedback(
                db=self.db,
                user_id=uid,
                entity_type=EntityType.URL,
                entity_value=target_url,
                narrative=query,
                label=ReportLabel.SAFE,
            )
            self.assertFalse(promoted)

        # 2. 三位獨立 PTT 資深高信譽用戶依序送出「確認詐騙」回饋
        for idx, uid in enumerate(("ptt_vet_alpha", "ptt_vet_beta", "ptt_vet_gamma")):
            promoted, _ = submit_persona_feedback(
                db=self.db,
                user_id=uid,
                entity_type=EntityType.URL,
                entity_value=target_url,
                narrative=query,
                label=ReportLabel.SCAM,
            )
            if idx < 2:
                self.assertFalse(promoted)
            else:
                self.assertTrue(promoted)

        # 3. 重新評估後，群眾信任模組應已反映該共識（W_total > 0, beta > 0）
        pipeline = DecisionFusionModule(db=self.db, vector_store=None)
        result = pipeline.assess(query, use_llm=False)
        self.assertGreater(result.w_total, 2.0)
        self.assertGreater(result.beta, 0.3)
        self.assertEqual(result.crowd_risk_score, 1.0)


if __name__ == "__main__":
    unittest.main()
