"""模組 A（LLM 語意與 RAG 案例相似度）單元測試。"""

from pathlib import Path
import tempfile
import unittest
from typing import Any, Dict, List
from unittest.mock import patch

from src.database import DatabaseManager
from src.module_a import SemanticRAGModule, detect_psychological_tactics
from src.schemas import ScamCase


class _FakeVectorRetriever:
    """測試用向量檢索器替身。"""

    def __init__(self, hits: List[Dict[str, Any]]) -> None:
        self._hits = hits

    def query_similar(self, query_text: str, top_k: int) -> List[Dict[str, Any]]:
        return self._hits[:top_k]


class TestModuleA(unittest.TestCase):
    """驗證話術拆解、RAG 檢索補全與 LLM/降級推論流程。"""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db = DatabaseManager(db_path=Path(self.temp_dir.name) / "test_mod_a.db")
        self.db.upsert_scam_case(
            ScamCase(
                case_id="PTT_001",
                title="[心得] 假投資飆股群組詐騙",
                content="加入 LINE 老師帶單，保證獲利穩賺不賠，最後無法出金。",
                scam_type="假投資",
                source="ptt",
            )
        )

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_detect_psychological_tactics(self) -> None:
        scam_text = "老師帶單保證獲利！限時名額請立即加 LINE 私下交易，並先匯款儲值。"
        tactics, score = detect_psychological_tactics(scam_text)
        self.assertGreaterEqual(len(tactics), 3)
        self.assertGreaterEqual(score, 0.8)

        normal_text = "明天中午一起去吃牛肉麵好嗎？"
        normal_tactics, normal_score = detect_psychological_tactics(normal_text)
        self.assertEqual(normal_tactics, [])
        self.assertEqual(normal_score, 0.0)

    def test_rag_retrieval_and_fallback_scoring(self) -> None:
        fake_vs = _FakeVectorRetriever(
            hits=[
                {
                    "case_id": "PTT_001",
                    "document": "假投資飆股群組",
                    "metadata": {"title": "[心得] 假投資飆股群組詐騙"},
                    "distance": 0.2,
                }
            ]
        )
        module_a = SemanticRAGModule(
            db=self.db, vector_store=fake_vs, use_llm_by_default=False
        )
        result = module_a.analyze("朋友推薦我加 LINE 老師帶單，說保證獲利穩賺不賠")

        self.assertFalse(result.used_llm)
        self.assertGreaterEqual(result.ai_risk_score, 0.7)
        self.assertEqual(len(result.similar_cases), 1)
        self.assertEqual(result.similar_cases[0].case_id, "PTT_001")
        self.assertIn("假投資飆股群組詐騙", result.explanation)

    def test_llm_integration_and_graceful_fallback(self) -> None:
        fake_vs = _FakeVectorRetriever(hits=[])
        module_a = SemanticRAGModule(
            db=self.db, vector_store=fake_vs, use_llm_by_default=True
        )

        # 模擬 API Key 存在且 LLM 回傳正常結構化結果
        with patch("config.LLM_API_KEY", "dummy-key"), patch.object(
            SemanticRAGModule,
            "_call_llm",
            return_value={
                "ai_risk_score": 0.92,
                "matched_tactics": ["保證高報酬／低風險誘因"],
                "explanation": "此訊息以穩賺不賠誘騙加入群組，屬於典型假投資話術。",
            },
        ):
            res_llm = module_a.analyze("穩賺不賠飆股群組")
            self.assertTrue(res_llm.used_llm)
            self.assertEqual(res_llm.ai_risk_score, 0.92)
            self.assertIn("假投資話術", res_llm.explanation)

        # 模擬 LLM 呼叫失敗時自動降級，不會拋出例外
        with patch("config.LLM_API_KEY", "dummy-key"), patch.object(
            SemanticRAGModule, "_call_llm", return_value=None
        ):
            res_fb = module_a.analyze("穩賺不賠飆股群組")
            self.assertFalse(res_fb.used_llm)
            self.assertGreater(res_fb.ai_risk_score, 0.2)


if __name__ == "__main__":
    unittest.main()
