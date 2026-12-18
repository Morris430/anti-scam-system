"""165 Open Data 與歷史案例匯入模組單元測試。"""

import csv
import json
from pathlib import Path
import tempfile
import unittest
from typing import List

from src.database import DatabaseManager
from src.entity_extractor import extract_with_regex
from src.ingestion import ingest_blacklist_file, ingest_scam_cases_file
from src.schemas import EntityType, ScamCase


class _FakeVectorStore:
    """測試用向量庫替身，驗證案例是否正確送入索引。"""

    def __init__(self) -> None:
        self.indexed_cases: List[ScamCase] = []

    def upsert_cases(self, cases: List[ScamCase]) -> int:
        self.indexed_cases.extend(cases)
        return len(cases)


class TestDataIngestion(unittest.TestCase):
    """測試 165 CSV/JSON 清洗正規化與案例雙寫入流程。"""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.base_path = Path(self.temp_dir.name)
        self.db = DatabaseManager(db_path=self.base_path / "test_ingest.db")

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_ingest_165_csv_and_query_alignment(self) -> None:
        """驗證匯入 165 資料時能正確正規化並與線上萃取鍵值完全對齊。"""
        csv_path = self.base_path / "165_sample.csv"
        with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["網站名稱", "網址", "詐騙LINE ID", "電話", "類別", "通報日期"],
            )
            writer.writeheader()
            writer.writerow(
                {
                    "網站名稱": "假投資網站",
                    "網址": "https://www.Fake-Invest.com/login/",
                    "詐騙LINE ID": "@VIP888 ",
                    "電話": "+886-912-345-678",
                    "類別": "假投資",
                    "通報日期": "2026-10-01",
                }
            )

        summary = ingest_blacklist_file(csv_path, db=self.db)
        self.assertEqual(summary.blacklist_inserted, 3)
        self.assertEqual(summary.skipped_rows, 0)

        # 模擬線上使用者輸入不同格式的查詢文字，驗證萃取後能否精準命中 SQLite 黑名單
        query = "請點 fake-invest.com/login 或打 0912345678，也可加 LINE: @vip888"
        extracted = extract_with_regex(query)

        for entity_type, entity_value in extracted.to_entity_pairs():
            entry = self.db.get_blacklist_entry(entity_type, entity_value)
            self.assertIsNotNone(
                entry, f"預期命中黑名單但未命中：{entity_type.value}={entity_value}"
            )
            self.assertEqual(entry.category, "假投資")

    def test_ingest_scam_cases_sqlite_and_vector_store(self) -> None:
        """驗證歷史案例匯入時同步寫入 SQLite 與 VectorStore，並自動萃取實體。"""
        cases_path = self.base_path / "ptt_cases.json"
        payload = [
            {
                "case_id": "PTT_001",
                "title": "[心得] 釣魚連結詐騙",
                "content": "收到簡訊叫我點擊 bit.ly/scam999 並聯繫 LINE: scam999",
                "scam_type": "釣魚簡訊",
                "source": "ptt",
                "published_at": "2026-09-30T12:00:00",
            },
            {
                "case_id": "EMPTY_ROW",
                "title": "",
                "content": "",
            },
        ]
        with cases_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)

        fake_vs = _FakeVectorStore()
        summary = ingest_scam_cases_file(cases_path, db=self.db, vector_store=fake_vs)

        self.assertEqual(summary.cases_inserted_sqlite, 1)
        self.assertEqual(summary.cases_indexed_vector, 1)
        self.assertEqual(summary.skipped_rows, 1)

        stored_case = self.db.get_scam_case("PTT_001")
        self.assertIsNotNone(stored_case)
        self.assertEqual(stored_case.entities.urls, ["bit.ly/scam999"])
        self.assertEqual(stored_case.entities.line_ids, ["scam999"])
        self.assertEqual(len(fake_vs.indexed_cases), 1)
        self.assertEqual(fake_vs.indexed_cases[0].case_id, "PTT_001")


if __name__ == "__main__":
    unittest.main()
