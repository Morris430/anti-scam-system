"""165 Open Data 與歷史防詐案例資料清洗及匯入模組。

複用 src.entity_extractor 的正規化函式，確保匯入資料庫之實體鍵值
與線上查詢階段萃取出的鍵值格式完全一致，同步寫入 SQLite 與 ChromaDB。
"""

import csv
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Protocol

from src.database import DatabaseManager
from src.entity_extractor import (
    extract_with_regex,
    normalize_bank_account,
    normalize_line_id,
    normalize_phone,
    normalize_url,
)
from src.schemas import BlacklistEntry, EntityType, ExtractedEntities, ScamCase


class VectorStoreProtocol(Protocol):
    """向量知識庫介面協定，便於測試替換與解耦。"""

    def upsert_cases(self, cases: List[ScamCase]) -> int:
        ...


@dataclass
class IngestionSummary:
    """匯入結果統計摘要。"""

    blacklist_inserted: int = 0
    cases_inserted_sqlite: int = 0
    cases_indexed_vector: int = 0
    skipped_rows: int = 0


def normalize_entity_value(entity_type: EntityType, raw_value: str) -> str:
    """依實體類型呼叫對應的共用正規化函式。"""
    if not raw_value:
        return ""
    if entity_type == EntityType.URL:
        return normalize_url(raw_value)
    if entity_type == EntityType.LINE_ID:
        return normalize_line_id(raw_value)
    if entity_type == EntityType.PHONE:
        return normalize_phone(raw_value)
    if entity_type == EntityType.BANK_ACCOUNT:
        return normalize_bank_account(raw_value)
    return raw_value.strip()


def _parse_datetime(value: Optional[str]) -> Optional[datetime]:
    """嘗試解析常見的 ISO、台灣西元日期與民國年月格式（如 11412）。"""
    if not value or not str(value).strip():
        return None
    text = str(value).strip()
    if text.isdigit() and len(text) == 5:
        roc_year = int(text[:3])
        month = int(text[3:])
        if 1 <= month <= 12:
            return datetime(roc_year + 1911, month, 1)

    for fmt in (
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y/%m/%d %H:%M:%S",
        "%Y/%m/%d %H:%M",
        "%Y-%m-%d",
        "%Y/%m/%d",
    ):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        return None


def _load_records(file_path: Path) -> List[Dict[str, Any]]:
    """從 CSV、JSON 或 JSONL 檔案載入紀錄清單。"""
    suffix = file_path.suffix.lower()
    if suffix == ".csv":
        with file_path.open("r", encoding="utf-8-sig", newline="") as f:
            return [dict(row) for row in csv.DictReader(f)]
    if suffix == ".json":
        with file_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            return data
        if isinstance(data, dict) and "records" in data:
            return list(data["records"])
        raise ValueError(f"不支援的 JSON 結構：{file_path}")
    if suffix == ".jsonl":
        records: List[Dict[str, Any]] = []
        with file_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line))
        return records
    raise ValueError(f"不支援的檔案格式：{file_path.suffix}")


def _extract_blacklist_entries_from_row(
    row: Dict[str, Any], default_source: str = "165_open_data"
) -> List[BlacklistEntry]:
    """將單筆 165 CSV/JSON 紀錄轉換為一或多筆正規化之 BlacklistEntry。"""
    entries: List[BlacklistEntry] = []
    source = str(row.get("source") or default_source).strip()
    category = (
        row.get("category")
        or row.get("scam_type")
        or row.get("類別")
        or row.get("詐騙類型")
        or row.get("網站性質")
    )
    description = (
        row.get("description")
        or row.get("網站名稱")
        or row.get("賣場名稱")
        or row.get("備註")
        or row.get("聲請單位")
    )
    reported_at = _parse_datetime(
        row.get("reported_at")
        or row.get("統計日期")
        or row.get("統計結束日期")
        or row.get("統計起始日期")
        or row.get("通報日期")
        or row.get("發布日期")
        or row.get("民國年月")
    )

    # 格式一：明確指定 entity_type 與 entity_value
    raw_type = row.get("entity_type")
    raw_val = row.get("entity_value")
    if raw_type and raw_val:
        etype = EntityType(str(raw_type).strip().lower())
        norm_val = normalize_entity_value(etype, str(raw_val))
        if norm_val:
            entries.append(
                BlacklistEntry(
                    entity_type=etype,
                    entity_value=norm_val,
                    source=source,
                    category=str(category).strip() if category else None,
                    description=str(description).strip() if description else None,
                    reported_at=reported_at,
                )
            )
        return entries

    # 格式二：165 Open Data 常見多欄位寬表（網址 / LINE ID / 電話 / 銀行帳號）
    field_mapping = {
        EntityType.URL: ("url", "網址", "網站網址", "網域", "domain"),
        EntityType.LINE_ID: ("line_id", "LINE ID", "詐騙LINE ID", "帳號ID"),
        EntityType.PHONE: ("phone", "電話", "聯絡電話", "詐騙電話"),
        EntityType.BANK_ACCOUNT: ("bank_account", "銀行帳號", "人頭帳號", "帳號"),
    }

    for etype, candidate_keys in field_mapping.items():
        for key in candidate_keys:
            val = row.get(key)
            if val and str(val).strip():
                norm_val = normalize_entity_value(etype, str(val))
                if norm_val:
                    entries.append(
                        BlacklistEntry(
                            entity_type=etype,
                            entity_value=norm_val,
                            source=source,
                            category=str(category).strip() if category else None,
                            description=(
                                str(description).strip() if description else None
                            ),
                            reported_at=reported_at,
                        )
                    )
                break
    return entries


def ingest_blacklist_file(
    file_path: Path,
    db: DatabaseManager,
    default_source: str = "165_open_data",
) -> IngestionSummary:
    """讀取 165 Open Data 檔案，正規化後批次寫入 SQLite blacklist_entities 表。"""
    records = _load_records(Path(file_path))
    summary = IngestionSummary()
    batch_entries: List[BlacklistEntry] = []

    for row in records:
        entries = _extract_blacklist_entries_from_row(row, default_source=default_source)
        if not entries:
            summary.skipped_rows += 1
            continue
        batch_entries.extend(entries)

    if batch_entries:
        summary.blacklist_inserted = db.upsert_blacklist_entries_batch(batch_entries)

    return summary


def ingest_scam_cases_records(
    records: Iterable[Dict[str, Any]],
    db: DatabaseManager,
    vector_store: Optional[VectorStoreProtocol] = None,
) -> IngestionSummary:
    """將歷史防詐案例紀錄同時寫入 SQLite 與 ChromaDB 向量庫。"""
    summary = IngestionSummary()
    valid_cases: List[ScamCase] = []

    for idx, row in enumerate(records, start=1):
        title = str(row.get("title") or row.get("標題") or "").strip()
        content = str(
            row.get("content") or row.get("內文") or row.get("發佈內容") or ""
        ).strip()
        if not title and not content:
            summary.skipped_rows += 1
            continue

        raw_no = row.get("編號")
        default_id = f"NPA165_{raw_no}" if raw_no else f"CASE_{idx:05d}"
        case_id = str(row.get("case_id") or default_id).strip()
        scam_type = row.get("scam_type") or row.get("詐騙類型")
        default_source = "165_open_data" if raw_no else "ptt"
        source = str(row.get("source") or default_source).strip()
        published_at = _parse_datetime(
            row.get("published_at") or row.get("發布時間") or row.get("發佈時間")
        )

        raw_entities = row.get("entities")
        if isinstance(raw_entities, dict):
            entities = ExtractedEntities.model_validate(raw_entities)
        else:
            entities = extract_with_regex(f"{title}\n{content}")

        case = ScamCase(
            case_id=case_id,
            title=title or content[:40],
            content=content,
            scam_type=str(scam_type).strip() if scam_type else None,
            source=source,
            published_at=published_at,
            entities=entities,
        )
        db.upsert_scam_case(case)
        summary.cases_inserted_sqlite += 1
        valid_cases.append(case)

    if vector_store is not None and valid_cases:
        summary.cases_indexed_vector = vector_store.upsert_cases(valid_cases)

    return summary


def ingest_scam_cases_file(
    file_path: Path,
    db: DatabaseManager,
    vector_store: Optional[VectorStoreProtocol] = None,
) -> IngestionSummary:
    """從 JSON / JSONL / CSV 檔案讀取歷史防詐案例並匯入 SQLite 與 ChromaDB。"""
    records = _load_records(Path(file_path))
    return ingest_scam_cases_records(records, db=db, vector_store=vector_store)
