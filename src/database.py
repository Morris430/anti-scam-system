"""SQLite 資料庫管理與 CRUD 操作模組。

負責管理 165 官方黑名單、PTT 社群節點、實體評價紀錄、
Pending Pool（待驗證緩衝區）與歷史詐騙案例中繼資料。
"""

from contextlib import contextmanager
from datetime import datetime
import json
from pathlib import Path
import sqlite3
from typing import Iterator, List, Optional

import config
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
    utc_now,
)


def _to_iso(dt: Optional[datetime]) -> Optional[str]:
    """將 datetime 轉為 ISO-8601 字串。"""
    return dt.isoformat() if dt is not None else None


def _from_iso(value: Optional[str]) -> Optional[datetime]:
    """將 ISO-8601 字串還原為 datetime。"""
    return datetime.fromisoformat(value) if value else None


class DatabaseManager:
    """系統 SQLite 資料庫操作封裝。"""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path: Path = Path(db_path) if db_path else config.SQLITE_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """建立資料庫連線並於結束時自動 commit / close。"""
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_db(self) -> None:
        """建立系統所需之資料表與查詢索引。"""
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS blacklist_entities (
                    entity_type TEXT NOT NULL,
                    entity_value TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT '165_open_data',
                    category TEXT,
                    description TEXT,
                    reported_at TEXT,
                    PRIMARY KEY (entity_type, entity_value)
                );

                CREATE TABLE IF NOT EXISTS user_nodes (
                    user_id TEXT PRIMARY KEY,
                    source TEXT NOT NULL DEFAULT 'ptt',
                    account_age_days INTEGER NOT NULL DEFAULT 0,
                    total_posts INTEGER NOT NULL DEFAULT 0,
                    active_boards_json TEXT NOT NULL DEFAULT '[]',
                    recent_threads_json TEXT NOT NULL DEFAULT '[]',
                    recent_30d_activity INTEGER NOT NULL DEFAULT 0,
                    static_trust REAL NOT NULL DEFAULT 0.05,
                    dynamic_accuracy REAL NOT NULL DEFAULT 0.5,
                    trust_weight REAL NOT NULL DEFAULT 0.05
                );

                CREATE TABLE IF NOT EXISTS entity_reports (
                    report_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    entity_type TEXT NOT NULL,
                    entity_value TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    label TEXT NOT NULL,
                    comment TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_entity_reports_lookup
                    ON entity_reports (entity_type, entity_value);

                CREATE TABLE IF NOT EXISTS pending_pool (
                    feedback_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    entity_type TEXT NOT NULL,
                    entity_value TEXT NOT NULL,
                    narrative TEXT NOT NULL DEFAULT '',
                    user_id TEXT NOT NULL,
                    label TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    created_at TEXT NOT NULL,
                    resolved_at TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_pending_pool_status_entity
                    ON pending_pool (status, entity_type, entity_value);

                CREATE TABLE IF NOT EXISTS scam_cases (
                    case_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    scam_type TEXT,
                    source TEXT NOT NULL DEFAULT 'ptt',
                    published_at TEXT,
                    entities_json TEXT
                );
                """
            )

    # ------------------------------------------------------------------
    # Blacklist Entities (165 Open Data & 共識黑名單)
    # ------------------------------------------------------------------
    def upsert_blacklist_entry(self, entry: BlacklistEntry) -> None:
        """新增或更新單筆黑名單實體。"""
        self.upsert_blacklist_entries_batch([entry])

    def upsert_blacklist_entries_batch(self, entries: List[BlacklistEntry]) -> int:
        """批次新增或更新黑名單實體，大幅提升大量 165 Open Data 匯入效能。"""
        if not entries:
            return 0
        rows = [
            (
                e.entity_type.value,
                e.entity_value,
                e.source,
                e.category,
                e.description,
                _to_iso(e.reported_at),
            )
            for e in entries
        ]
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO blacklist_entities (
                    entity_type, entity_value, source, category, description, reported_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(entity_type, entity_value) DO UPDATE SET
                    source = excluded.source,
                    category = COALESCE(excluded.category, blacklist_entities.category),
                    description = COALESCE(excluded.description, blacklist_entities.description),
                    reported_at = COALESCE(excluded.reported_at, blacklist_entities.reported_at);
                """,
                rows,
            )
        return len(rows)

    def get_blacklist_entry(
        self, entity_type: EntityType, entity_value: str
    ) -> Optional[BlacklistEntry]:
        """查詢指定實體是否在黑名單中。"""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM blacklist_entities
                WHERE entity_type = ? AND entity_value = ?;
                """,
                (entity_type.value, entity_value),
            ).fetchone()

        if row is None:
            return None

        return BlacklistEntry(
            entity_type=EntityType(row["entity_type"]),
            entity_value=row["entity_value"],
            source=row["source"],
            category=row["category"],
            description=row["description"],
            reported_at=_from_iso(row["reported_at"]),
        )

    # ------------------------------------------------------------------
    # User Nodes (社群圖譜節點)
    # ------------------------------------------------------------------
    def upsert_user_node(self, node: UserNode) -> None:
        """新增或更新社群使用者節點。"""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO user_nodes (
                    user_id, source, account_age_days, total_posts,
                    active_boards_json, recent_threads_json,
                    recent_30d_activity, static_trust, dynamic_accuracy, trust_weight
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(user_id) DO UPDATE SET
                    source = excluded.source,
                    account_age_days = excluded.account_age_days,
                    total_posts = excluded.total_posts,
                    active_boards_json = excluded.active_boards_json,
                    recent_threads_json = excluded.recent_threads_json,
                    recent_30d_activity = excluded.recent_30d_activity,
                    static_trust = excluded.static_trust,
                    dynamic_accuracy = excluded.dynamic_accuracy,
                    trust_weight = excluded.trust_weight;
                """,
                (
                    node.user_id,
                    node.source,
                    node.account_age_days,
                    node.total_posts,
                    json.dumps(node.active_boards, ensure_ascii=False),
                    json.dumps(node.recent_threads, ensure_ascii=False),
                    node.recent_30d_activity,
                    node.static_trust,
                    node.dynamic_accuracy,
                    node.trust_weight,
                ),
            )

    def get_user_node(self, user_id: str) -> Optional[UserNode]:
        """依 user_id 取得社群節點資料。"""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM user_nodes WHERE user_id = ?;", (user_id,)
            ).fetchone()

        if row is None:
            return None

        return UserNode(
            user_id=row["user_id"],
            source=row["source"],
            account_age_days=row["account_age_days"],
            total_posts=row["total_posts"],
            active_boards=json.loads(row["active_boards_json"]),
            recent_threads=json.loads(row["recent_threads_json"]),
            recent_30d_activity=row["recent_30d_activity"],
            static_trust=row["static_trust"],
            dynamic_accuracy=row["dynamic_accuracy"],
            trust_weight=row["trust_weight"],
        )

    # ------------------------------------------------------------------
    # Entity Reports (社群評價紀錄)
    # ------------------------------------------------------------------
    def add_entity_report(self, report: EntityReport) -> int:
        """新增一筆社群實體評價紀錄並回傳 report_id。"""
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO entity_reports (
                    entity_type, entity_value, user_id, label, comment, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?);
                """,
                (
                    report.entity_type.value,
                    report.entity_value,
                    report.user_id,
                    report.label.value,
                    report.comment,
                    _to_iso(report.created_at),
                ),
            )
            return int(cursor.lastrowid)

    def get_reports_for_entity(
        self, entity_type: EntityType, entity_value: str
    ) -> List[EntityReport]:
        """取得針對指定實體的所有評價紀錄（依時間新到舊排序）。"""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM entity_reports
                WHERE entity_type = ? AND entity_value = ?
                ORDER BY created_at DESC;
                """,
                (entity_type.value, entity_value),
            ).fetchall()

        return [
            EntityReport(
                report_id=row["report_id"],
                entity_type=EntityType(row["entity_type"]),
                entity_value=row["entity_value"],
                user_id=row["user_id"],
                label=ReportLabel(row["label"]),
                comment=row["comment"],
                created_at=_from_iso(row["created_at"]) or utc_now(),
            )
            for row in rows
        ]

    # ------------------------------------------------------------------
    # Pending Pool (防資料投毒待驗證緩衝區)
    # ------------------------------------------------------------------
    def add_pending_feedback(self, feedback: PendingFeedback) -> int:
        """將使用者回饋寫入 Pending Pool 並回傳 feedback_id。"""
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO pending_pool (
                    entity_type, entity_value, narrative, user_id,
                    label, status, created_at, resolved_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    feedback.entity_type.value,
                    feedback.entity_value,
                    feedback.narrative,
                    feedback.user_id,
                    feedback.label.value,
                    feedback.status.value,
                    _to_iso(feedback.created_at),
                    _to_iso(feedback.resolved_at),
                ),
            )
            return int(cursor.lastrowid)

    def get_pending_feedbacks(
        self,
        entity_type: Optional[EntityType] = None,
        entity_value: Optional[str] = None,
        status: PendingStatus = PendingStatus.PENDING,
    ) -> List[PendingFeedback]:
        """查詢 Pending Pool 回饋紀錄。"""
        conditions = ["status = ?"]
        params: List[str] = [status.value]

        if entity_type is not None:
            conditions.append("entity_type = ?")
            params.append(entity_type.value)
        if entity_value is not None:
            conditions.append("entity_value = ?")
            params.append(entity_value)

        where_clause = " AND ".join(conditions)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM pending_pool WHERE {where_clause} ORDER BY created_at ASC;",
                params,
            ).fetchall()

        return [
            PendingFeedback(
                feedback_id=row["feedback_id"],
                entity_type=EntityType(row["entity_type"]),
                entity_value=row["entity_value"],
                narrative=row["narrative"],
                user_id=row["user_id"],
                label=ReportLabel(row["label"]),
                status=PendingStatus(row["status"]),
                created_at=_from_iso(row["created_at"]) or utc_now(),
                resolved_at=_from_iso(row["resolved_at"]),
            )
            for row in rows
        ]

    def update_pending_status(
        self, feedback_id: int, status: PendingStatus
    ) -> None:
        """更新指定 Pending Feedback 的審核狀態與處理時間。"""
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE pending_pool
                SET status = ?, resolved_at = ?
                WHERE feedback_id = ?;
                """,
                (status.value, _to_iso(utc_now()), feedback_id),
            )

    # ------------------------------------------------------------------
    # Scam Cases (歷史防詐案例)
    # ------------------------------------------------------------------
    def upsert_scam_case(self, case: ScamCase) -> None:
        """新增或更新歷史防詐案例。"""
        entities_json = (
            case.entities.model_dump_json() if case.entities is not None else None
        )
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO scam_cases (
                    case_id, title, content, scam_type, source, published_at, entities_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(case_id) DO UPDATE SET
                    title = excluded.title,
                    content = excluded.content,
                    scam_type = excluded.scam_type,
                    source = excluded.source,
                    published_at = excluded.published_at,
                    entities_json = excluded.entities_json;
                """,
                (
                    case.case_id,
                    case.title,
                    case.content,
                    case.scam_type,
                    case.source,
                    _to_iso(case.published_at),
                    entities_json,
                ),
            )

    def get_scam_case(self, case_id: str) -> Optional[ScamCase]:
        """依 case_id 取得歷史防詐案例。"""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM scam_cases WHERE case_id = ?;", (case_id,)
            ).fetchone()

        if row is None:
            return None

        entities = (
            ExtractedEntities.model_validate_json(row["entities_json"])
            if row["entities_json"]
            else None
        )
        return ScamCase(
            case_id=row["case_id"],
            title=row["title"],
            content=row["content"],
            scam_type=row["scam_type"],
            source=row["source"],
            published_at=_from_iso(row["published_at"]),
            entities=entities,
        )
