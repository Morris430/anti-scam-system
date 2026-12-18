"""Streamlit 展示介面之角色切換模擬器與系統初始化輔助模組。

提供：
1. SPEC.md 規劃的三類展示身分（PTT 資深高信譽用戶、免洗分身帳號、一般訪客）。
2. Demo 範例 165 黑名單與歷史案例自動播種。
3. Pending Pool 回饋送出與即時閘門晉升檢查封裝。
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import config
from src.database import DatabaseManager
from src.entity_extractor import extract_with_regex
from src.module_b import TrustEvaluationModule
from src.schemas import (
    BlacklistEntry,
    EntityType,
    PendingFeedback,
    PendingStatus,
    PersonaType,
    ReportLabel,
    ScamCase,
    UserNode,
    utc_now,
)


@dataclass(frozen=True)
class PersonaProfile:
    """角色模擬器選項描述。"""

    persona_type: PersonaType
    user_id: str
    display_name: str
    description: str


DEMO_PERSONAS: List[PersonaProfile] = [
    PersonaProfile(
        persona_type=PersonaType.PTT_VETERAN,
        user_id="ptt_vet_alpha",
        display_name="PTT 資深用戶 A（Bunco/Lifeismoney）",
        description="註冊 5 年、跨版活躍、歷史回報準確（W_i = 0.86，獨立節點 1）",
    ),
    PersonaProfile(
        persona_type=PersonaType.PTT_VETERAN,
        user_id="ptt_vet_beta",
        display_name="PTT 資深用戶 B（MobileComm/Tech_Job）",
        description="註冊 4 年、跨版活躍、歷史回報準確（W_i = 0.82，獨立節點 2）",
    ),
    PersonaProfile(
        persona_type=PersonaType.PTT_VETERAN,
        user_id="ptt_vet_gamma",
        display_name="PTT 資深用戶 C（CreditCard/e-shopping）",
        description="註冊 6 年、跨版活躍、歷史回報準確（W_i = 0.88，獨立節點 3）",
    ),
    PersonaProfile(
        persona_type=PersonaType.SYBIL_CLONE,
        user_id="sybil_clone_01",
        display_name="免洗分身帳號 1（高關聯網軍群）",
        description="新註冊、僅在同溫層推文（W_i = 0.10，與分身 2/3 Jaccard = 1.0）",
    ),
    PersonaProfile(
        persona_type=PersonaType.SYBIL_CLONE,
        user_id="sybil_clone_02",
        display_name="免洗分身帳號 2（高關聯網軍群）",
        description="新註冊、僅在同溫層推文（W_i = 0.10，與分身 1/3 Jaccard = 1.0）",
    ),
    PersonaProfile(
        persona_type=PersonaType.GUEST,
        user_id="guest_visitor",
        display_name="一般未綁定訪客",
        description="未驗證網頁訪客（S_static = 0.05，無法單獨觸發共識閘門）",
    ),
]


def _build_demo_user_nodes() -> List[UserNode]:
    """建立預設展示節點（含彼此獨立的資深帳號與高關聯分身）。"""
    return [
        UserNode(
            user_id="ptt_vet_alpha",
            source="ptt",
            account_age_days=1825,
            total_posts=620,
            active_boards=["Bunco", "Lifeismoney", "Gossiping"],
            recent_threads=["M.1701.A", "M.1702.A"],
            recent_30d_activity=32,
            static_trust=0.85,
            dynamic_accuracy=0.87,
            trust_weight=0.86,
        ),
        UserNode(
            user_id="ptt_vet_beta",
            source="ptt",
            account_age_days=1460,
            total_posts=480,
            active_boards=["MobileComm", "Tech_Job", "PC_Shopping"],
            recent_threads=["M.2801.B", "M.2802.B"],
            recent_30d_activity=24,
            static_trust=0.80,
            dynamic_accuracy=0.83,
            trust_weight=0.82,
        ),
        UserNode(
            user_id="ptt_vet_gamma",
            source="ptt",
            account_age_days=2190,
            total_posts=890,
            active_boards=["CreditCard", "e-shopping", "Bank_Service"],
            recent_threads=["M.3901.C", "M.3902.C"],
            recent_30d_activity=40,
            static_trust=0.88,
            dynamic_accuracy=0.88,
            trust_weight=0.88,
        ),
        UserNode(
            user_id="sybil_clone_01",
            source="ptt",
            account_age_days=5,
            total_posts=8,
            active_boards=["Stock", "Gossiping"],
            recent_threads=["T_SYBIL_999"],
            recent_30d_activity=2,
            static_trust=0.10,
            dynamic_accuracy=0.10,
            trust_weight=0.10,
        ),
        UserNode(
            user_id="sybil_clone_02",
            source="ptt",
            account_age_days=5,
            total_posts=7,
            active_boards=["Stock", "Gossiping"],
            recent_threads=["T_SYBIL_999"],
            recent_30d_activity=2,
            static_trust=0.10,
            dynamic_accuracy=0.10,
            trust_weight=0.10,
        ),
        UserNode(
            user_id="guest_visitor",
            source="guest",
            account_age_days=0,
            total_posts=0,
            active_boards=[],
            recent_threads=[],
            recent_30d_activity=0,
            static_trust=config.GUEST_STATIC_TRUST,
            dynamic_accuracy=0.0,
            trust_weight=config.GUEST_STATIC_TRUST,
        ),
    ]


def ensure_demo_personas(db: DatabaseManager) -> None:
    """確保預設模擬角色節點已寫入資料庫。"""
    for node in _build_demo_user_nodes():
        if db.get_user_node(node.user_id) is None:
            db.upsert_user_node(node)


def seed_demo_data_if_empty(db: DatabaseManager) -> Dict[str, int]:
    """若資料庫尚未有展示資料，寫入預設 165 黑名單與歷史案例供 Demo 使用。"""
    ensure_demo_personas(db)
    seeded = {"blacklist": 0, "cases": 0}

    sample_blacklist = [
        BlacklistEntry(
            entity_type=EntityType.URL,
            entity_value="bit.ly/post-verify-tw",
            source="165_open_data",
            category="釣魚簡訊",
            description="假冒郵局包裹異常驗證網站",
            reported_at=utc_now(),
        ),
        BlacklistEntry(
            entity_type=EntityType.LINE_ID,
            entity_value="@stock888",
            source="165_open_data",
            category="假投資",
            description="假冒投資專員飆股群組",
            reported_at=utc_now(),
        ),
    ]
    for entry in sample_blacklist:
        if db.get_blacklist_entry(entry.entity_type, entry.entity_value) is None:
            db.upsert_blacklist_entry(entry)
            seeded["blacklist"] += 1

    sample_cases = [
        ScamCase(
            case_id="DEMO_PTT_001",
            title="[心得] 假投資老師帶單群組，保證獲利無法出金",
            content=(
                "在社群看到免費飆股廣告，加入專員 LINE 群組後對方保證每月獲利 30% 且穩賺不賠，"
                "要求匯款儲值到指定網站，要提領時客服要求再繳交保證金。"
            ),
            scam_type="假投資",
            source="ptt",
            published_at=utc_now(),
            entities=extract_with_regex("假投資 LINE: @stock888"),
        ),
        ScamCase(
            case_id="DEMO_PTT_002",
            title="[警告] 郵局包裹異常簡訊連結與假客服 ATM 操作",
            content=(
                "收到簡訊說包裹地址錯誤需點擊 bit.ly/post-verify-tw 重新驗證，"
                "隨後假客服來電要求操作 ATM 解除分期付款設定。"
            ),
            scam_type="釣魚簡訊",
            source="ptt",
            published_at=utc_now(),
            entities=extract_with_regex("請點 bit.ly/post-verify-tw"),
        ),
    ]
    for case in sample_cases:
        if db.get_scam_case(case.case_id) is None:
            db.upsert_scam_case(case)
            seeded["cases"] += 1

    return seeded


def submit_persona_feedback(
    db: DatabaseManager,
    user_id: str,
    entity_type: EntityType,
    entity_value: str,
    narrative: str,
    label: ReportLabel,
) -> Tuple[bool, str]:
    """以指定角色送出回饋至 Pending Pool，並立即評估是否觸發晉升閘門。"""
    ensure_demo_personas(db)
    mod_b = TrustEvaluationModule(db=db)
    mod_b.submit_feedback(
        PendingFeedback(
            entity_type=entity_type,
            entity_value=entity_value,
            narrative=narrative,
            user_id=user_id,
            label=label,
        )
    )
    promoted, direction, count = mod_b.evaluate_pending_promotion(
        entity_type=entity_type, entity_value=entity_value
    )
    if promoted:
        dir_label = "詐騙" if direction == ReportLabel.SCAM else "安全"
        return (
            True,
            f"✅ 已通過安全閘門！累積獨立高信譽共識（或命中 165），共 {count} 筆「{dir_label}」回饋已晉升寫入核心評價庫。",
        )

    pending_now = db.get_pending_feedbacks(
        entity_type=entity_type,
        entity_value=entity_value,
        status=PendingStatus.PENDING,
    )
    return (
        False,
        f"⏳ 回饋已進入 Pending Pool 待驗證緩衝區（目前累積 {len(pending_now)} 筆待審核），需達 3 個獨立高信譽節點（W_i >= 0.6）共識方可晉升。",
    )
