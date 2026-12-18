"""系統核心資料模型與列舉定義。

使用 Pydantic v2 定義前置實體萃取、社群圖譜節點、評價紀錄、
Pending Pool 安全閘門與雙引擎風險評估輸出之資料結構。
"""

from datetime import datetime, timezone
from enum import Enum
from typing import List, Optional, Tuple

from pydantic import BaseModel, Field


def utc_now() -> datetime:
    """取得目前 UTC 時間。"""
    return datetime.now(timezone.utc)


class EntityType(str, Enum):
    """結構化實體類型，對應模組 B 查詢主鍵。"""

    URL = "url"
    LINE_ID = "line_id"
    PHONE = "phone"
    BANK_ACCOUNT = "bank_account"


class ReportLabel(str, Enum):
    """社群或使用者回報之標籤方向。"""

    SCAM = "scam"
    SAFE = "safe"


class RiskLevel(str, Enum):
    """系統最終輸出之風險等級。"""

    SAFE = "安全"
    SUSPICIOUS = "疑似"
    HIGH_RISK = "高風險"


class PendingStatus(str, Enum):
    """Pending Pool 待驗證緩衝區狀態。"""

    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"


class PersonaType(str, Enum):
    """前端角色切換模擬器之預設身分。"""

    PTT_VETERAN = "ptt_veteran"
    SYBIL_CLONE = "sybil_clone"
    GUEST = "guest"


class ExtractedEntities(BaseModel):
    """前置層實體萃取與分流結果。"""

    narrative: str = Field(default="", description="非結構化語意內容，送入模組 A")
    urls: List[str] = Field(default_factory=list, description="萃取出的網址或網域")
    line_ids: List[str] = Field(default_factory=list, description="萃取出的 LINE ID")
    phones: List[str] = Field(default_factory=list, description="萃取出的電話號碼")
    bank_accounts: List[str] = Field(
        default_factory=list, description="萃取出的銀行帳號"
    )

    def to_entity_pairs(self) -> List[Tuple[EntityType, str]]:
        """展開為 (EntityType, value) 清單，方便模組 B 批次查詢。"""
        pairs: List[Tuple[EntityType, str]] = []
        for url in self.urls:
            pairs.append((EntityType.URL, url))
        for line_id in self.line_ids:
            pairs.append((EntityType.LINE_ID, line_id))
        for phone in self.phones:
            pairs.append((EntityType.PHONE, phone))
        for account in self.bank_accounts:
            pairs.append((EntityType.BANK_ACCOUNT, account))
        return pairs


class UserNode(BaseModel):
    """社群圖譜使用者節點與信任權重特徵。"""

    user_id: str = Field(..., description="帳號唯一識別碼（如 PTT ID 或訪客 ID）")
    source: str = Field(default="ptt", description="帳號來源平台")
    account_age_days: int = Field(default=0, ge=0, description="帳號註冊天數")
    total_posts: int = Field(default=0, ge=0, description="歷史發文與推文總量")
    active_boards: List[str] = Field(
        default_factory=list, description="近期活躍看板集合 B_u"
    )
    recent_threads: List[str] = Field(
        default_factory=list, description="近期共同推文文章集合 T_u"
    )
    recent_30d_activity: int = Field(
        default=0, ge=0, description="近 30 天正常互動次數"
    )
    static_trust: float = Field(
        default=0.05, ge=0.0, le=1.0, description="靜態帳號信譽 S_static"
    )
    dynamic_accuracy: float = Field(
        default=0.5, ge=0.0, le=1.0, description="動態回報準確率 S_dynamic"
    )
    trust_weight: float = Field(
        default=0.05, ge=0.0, le=1.0, description="綜合信任權重 W_i"
    )


class EntityReport(BaseModel):
    """已進入信任計算之社群實體評價紀錄。"""

    report_id: Optional[int] = Field(default=None, description="資料庫自動遞增主鍵")
    entity_type: EntityType = Field(..., description="被評價的實體類型")
    entity_value: str = Field(..., description="被評價的實體值")
    user_id: str = Field(..., description="評價者帳號 ID")
    label: ReportLabel = Field(..., description="評價方向（scam / safe）")
    comment: Optional[str] = Field(default=None, description="評價附註說明")
    created_at: datetime = Field(default_factory=utc_now, description="評價時間")


class PendingFeedback(BaseModel):
    """Pending Pool（待驗證緩衝區）之使用者回饋紀錄。"""

    feedback_id: Optional[int] = Field(default=None, description="資料庫自動遞增主鍵")
    entity_type: EntityType = Field(..., description="實體類型")
    entity_value: str = Field(..., description="實體值")
    narrative: str = Field(default="", description="相關話術語意（供晉升 RAG 使用）")
    user_id: str = Field(..., description="回報者帳號 ID")
    label: ReportLabel = Field(..., description="回報方向（scam / safe）")
    status: PendingStatus = Field(
        default=PendingStatus.PENDING, description="緩衝區審核狀態"
    )
    created_at: datetime = Field(default_factory=utc_now, description="送出時間")
    resolved_at: Optional[datetime] = Field(default=None, description="狀態更新時間")


class BlacklistEntry(BaseModel):
    """165 官方黑名單或高共識晉升黑名單條目。"""

    entity_type: EntityType = Field(..., description="實體類型")
    entity_value: str = Field(..., description="實體值")
    source: str = Field(default="165_open_data", description="情資來源")
    category: Optional[str] = Field(default=None, description="詐騙類型標籤")
    description: Optional[str] = Field(default=None, description="補充描述")
    reported_at: Optional[datetime] = Field(default=None, description="通報或收錄時間")


class ScamCase(BaseModel):
    """歷史詐騙案例結構，供 RAG 檢索與案例排序使用。"""

    case_id: str = Field(..., description="案例唯一識別碼")
    title: str = Field(..., description="案例標題")
    content: str = Field(..., description="案例內文或話術摘要")
    scam_type: Optional[str] = Field(default=None, description="詐騙手法分類")
    source: str = Field(default="ptt", description="資料來源（ptt / 165）")
    published_at: Optional[datetime] = Field(default=None, description="發布時間")
    entities: Optional[ExtractedEntities] = Field(
        default=None, description="案例關聯之結構化實體"
    )


class AssessmentResult(BaseModel):
    """模組 C 綜合決策與雙引擎融合之最終輸出。"""

    query: str = Field(..., description="原始使用者查詢字串")
    extracted_entities: ExtractedEntities = Field(..., description="萃取後之實體")
    risk_score: float = Field(..., ge=0.0, le=1.0, description="最終風險分數 R_final")
    risk_level: RiskLevel = Field(..., description="風險等級")
    ai_risk_score: float = Field(..., ge=0.0, le=1.0, description="模組 A 分數 R_AI")
    crowd_risk_score: float = Field(
        ..., ge=0.0, le=1.0, description="模組 B 分數 R_Crowd"
    )
    beta: float = Field(..., ge=0.0, le=1.0, description="群眾決策權重 beta")
    w_total: float = Field(..., ge=0.0, description="所有獨立群集有效總權重 W_total")
    hit_165_blacklist: bool = Field(
        default=False, description="是否命中 165 官方硬性黑名單規則"
    )
    explanation: str = Field(..., description="白話文風險解釋")
    matched_tactics: List[str] = Field(
        default_factory=list, description="命中的詐騙心理話術特徵"
    )
    similar_cases: List[ScamCase] = Field(
        default_factory=list, description="相關歷史防詐案例清單"
    )
