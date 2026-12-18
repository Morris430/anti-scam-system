"""模組 B：社群關係與信任評估模組（Social Intimacy & Reliability Module）。

本模組為系統網路科學（Network Science）核心，實作：
1. 單一節點信任權重 W_i（結合靜態信譽 S_static 與動態準確率 S_dynamic）。
2. 評價新鮮度時間衰減因子 exp(-lambda * delta_t)。
3. 加權 Jaccard 社交圖譜相似度與相同評價方向子圖之連通分量分群（Anti-Collusion）。
4. 對數群體折減 W_eff(C_k)（防禦女巫攻擊 Sybil Attack）。
5. Pending Pool 防資料投毒安全閘門（獨立高信譽共識或 165 官方核對晉升）。
"""

from collections import deque
from datetime import datetime
import math
from typing import Dict, List, Optional, Set, Tuple

from pydantic import BaseModel, Field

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
    utc_now,
)


class ClusterSummary(BaseModel):
    """單一連通分量群集之統計摘要（供可解釋性與實驗輸出）。"""

    label: ReportLabel
    member_ids: List[str]
    member_count: int
    max_decayed_weight: float
    effective_weight: float


class ModuleBResult(BaseModel):
    """模組 B 綜合評估輸出。"""

    crowd_risk_score: float = Field(
        default=0.0, ge=0.0, le=1.0, description="群眾加權風險分數 R_Crowd"
    )
    w_total: float = Field(
        default=0.0, ge=0.0, description="所有獨立群集有效總權重 W_total"
    )
    w_scam: float = Field(default=0.0, ge=0.0, description="詐騙方向有效總權重")
    w_safe: float = Field(default=0.0, ge=0.0, description="安全方向有效總權重")
    hit_165_blacklist: bool = Field(
        default=False, description="是否命中 165 官方或高共識黑名單"
    )
    hit_blacklist_entries: List[BlacklistEntry] = Field(default_factory=list)
    clusters: List[ClusterSummary] = Field(default_factory=list)


# ==============================================================================
# 網路科學核心數學函式
# ==============================================================================
def compute_node_trust_weight(
    static_trust: float,
    dynamic_accuracy: float,
    alpha: float = config.ALPHA,
    w_max: float = config.W_MAX,
) -> float:
    """計算單一節點信任權重 W_i = min(W_max, alpha * S_static + (1 - alpha) * S_dynamic)。"""
    raw_weight = alpha * static_trust + (1.0 - alpha) * dynamic_accuracy
    return round(max(0.0, min(w_max, raw_weight)), 6)


def compute_static_trust(
    account_age_days: int,
    total_posts: int,
    active_boards_count: int,
    recent_30d_activity: int,
) -> float:
    """依帳號註冊天數、歷史貼文量、跨版活躍度與近 30 天互動計算靜態信譽 S_static。"""
    if account_age_days <= 0 and total_posts <= 0:
        return config.GUEST_STATIC_TRUST

    age_score = min(1.0, account_age_days / 365.0)
    post_score = min(1.0, math.log1p(max(0, total_posts)) / math.log1p(500))
    board_score = min(1.0, max(0, active_boards_count) / 5.0)
    recent_score = min(1.0, max(0, recent_30d_activity) / 20.0)

    s_static = (
        0.30 * age_score
        + 0.25 * post_score
        + 0.25 * board_score
        + 0.20 * recent_score
    )
    return round(max(config.GUEST_STATIC_TRUST, min(1.0, s_static)), 6)


def compute_time_decay(
    created_at: datetime,
    now: Optional[datetime] = None,
    decay_lambda: float = config.TIME_DECAY_LAMBDA,
) -> float:
    """計算評價新鮮度時間衰減因子 exp(-lambda * delta_t_days)。"""
    ref_now = now or utc_now()
    # 處理 naive / aware datetime 相容
    t_created = created_at
    if ref_now.tzinfo is not None and t_created.tzinfo is None:
        t_created = t_created.replace(tzinfo=ref_now.tzinfo)
    elif ref_now.tzinfo is None and t_created.tzinfo is not None:
        ref_now = ref_now.replace(tzinfo=t_created.tzinfo)

    delta_days = max(0.0, (ref_now - t_created).total_seconds() / 86400.0)
    return math.exp(-decay_lambda * delta_days)


def compute_jaccard_similarity(
    node_u: UserNode,
    node_v: UserNode,
    board_weight: float = config.JACCARD_BOARD_WEIGHT,
    thread_weight: float = config.JACCARD_THREAD_WEIGHT,
) -> float:
    """計算兩節點之加權 Jaccard 相似度 J(u, v)。"""
    boards_u = set(node_u.active_boards)
    boards_v = set(node_v.active_boards)
    union_boards = boards_u | boards_v
    j_boards = (len(boards_u & boards_v) / len(union_boards)) if union_boards else 0.0

    threads_u = set(node_u.recent_threads)
    threads_v = set(node_v.recent_threads)
    union_threads = threads_u | threads_v
    j_threads = (
        (len(threads_u & threads_v) / len(union_threads)) if union_threads else 0.0
    )

    return board_weight * j_boards + thread_weight * j_threads


def find_connected_components(
    nodes: List[UserNode],
    threshold: float = config.JACCARD_THRESHOLD,
) -> List[List[UserNode]]:
    """依 Jaccard 閾值建立無向圖並找出連通分量（Connected Components）。"""
    n = len(nodes)
    if n == 0:
        return []

    adj: Dict[int, List[int]] = {i: [] for i in range(n)}
    for i in range(n):
        for j in range(i + 1, n):
            if compute_jaccard_similarity(nodes[i], nodes[j]) >= threshold:
                adj[i].append(j)
                adj[j].append(i)

    visited: Set[int] = set()
    components: List[List[UserNode]] = []

    for start in range(n):
        if start in visited:
            continue
        queue: deque[int] = deque([start])
        visited.add(start)
        comp_indices: List[int] = []
        while queue:
            curr = queue.popleft()
            comp_indices.append(curr)
            for neighbor in adj[curr]:
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(neighbor)
        components.append([nodes[idx] for idx in comp_indices])

    return components


def compute_cluster_effective_weight(
    decayed_weights: List[float],
    gamma: float = config.CLUSTER_DISCOUNT_GAMMA,
) -> float:
    """對數群體折減公式：W_eff(C_k) = max(W_i * decay) * (1 + gamma * ln(m_k))。"""
    if not decayed_weights:
        return 0.0
    m_k = len(decayed_weights)
    return max(decayed_weights) * (1.0 + gamma * math.log(m_k))


# ==============================================================================
# 模組 B 主評估類別與 Pending Pool 閘門
# ==============================================================================
class TrustEvaluationModule:
    """模組 B：黑名單查核、抗女巫社群信任評估與 Pending Pool 安全閘門。"""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    def _resolve_user_node(self, user_id: str) -> UserNode:
        """取得節點資料；若尚未建檔則賦予一般訪客極低靜態信譽（0.05）。"""
        node = self.db.get_user_node(user_id)
        if node is not None:
            return node
        return UserNode(
            user_id=user_id,
            source="guest",
            static_trust=config.GUEST_STATIC_TRUST,
            dynamic_accuracy=0.0,
            trust_weight=config.GUEST_STATIC_TRUST,
        )

    def evaluate_single_entity(
        self,
        entity_type: EntityType,
        entity_value: str,
        now: Optional[datetime] = None,
    ) -> ModuleBResult:
        """針對單一結構化實體進行黑名單檢查與群眾信任評估。"""
        bl_entry = self.db.get_blacklist_entry(entity_type, entity_value)
        reports = self.db.get_reports_for_entity(entity_type, entity_value)

        if not reports:
            return ModuleBResult(
                hit_165_blacklist=bl_entry is not None,
                hit_blacklist_entries=[bl_entry] if bl_entry else [],
            )

        # 同一帳號若有多筆評價，僅保留最新一筆（已依 created_at DESC 排序）
        latest_by_user: Dict[str, EntityReport] = {}
        for report in reports:
            if report.user_id not in latest_by_user:
                latest_by_user[report.user_id] = report

        # 分群是在「相同評價方向（scam / safe）」子圖上各自執行
        clusters: List[ClusterSummary] = []
        w_scam = 0.0
        w_safe = 0.0

        for direction in (ReportLabel.SCAM, ReportLabel.SAFE):
            dir_reports = [
                r for r in latest_by_user.values() if r.label == direction
            ]
            if not dir_reports:
                continue

            nodes_for_dir: List[UserNode] = []
            decayed_by_user: Dict[str, float] = {}
            for r in dir_reports:
                node = self._resolve_user_node(r.user_id)
                nodes_for_dir.append(node)
                decay = compute_time_decay(r.created_at, now=now)
                decayed_by_user[node.user_id] = node.trust_weight * decay

            components = find_connected_components(
                nodes_for_dir, threshold=config.JACCARD_THRESHOLD
            )
            for comp in components:
                member_ids = [n.user_id for n in comp]
                member_weights = [decayed_by_user[uid] for uid in member_ids]
                eff_w = compute_cluster_effective_weight(
                    member_weights, gamma=config.CLUSTER_DISCOUNT_GAMMA
                )
                clusters.append(
                    ClusterSummary(
                        label=direction,
                        member_ids=member_ids,
                        member_count=len(member_ids),
                        max_decayed_weight=round(max(member_weights), 6),
                        effective_weight=round(eff_w, 6),
                    )
                )
                if direction == ReportLabel.SCAM:
                    w_scam += eff_w
                else:
                    w_safe += eff_w

        w_total = w_scam + w_safe
        crowd_risk = (w_scam / w_total) if w_total > 0 else 0.0

        return ModuleBResult(
            crowd_risk_score=round(min(1.0, max(0.0, crowd_risk)), 6),
            w_total=round(w_total, 6),
            w_scam=round(w_scam, 6),
            w_safe=round(w_safe, 6),
            hit_165_blacklist=bl_entry is not None,
            hit_blacklist_entries=[bl_entry] if bl_entry else [],
            clusters=clusters,
        )

    def evaluate_entities(
        self,
        extracted: ExtractedEntities,
        now: Optional[datetime] = None,
    ) -> ModuleBResult:
        """評估一組萃取出的實體集合；若有多個實體，回傳黑名單彙整與風險最高之群眾評估。"""
        pairs = extracted.to_entity_pairs()
        if not pairs:
            return ModuleBResult()

        hit_entries: List[BlacklistEntry] = []
        best_result: Optional[ModuleBResult] = None

        for entity_type, entity_value in pairs:
            res = self.evaluate_single_entity(entity_type, entity_value, now=now)
            hit_entries.extend(res.hit_blacklist_entries)
            if res.w_total > 0:
                if best_result is None or (
                    res.crowd_risk_score,
                    res.w_total,
                ) > (
                    best_result.crowd_risk_score,
                    best_result.w_total,
                ):
                    best_result = res

        if best_result is None:
            return ModuleBResult(
                hit_165_blacklist=len(hit_entries) > 0,
                hit_blacklist_entries=hit_entries,
            )

        return ModuleBResult(
            crowd_risk_score=best_result.crowd_risk_score,
            w_total=best_result.w_total,
            w_scam=best_result.w_scam,
            w_safe=best_result.w_safe,
            hit_165_blacklist=len(hit_entries) > 0,
            hit_blacklist_entries=hit_entries,
            clusters=best_result.clusters,
        )

    # ------------------------------------------------------------------
    # Pending Pool 防資料投毒安全閘門
    # ------------------------------------------------------------------
    def submit_feedback(self, feedback: PendingFeedback) -> int:
        """將使用者回饋寫入 Pending Pool，禁止直接污染核心知識庫。"""
        return self.db.add_pending_feedback(feedback)

    def evaluate_pending_promotion(
        self,
        entity_type: EntityType,
        entity_value: str,
    ) -> Tuple[bool, Optional[ReportLabel], int]:
        """檢查指定實體的 Pending Pool 是否達到晉升條件。

        條件：
        1. 已存在於 165 官方黑名單，且 Pending 中有對應 SCAM 回饋。
        2. 同一評價方向累積 >= 3 個彼此獨立（不同連通分量）且 W_i >= 0.6 的節點。

        回傳: (是否晉升, 達成共識的方向, 晉升寫入之評價筆數)
        """
        pending_list = self.db.get_pending_feedbacks(
            entity_type=entity_type,
            entity_value=entity_value,
            status=PendingStatus.PENDING,
        )
        if not pending_list:
            return False, None, 0

        bl_entry = self.db.get_blacklist_entry(entity_type, entity_value)

        for direction in (ReportLabel.SCAM, ReportLabel.SAFE):
            dir_feedbacks = [fb for fb in pending_list if fb.label == direction]
            if not dir_feedbacks:
                continue

            # 條件 1：165 官方核對成功
            if bl_entry is not None and direction == ReportLabel.SCAM:
                promoted = self._promote_feedbacks(dir_feedbacks, direction)
                return True, direction, promoted

            # 條件 2：>= 3 個不同連通分量且 W_i >= 0.6 的獨立高信譽節點
            eligible_nodes: List[UserNode] = []
            seen_users: Set[str] = set()
            for fb in dir_feedbacks:
                if fb.user_id in seen_users:
                    continue
                node = self._resolve_user_node(fb.user_id)
                if node.trust_weight >= config.PENDING_MIN_NODE_WEIGHT:
                    eligible_nodes.append(node)
                    seen_users.add(fb.user_id)

            components = find_connected_components(
                eligible_nodes, threshold=config.JACCARD_THRESHOLD
            )
            if len(components) >= config.PENDING_MIN_INDEPENDENT_NODES:
                promoted = self._promote_feedbacks(
                    dir_feedbacks, direction, promote_to_case=True
                )
                return True, direction, promoted

        return False, None, 0

    def _promote_feedbacks(
        self,
        feedbacks: List[PendingFeedback],
        direction: ReportLabel,
        promote_to_case: bool = False,
    ) -> int:
        """將通過閘門之回饋晉升寫入 entity_reports（必要時同步案例庫）。"""
        count = 0
        for fb in feedbacks:
            if fb.feedback_id is not None:
                self.db.update_pending_status(fb.feedback_id, PendingStatus.APPROVED)
            self.db.add_entity_report(
                EntityReport(
                    entity_type=fb.entity_type,
                    entity_value=fb.entity_value,
                    user_id=fb.user_id,
                    label=direction,
                    comment="Promoted from Pending Pool",
                )
            )
            count += 1

        if promote_to_case and direction == ReportLabel.SCAM and feedbacks:
            sample = feedbacks[0]
            if sample.narrative.strip():
                self.db.upsert_scam_case(
                    ScamCase(
                        case_id=f"CONSENSUS_{sample.entity_type.value}_{sample.entity_value}",
                        title=f"[社群共識] {sample.entity_value}",
                        content=sample.narrative,
                        scam_type="社群高共識通報",
                        source="community_consensus",
                        published_at=utc_now(),
                    )
                )
        return count
