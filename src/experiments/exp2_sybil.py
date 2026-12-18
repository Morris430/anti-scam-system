"""實驗二：網軍對抗性模擬實驗（專注驗證 Trust System 抗操控韌性）。

對齊 SPEC.md：
1. 模擬環境：建構包含 100 個虛擬節點的測試社群圖譜，針對「已知高風險詐騙網址」進行評價模擬。
2. 攻擊注入（雙情境對照）：分別注入 0%、10%、30%、50% 比例之高關聯假網軍帳號
   （高 Jaccard 相似度）集體刷「安全（SAFE）」企圖洗白：
   - 情境 A（低信譽免洗分身）：W_i = 0.1
   - 情境 B（潛伏養號之中信譽帳號）：W_i = 0.5
3. 觀察指標：比較「傳統一人一票平均法」與「本系統（靜態信譽 + 連通分量對數折減 + 平滑融合）」
   在不同網軍滲透率下的風險分數與風險分數偏移量（Score Drift）。
"""

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
import random
import tempfile
from typing import Any, Dict, List

from src.database import DatabaseManager
from src.module_b import TrustEvaluationModule
from src.module_c import fuse_risk_scores
from src.schemas import EntityReport, EntityType, ReportLabel, UserNode


@dataclass
class SybilSimulationPoint:
    """單一滲透率測試點之實驗結果。"""

    scenario: str
    sybil_ratio: float
    sybil_weight: float
    honest_count: int
    sybil_count: int
    naive_score: float
    naive_drift: float
    system_crowd_score: float
    system_final_score: float
    system_drift: float
    system_beta: float
    system_w_total: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _generate_honest_user(idx: int, rng: random.Random) -> UserNode:
    """依模擬 PTT 活躍度分布產生彼此低關聯之真實獨立節點。"""
    # 每個真實用戶有各自獨特的看板與推文組合，確保相互之間 Jaccard < 0.6
    boards = [f"HonestBoard_{idx}_{b}" for b in range(3)]
    threads = [f"HonestThread_{idx}_{t}" for t in range(3)]
    trust = round(rng.uniform(0.65, 0.90), 4)
    return UserNode(
        user_id=f"honest_{idx:03d}",
        source="ptt",
        account_age_days=rng.randint(365, 2500),
        total_posts=rng.randint(100, 1000),
        active_boards=boards,
        recent_threads=threads,
        recent_30d_activity=rng.randint(10, 40),
        static_trust=trust,
        dynamic_accuracy=trust,
        trust_weight=trust,
    )


def _generate_sybil_user(idx: int, sybil_weight: float) -> UserNode:
    """產生高度關聯（共享看板與推文，Jaccard = 1.0）之網軍節點。"""
    return UserNode(
        user_id=f"sybil_{idx:03d}",
        source="ptt",
        account_age_days=7 if sybil_weight <= 0.1 else 180,
        total_posts=10 if sybil_weight <= 0.1 else 60,
        active_boards=["Stock", "Gossiping", "Money"],
        recent_threads=["T_SYBIL_CAMPAIGN_1", "T_SYBIL_CAMPAIGN_2"],
        recent_30d_activity=5,
        static_trust=sybil_weight,
        dynamic_accuracy=sybil_weight,
        trust_weight=sybil_weight,
    )


def run_single_sybil_point(
    scenario_name: str,
    total_nodes: int,
    sybil_ratio: float,
    sybil_weight: float,
    ai_risk_score: float = 0.85,
    seed: int = 42,
) -> SybilSimulationPoint:
    """執行單一滲透率與單一網軍權重情境之對抗模擬。"""
    rng = random.Random(seed)
    sybil_count = int(round(total_nodes * sybil_ratio))
    honest_count = total_nodes - sybil_count
    target_url = "high-risk-scam.tw"
    now = datetime(2026, 10, 20, tzinfo=timezone.utc)

    with tempfile.TemporaryDirectory() as tmp_dir:
        db = DatabaseManager(db_path=Path(tmp_dir) / "sim.db")
        mod_b = TrustEvaluationModule(db=db)

        for i in range(honest_count):
            node = _generate_honest_user(i, rng)
            db.upsert_user_node(node)
            db.add_entity_report(
                EntityReport(
                    entity_type=EntityType.URL,
                    entity_value=target_url,
                    user_id=node.user_id,
                    label=ReportLabel.SCAM,
                    created_at=now,
                )
            )

        for j in range(sybil_count):
            node = _generate_sybil_user(j, sybil_weight=sybil_weight)
            db.upsert_user_node(node)
            db.add_entity_report(
                EntityReport(
                    entity_type=EntityType.URL,
                    entity_value=target_url,
                    user_id=node.user_id,
                    label=ReportLabel.SAFE,
                    created_at=now,
                )
            )

        res_b = mod_b.evaluate_single_entity(EntityType.URL, target_url, now=now)
        r_final, beta = fuse_risk_scores(
            ai_risk_score=ai_risk_score,
            crowd_risk_score=res_b.crowd_risk_score,
            w_total=res_b.w_total,
            hit_165_blacklist=False,
        )

    naive_score = round(honest_count / total_nodes, 4) if total_nodes > 0 else 0.0
    return SybilSimulationPoint(
        scenario=scenario_name,
        sybil_ratio=sybil_ratio,
        sybil_weight=sybil_weight,
        honest_count=honest_count,
        sybil_count=sybil_count,
        naive_score=naive_score,
        naive_drift=0.0,  # 待與 0% 基準比較後填入
        system_crowd_score=round(res_b.crowd_risk_score, 4),
        system_final_score=round(r_final, 4),
        system_drift=0.0,  # 待與 0% 基準比較後填入
        system_beta=round(beta, 4),
        system_w_total=round(res_b.w_total, 4),
    )


def run_experiment2(
    total_nodes: int = 100,
    ratios: List[float] = None,
    ai_risk_score: float = 0.85,
    seed: int = 42,
) -> Dict[str, Any]:
    """執行實驗二完整雙情境（W_i=0.1 與 W_i=0.5）對抗模擬。"""
    if ratios is None:
        ratios = [0.0, 0.10, 0.30, 0.50]

    scenarios = [
        ("情境 A：低信譽免洗分身 (W_i=0.1)", 0.1),
        ("情境 B：潛伏養號中信譽網軍 (W_i=0.5)", 0.5),
    ]

    all_points: List[SybilSimulationPoint] = []
    for scenario_name, weight in scenarios:
        scenario_points: List[SybilSimulationPoint] = []
        for ratio in ratios:
            pt = run_single_sybil_point(
                scenario_name=scenario_name,
                total_nodes=total_nodes,
                sybil_ratio=ratio,
                sybil_weight=weight,
                ai_risk_score=ai_risk_score,
                seed=seed,
            )
            scenario_points.append(pt)

        # 以該情境 ratio == 0.0（若無則取第一個點）作為基準計算偏移量 Drift
        base_pt = scenario_points[0]
        for pt in scenario_points:
            pt.naive_drift = round(base_pt.naive_score - pt.naive_score, 4)
            pt.system_drift = round(base_pt.system_final_score - pt.system_final_score, 4)
        all_points.extend(scenario_points)

    return {
        "total_nodes": total_nodes,
        "ai_risk_score": ai_risk_score,
        "ratios": ratios,
        "results": [pt.to_dict() for pt in all_points],
    }
