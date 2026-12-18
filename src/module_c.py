"""模組 C：綜合決策與雙引擎動態融合模組（Social Referral Module）。

負責整合前置層（Entity Extraction）、模組 A（LLM + RAG）與模組 B（Trust System）：
1. 硬性規則（Hard Rule）：命中 165 官方黑名單時，直接觸發最高警報（R_final = 1.0）。
2. 雙引擎平滑融合：beta = BETA_MAX * (W_total / (W_total + TAU))，
   R_final = (1 - beta) * R_AI + beta * R_Crowd。
3. 產出風險等級（安全 / 疑似 / 高風險）、白話文解釋與排序後之歷史防詐案例。
"""

from datetime import datetime
from typing import List, Optional, Set, Tuple

import config
from src.database import DatabaseManager
from src.entity_extractor import EntityExtractor
from src.module_a import ModuleAResult, SemanticRAGModule, VectorRetrieverProtocol
from src.module_b import ModuleBResult, TrustEvaluationModule
from src.schemas import (
    AssessmentResult,
    ExtractedEntities,
    ReportLabel,
    RiskLevel,
    ScamCase,
)


def compute_fusion_beta(
    w_total: float,
    beta_max: float = config.BETA_MAX,
    tau: float = config.FUSION_TAU,
) -> float:
    """平滑飽和函數：beta = beta_max * (W_total / (W_total + tau))。"""
    if w_total <= 0.0:
        return 0.0
    if tau <= 0.0:
        return beta_max
    return round(beta_max * (w_total / (w_total + tau)), 6)


def fuse_risk_scores(
    ai_risk_score: float,
    crowd_risk_score: float,
    w_total: float,
    hit_165_blacklist: bool = False,
    beta_max: float = config.BETA_MAX,
    tau: float = config.FUSION_TAU,
) -> Tuple[float, float]:
    """計算雙引擎融合分數，回傳 (R_final, beta)。"""
    beta = compute_fusion_beta(w_total=w_total, beta_max=beta_max, tau=tau)

    if hit_165_blacklist:
        return 1.0, beta

    r_final = (1.0 - beta) * ai_risk_score + beta * crowd_risk_score
    r_final = round(max(0.0, min(1.0, r_final)), 4)
    return r_final, beta


def classify_risk_level(risk_score: float) -> RiskLevel:
    """依風險分數門檻對應風險等級（安全 / 疑似 / 高風險）。"""
    if risk_score >= config.RISK_THRESHOLD_HIGH:
        return RiskLevel.HIGH_RISK
    if risk_score >= config.RISK_THRESHOLD_MEDIUM:
        return RiskLevel.SUSPICIOUS
    return RiskLevel.SAFE


def rank_similar_cases(
    cases: List[ScamCase],
    extracted: ExtractedEntities,
) -> List[ScamCase]:
    """依據實體重疊度與原始 RAG 語意排序對歷史防詐案例進行排序。"""
    if not cases:
        return []

    query_pairs: Set[Tuple[str, str]] = {
        (etype.value, val) for etype, val in extracted.to_entity_pairs()
    }
    if not query_pairs:
        return list(cases)

    def _score_case(indexed_case: Tuple[int, ScamCase]) -> Tuple[int, int]:
        original_idx, case = indexed_case
        overlap = 0
        if case.entities is not None:
            case_pairs = {
                (etype.value, val) for etype, val in case.entities.to_entity_pairs()
            }
            overlap = len(query_pairs & case_pairs)
        # 實體重疊數越多越優先，其次維持 RAG 語意相似度順序
        return (-overlap, original_idx)

    ranked = sorted(enumerate(cases), key=_score_case)
    return [case for _, case in ranked]


class DecisionFusionModule:
    """模組 C：串接前置萃取、模組 A 與模組 B，產出最終風險評估結果。"""

    def __init__(
        self,
        db: Optional[DatabaseManager] = None,
        vector_store: Optional[VectorRetrieverProtocol] = None,
        extractor: Optional[EntityExtractor] = None,
        module_a: Optional[SemanticRAGModule] = None,
        module_b: Optional[TrustEvaluationModule] = None,
    ) -> None:
        self.db = db or DatabaseManager()
        self.extractor = extractor or EntityExtractor()
        self.module_a = module_a or SemanticRAGModule(
            db=self.db, vector_store=vector_store
        )
        self.module_b = module_b or TrustEvaluationModule(db=self.db)

    def assess(
        self,
        query: str,
        use_llm: Optional[bool] = None,
        now: Optional[datetime] = None,
    ) -> AssessmentResult:
        """執行完整的端到端防詐騙風險評估流程。"""
        extracted = self.extractor.extract(query, use_llm=use_llm)
        res_a = self.module_a.analyze(extracted.narrative, use_llm=use_llm)
        res_b = self.module_b.evaluate_entities(extracted, now=now)

        return self.combine_results(
            query=query,
            extracted=extracted,
            res_a=res_a,
            res_b=res_b,
        )

    def combine_results(
        self,
        query: str,
        extracted: ExtractedEntities,
        res_a: ModuleAResult,
        res_b: ModuleBResult,
    ) -> AssessmentResult:
        """融合模組 A 與模組 B 之輸出並組裝可解釋結果。"""
        r_final, beta = fuse_risk_scores(
            ai_risk_score=res_a.ai_risk_score,
            crowd_risk_score=res_b.crowd_risk_score,
            w_total=res_b.w_total,
            hit_165_blacklist=res_b.hit_165_blacklist,
        )
        risk_level = classify_risk_level(r_final)
        ranked_cases = rank_similar_cases(res_a.similar_cases, extracted)
        explanation = self._build_combined_explanation(res_a, res_b, beta)

        return AssessmentResult(
            query=query,
            extracted_entities=extracted,
            risk_score=r_final,
            risk_level=risk_level,
            ai_risk_score=res_a.ai_risk_score,
            crowd_risk_score=res_b.crowd_risk_score,
            beta=beta,
            w_total=res_b.w_total,
            hit_165_blacklist=res_b.hit_165_blacklist,
            explanation=explanation,
            matched_tactics=res_a.matched_tactics,
            similar_cases=ranked_cases,
        )

    @staticmethod
    def _build_combined_explanation(
        res_a: ModuleAResult,
        res_b: ModuleBResult,
        beta: float,
    ) -> str:
        """組裝包含 165 硬性警告、AI 語意分析與社群信任摘要的白話文解釋。"""
        sections: List[str] = []

        if res_b.hit_165_blacklist:
            hit_desc = "、".join(
                f"{e.entity_type.value}:{e.entity_value}"
                + (f"（{e.category}）" if e.category else "")
                for e in res_b.hit_blacklist_entries
            )
            sections.append(
                f"【165 官方黑名單警報】偵測到高風險黑名單實體：{hit_desc}，系統直接判定為最高風險。"
            )

        if res_b.w_total > 0:
            scam_clusters = sum(
                1 for c in res_b.clusters if c.label == ReportLabel.SCAM
            )
            safe_clusters = sum(
                1 for c in res_b.clusters if c.label == ReportLabel.SAFE
            )
            sections.append(
                f"【社群信任評估】經抗女巫群體折減後，共有 {scam_clusters} 個獨立詐騙警示群集、"
                f"{safe_clusters} 個安全回報群集（有效總權重 W_total={res_b.w_total:.2f}，"
                f"群眾權重 β={beta:.2f}，群眾風險={res_b.crowd_risk_score:.2f}）。"
            )
        else:
            sections.append(
                "【社群信任評估】目前尚無此實體的社群評價紀錄（W_total=0，β=0.00），"
                "系統自動平滑退回 100% 依賴 AI 語意引擎判斷。"
            )

        sections.append(f"【AI 語意與案例分析】{res_a.explanation}")
        return "\n".join(sections)
