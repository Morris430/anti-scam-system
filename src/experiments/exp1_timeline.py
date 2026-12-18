"""實驗一：真實時間軸切分測試（專注驗證 Entity Extraction + RAG 效能）。

對齊 SPEC.md：
1. 時間軸切分：嚴格以 cutoff_date 切分知識庫（before）與測試集（after），避免資料洩漏。
2. 三組比較基準（Baselines）：
   - Baseline 1：純關鍵字比對（Keyword Matching）
   - Baseline 2：純 LLM（無 RAG 與實體萃取）
   - 本系統 AI 預警引擎（Entity Extraction + LLM/語意分析 + RAG，不含群眾模組）
3. 評估指標：Accuracy、Precision、Recall、F1-score。
"""

from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime
import json
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import config
from src.database import DatabaseManager
from src.entity_extractor import EntityExtractor
from src.module_a import SemanticRAGModule, VectorRetrieverProtocol
from src.schemas import ScamCase


@dataclass
class ClassificationMetrics:
    """二元分類評估指標（1=詐騙, 0=正常）。"""

    model_name: str
    total: int
    tp: int
    fp: int
    tn: int
    fn: int
    accuracy: float
    precision: float
    recall: float
    f1_score: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def compute_classification_metrics(
    model_name: str,
    y_true: Sequence[int],
    y_pred: Sequence[int],
) -> ClassificationMetrics:
    """計算 Accuracy、Precision、Recall 與 F1-score。"""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true 與 y_pred 長度必須一致")

    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 1)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1)
    tn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 0)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 0)

    total = len(y_true)
    accuracy = (tp + tn) / total if total > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        (2.0 * precision * recall / (precision + recall))
        if (precision + recall) > 0
        else 0.0
    )

    return ClassificationMetrics(
        model_name=model_name,
        total=total,
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        accuracy=round(accuracy, 4),
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1_score=round(f1, 4),
    )


class InMemoryNgramRetriever:
    """輕量級字元 N-gram 餘弦相似度檢索器（供離線或無 ChromaDB 環境實驗使用）。"""

    def __init__(self, cases: List[ScamCase]) -> None:
        self.cases = cases
        self._vectors: List[Counter[str]] = [
            self._vectorize(f"{c.title}\n{c.content}") for c in cases
        ]
        self._norms: List[float] = [self._norm(v) for v in self._vectors]

    @staticmethod
    def _vectorize(text: str) -> Counter[str]:
        cleaned = re.sub(r"\s+", "", text.lower())
        if len(cleaned) < 2:
            return Counter(cleaned)
        grams = [cleaned[i : i + 2] for i in range(len(cleaned) - 1)]
        return Counter(grams)

    @staticmethod
    def _norm(vec: Counter[str]) -> float:
        return math.sqrt(sum(v * v for v in vec.values()))

    @classmethod
    def _cosine_similarity(
        cls,
        v1: Counter[str],
        n1: float,
        v2: Counter[str],
        n2: float,
    ) -> float:
        if n1 == 0.0 or n2 == 0.0:
            return 0.0
        common = set(v1.keys()) & set(v2.keys())
        dot = sum(v1[k] * v2[k] for k in common)
        return dot / (n1 * n2)

    def query_similar(self, query_text: str, top_k: int) -> List[Dict[str, Any]]:
        q_vec = self._vectorize(query_text)
        q_norm = self._norm(q_vec)
        scored: List[Tuple[float, ScamCase]] = []
        for case, c_vec, c_norm in zip(self.cases, self._vectors, self._norms):
            sim = self._cosine_similarity(q_vec, q_norm, c_vec, c_norm)
            if sim > 0.0:
                scored.append((sim, case))

        scored.sort(key=lambda item: item[0], reverse=True)
        hits: List[Dict[str, Any]] = []
        for sim, case in scored[:top_k]:
            # 標準 cosine distance 範圍 [0.0, 1.0]
            distance = max(0.0, 1.0 - sim)
            hits.append(
                {
                    "case_id": case.case_id,
                    "document": f"{case.title}\n{case.content}",
                    "metadata": {
                        "title": case.title,
                        "scam_type": case.scam_type or "",
                        "source": case.source,
                    },
                    "distance": round(distance, 4),
                }
            )
        return hits


# ==============================================================================
# 三組比較基準實作
# ==============================================================================
_BASELINE_KEYWORDS = re.compile(
    r"中獎|匯款|轉帳|驗證碼|ATM|解除分期|保證獲利|穩賺不賠|監理站"
)


def predict_keyword_baseline(text: str) -> int:
    """Baseline 1：純關鍵字比對（無實體萃取、無 RAG）。"""
    return 1 if _BASELINE_KEYWORDS.search(text or "") else 0


def predict_pure_llm_baseline(
    text: str,
    use_llm: bool = False,
    threshold: float = config.RISK_THRESHOLD_MEDIUM,
) -> int:
    """Baseline 2：純 LLM（無 RAG 與實體萃取）；離線時使用無 RAG 之純語意判斷對照。"""
    if use_llm and config.LLM_API_KEY:
        module_a_no_rag = SemanticRAGModule(
            db=None, vector_store=None, use_llm_by_default=True
        )
        res = module_a_no_rag.analyze(text, use_llm=True)
        return 1 if res.ai_risk_score >= threshold else 0

    module_a_no_rag = SemanticRAGModule(
        db=None, vector_store=None, use_llm_by_default=False
    )
    res = module_a_no_rag.analyze(text, use_llm=False)
    return 1 if res.ai_risk_score >= threshold else 0


def predict_proposed_ai_engine(
    text: str,
    extractor: EntityExtractor,
    module_a: SemanticRAGModule,
    use_llm: bool = False,
    threshold: float = config.RISK_THRESHOLD_MEDIUM,
) -> int:
    """本系統 AI 預警引擎：Entity Extraction + LLM/語意分析 + RAG（不含群眾模組）。"""
    extracted = extractor.extract(text, use_llm=use_llm)
    res_a = module_a.analyze(extracted.narrative, use_llm=use_llm)
    # 若萃取出可疑實體（URL/LINE ID）且具部分語意風險或高風險話術，整合為 AI 預警判定
    has_suspicious_entity = bool(extracted.urls or extracted.line_ids)
    effective_score = res_a.ai_risk_score + (0.1 if has_suspicious_entity else 0.0)
    return 1 if effective_score >= threshold else 0


def filter_cases_before_cutoff(
    cases: List[ScamCase], cutoff_dt: datetime
) -> List[ScamCase]:
    """嚴格切分時間軸：僅保留 published_at < cutoff_dt 的案例建置 RAG 知識庫。"""
    filtered: List[ScamCase] = []
    for case in cases:
        if case.published_at is None:
            continue
        pub = case.published_at
        if pub.tzinfo is not None and cutoff_dt.tzinfo is None:
            pub = pub.replace(tzinfo=None)
        elif pub.tzinfo is None and cutoff_dt.tzinfo is not None:
            pub = pub.replace(tzinfo=cutoff_dt.tzinfo)
        if pub < cutoff_dt:
            filtered.append(case)
    return filtered


def run_experiment1(
    kb_cases: List[ScamCase],
    test_items: List[Dict[str, Any]],
    cutoff_dt: datetime,
    db: Optional[DatabaseManager] = None,
    vector_store: Optional[VectorRetrieverProtocol] = None,
    use_llm: bool = False,
) -> Dict[str, Any]:
    """執行實驗一並回傳三組基準之完整評估指標。"""
    valid_kb_cases = filter_cases_before_cutoff(kb_cases, cutoff_dt=cutoff_dt)
    if db is not None:
        for case in valid_kb_cases:
            db.upsert_scam_case(case)

    retriever = (
        vector_store
        if vector_store is not None
        else InMemoryNgramRetriever(valid_kb_cases)
    )
    extractor = EntityExtractor(use_llm_by_default=use_llm)
    module_a = SemanticRAGModule(
        db=db, vector_store=retriever, use_llm_by_default=use_llm
    )

    y_true: List[int] = []
    pred_kw: List[int] = []
    pred_pure_llm: List[int] = []
    pred_proposed: List[int] = []

    for item in test_items:
        text = str(item["text"])
        label = int(item["label"])
        y_true.append(label)

        pred_kw.append(predict_keyword_baseline(text))
        pred_pure_llm.append(predict_pure_llm_baseline(text, use_llm=use_llm))
        pred_proposed.append(
            predict_proposed_ai_engine(
                text, extractor=extractor, module_a=module_a, use_llm=use_llm
            )
        )

    metrics = [
        compute_classification_metrics("Baseline 1: 純關鍵字比對", y_true, pred_kw),
        compute_classification_metrics(
            "Baseline 2: 純 LLM（無 RAG/實體萃取）", y_true, pred_pure_llm
        ),
        compute_classification_metrics(
            "本系統: Entity Extraction + AI + RAG", y_true, pred_proposed
        ),
    ]

    return {
        "cutoff_date": cutoff_dt.isoformat(),
        "kb_total_before_cutoff": len(valid_kb_cases),
        "test_total": len(test_items),
        "test_scam_count": sum(y_true),
        "test_normal_count": len(y_true) - sum(y_true),
        "used_llm": use_llm and bool(config.LLM_API_KEY),
        "metrics": [m.to_dict() for m in metrics],
    }
