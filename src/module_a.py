"""模組 A：LLM 語意與案例相似度模組（Experience Similarity Module）。

負責：
1. 拆解詐騙心理話術特徵（急迫性、高報酬、私下交易、金融操作/驗證碼、假冒機構）。
2. 透過 ChromaDB 向量檢索最相似之歷史詐騙案例（RAG）。
3. 結合檢索案例與話術線索，透過 LLM 產出有憑有據的風險分數 R_AI 與白話文解釋；
   若無 API Key 或離線時，自動降級為話術特徵 + RAG 相似度加權評分。
"""

import json
import logging
import re
from typing import Any, Dict, List, Optional, Protocol, Tuple

from pydantic import BaseModel, Field

import config
from src.database import DatabaseManager
from src.schemas import ScamCase

logger = logging.getLogger(__name__)


class VectorRetrieverProtocol(Protocol):
    """向量檢索器介面協定，方便測試替換。"""

    def query_similar(self, query_text: str, top_k: int) -> List[Dict[str, Any]]:
        ...


class ModuleAResult(BaseModel):
    """模組 A 輸出結構。"""

    ai_risk_score: float = Field(..., ge=0.0, le=1.0, description="語意風險分數 R_AI")
    matched_tactics: List[str] = Field(
        default_factory=list, description="命中的詐騙心理話術特徵"
    )
    explanation: str = Field(..., description="白話文語意風險解釋")
    similar_cases: List[ScamCase] = Field(
        default_factory=list, description="檢索到之最相似歷史案例"
    )
    used_llm: bool = Field(default=False, description="是否成功使用 LLM 進行推論")


# 詐騙心理話術規則庫：(話術標籤, 權重, 關鍵字/正則樣式)
_TACTIC_PATTERNS: List[Tuple[str, float, re.Pattern[str]]] = [
    (
        "保證高報酬／低風險誘因",
        0.35,
        re.compile(r"保證獲利|穩賺不賠|飆股|高投報|日賺|被動收入|老師帶單|翻倍"),
    ),
    (
        "製造急迫性或威脅恐嚇",
        0.25,
        re.compile(r"限時|最後機會|立即處理|馬上|凍結|警示帳戶|罰鍰|逾期未繳|移送法辦"),
    ),
    (
        "引導外部通訊軟體私下交易",
        0.25,
        re.compile(r"加\s*LINE|加\s*賴|LINE\s*[:：]|私訊|私下交易|Telegram|TG群"),
    ),
    (
        "要求操作 ATM 或提供驗證碼／帳密",
        0.35,
        re.compile(r"ATM|解除分期|驗證碼|OTP|網銀帳密|信用卡號|匯款|轉帳|儲值"),
    ),
    (
        "假冒官方機構／客服／中獎通知",
        0.25,
        re.compile(r"恭喜中獎|監理站|檢警|地檢署|銀行客服|郵局異常|包裹異常|系統升級"),
    ),
]


def detect_psychological_tactics(text: str) -> Tuple[List[str], float]:
    """偵測文字中的詐騙心理話術，回傳 (命中標籤清單, 規則基礎風險分)。"""
    if not text or not text.strip():
        return [], 0.0

    matched: List[str] = []
    score_sum = 0.0
    for label, weight, pattern in _TACTIC_PATTERNS:
        if pattern.search(text):
            matched.append(label)
            score_sum += weight

    return matched, min(1.0, round(score_sum, 4))


class SemanticRAGModule:
    """模組 A 核心類別：結合話術偵測、RAG 案例檢索與 LLM 風險推論。"""

    _LLM_SYSTEM_PROMPT = (
        "你是一位台灣防詐騙專家。請根據「使用者輸入訊息」、「初步偵測到的心理話術線索」"
        "以及「RAG 檢索到的歷史相似詐騙案例」，評估該訊息的詐騙風險。\n"
        "請嚴格輸出純 JSON，格式如下：\n"
        '{\n'
        '  "ai_risk_score": 0.0 到 1.0 之間的浮點數,\n'
        '  "matched_tactics": ["命中的心理話術標籤1", "標籤2"],\n'
        '  "explanation": "用繁體中文給一般民眾看的白話文風險解釋，說明可疑點與相似案例依據"\n'
        "}\n"
        "注意：若無明顯詐騙特徵且屬正常生活/網購對話，請給予低分（< 0.3）並說明原因。"
    )

    def __init__(
        self,
        db: Optional[DatabaseManager] = None,
        vector_store: Optional[VectorRetrieverProtocol] = None,
        use_llm_by_default: bool = True,
    ) -> None:
        self.db = db
        self.vector_store = vector_store
        self.use_llm_by_default = use_llm_by_default

    def retrieve_similar_cases(
        self, query_text: str, top_k: int = config.RAG_TOP_K
    ) -> Tuple[List[ScamCase], Optional[float]]:
        """從向量資料庫檢索相似歷史案例，回傳 (案例清單, 最高語意相似度估算)。"""
        if not query_text.strip() or self.vector_store is None:
            return [], None

        hits = self.vector_store.query_similar(query_text, top_k=top_k)
        cases: List[ScamCase] = []
        best_similarity: Optional[float] = None

        for hit in hits:
            case_id = str(hit.get("case_id", ""))
            distance = hit.get("distance")
            if isinstance(distance, (int, float)):
                # ChromaDB L2 / cosine distance 越小越相似，轉為 [0, 1] 參考相似度
                sim = max(0.0, min(1.0, 1.0 / (1.0 + float(distance))))
                if best_similarity is None or sim > best_similarity:
                    best_similarity = sim

            case_obj: Optional[ScamCase] = None
            if self.db is not None and case_id:
                case_obj = self.db.get_scam_case(case_id)

            if case_obj is None:
                meta = hit.get("metadata") or {}
                case_obj = ScamCase(
                    case_id=case_id or "UNKNOWN",
                    title=str(meta.get("title") or "歷史防詐案例"),
                    content=str(hit.get("document") or ""),
                    scam_type=meta.get("scam_type") or None,
                    source=str(meta.get("source") or "ptt"),
                )
            cases.append(case_obj)

        return cases, best_similarity

    def analyze(
        self,
        narrative: str,
        top_k: int = config.RAG_TOP_K,
        use_llm: Optional[bool] = None,
    ) -> ModuleAResult:
        """執行模組 A 語意與案例相似度分析。"""
        cleaned_text = (narrative or "").strip()
        if not cleaned_text:
            return ModuleAResult(
                ai_risk_score=0.0,
                matched_tactics=[],
                explanation="未提供可分析的語意文字。",
                similar_cases=[],
                used_llm=False,
            )

        tactics, heuristic_score = detect_psychological_tactics(cleaned_text)
        similar_cases, best_similarity = self.retrieve_similar_cases(
            cleaned_text, top_k=top_k
        )

        should_use_llm = (
            self.use_llm_by_default if use_llm is None else use_llm
        )
        if should_use_llm and config.LLM_API_KEY:
            llm_payload = self._call_llm(cleaned_text, tactics, similar_cases)
            if llm_payload is not None:
                score = float(llm_payload.get("ai_risk_score", heuristic_score))
                score = max(0.0, min(1.0, round(score, 4)))
                llm_tactics = llm_payload.get("matched_tactics") or tactics
                explanation = str(
                    llm_payload.get("explanation") or "已完成語意風險評估。"
                ).strip()
                return ModuleAResult(
                    ai_risk_score=score,
                    matched_tactics=list(dict.fromkeys(llm_tactics)),
                    explanation=explanation,
                    similar_cases=similar_cases,
                    used_llm=True,
                )

        # 離線或無 API Key 降級模式：結合話術規則分與 RAG 語意相似度
        final_score = self._compute_fallback_score(
            heuristic_score, tactics, similar_cases, best_similarity
        )
        explanation = self._build_fallback_explanation(
            final_score, tactics, similar_cases
        )
        return ModuleAResult(
            ai_risk_score=final_score,
            matched_tactics=tactics,
            explanation=explanation,
            similar_cases=similar_cases,
            used_llm=False,
        )

    def _call_llm(
        self,
        narrative: str,
        tactics: List[str],
        similar_cases: List[ScamCase],
    ) -> Optional[Dict[str, Any]]:
        """呼叫 LLM 進行有憑有據的風險推論。"""
        cases_summary = (
            "\n".join(
                f"- [{c.scam_type or '未知類型'}] {c.title}: {c.content[:150]}"
                for c in similar_cases
            )
            if similar_cases
            else "（目前無檢索到高度相關之歷史案例）"
        )
        user_prompt = (
            f"使用者輸入訊息：\n{narrative}\n\n"
            f"初步偵測心理話術線索：{tactics if tactics else '無'}\n\n"
            f"RAG 相似歷史案例：\n{cases_summary}"
        )

        try:
            if config.LLM_PROVIDER.lower() == "gemini":
                from google import genai
                from google.genai import types

                client = genai.Client(api_key=config.LLM_API_KEY)
                response = client.models.generate_content(
                    model=config.LLM_MODEL,
                    contents=f"{self._LLM_SYSTEM_PROMPT}\n\n{user_prompt}",
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=0.1,
                    ),
                )
                return json.loads(response.text)

            from openai import OpenAI

            client = OpenAI(api_key=config.LLM_API_KEY)
            completion = client.chat.completions.create(
                model=config.LLM_MODEL,
                messages=[
                    {"role": "system", "content": self._LLM_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                response_format={"type": "json_object"},
                temperature=0.1,
            )
            content = completion.choices[0].message.content or "{}"
            return json.loads(content)
        except Exception as exc:
            logger.warning("模組 A LLM 推論失敗，降級為規則+RAG 評分：%s", exc)
            return None

    @staticmethod
    def _compute_fallback_score(
        heuristic_score: float,
        tactics: List[str],
        similar_cases: List[ScamCase],
        best_similarity: Optional[float],
    ) -> float:
        """離線降級評分：融合話術特徵分數與檢索案例相似度。"""
        if not tactics and not similar_cases:
            return 0.1

        rag_boost = 0.0
        if similar_cases:
            sim_val = best_similarity if best_similarity is not None else 0.5
            # 結合 RAG 相似歷史案例之語意風險貢獻
            rag_boost = 0.55 * sim_val

        combined = min(1.0, heuristic_score + rag_boost)
        return round(combined, 4)

    @staticmethod
    def _build_fallback_explanation(
        score: float, tactics: List[str], similar_cases: List[ScamCase]
    ) -> str:
        """產生離線模式下清晰可讀的白話文解釋。"""
        parts: List[str] = []
        if tactics:
            parts.append(f"偵測到高風險心理話術特徵：{'、'.join(tactics)}。")
        else:
            parts.append("未偵測到典型詐騙心理話術關鍵字。")

        if similar_cases:
            top_titles = "、".join(c.title for c in similar_cases[:2])
            parts.append(f"與歷史防詐案例（如：{top_titles}）具有語意相似性。")

        if score >= config.RISK_THRESHOLD_HIGH:
            parts.append("綜合語意特徵高度疑似詐騙，請務必提高警覺並避免匯款或提供個資。")
        elif score >= config.RISK_THRESHOLD_MEDIUM:
            parts.append("內容包含部分可疑誘導特徵，建議多方查證後再進行互動。")
        else:
            parts.append("語意風險較低，但仍建議勿輕易點擊不明連結或私下交易。")

        return "".join(parts)
