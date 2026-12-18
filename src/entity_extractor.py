"""前置層：實體萃取與分流模組（Entity Extraction）。

結合正規表達式（Regex）與可選之 LLM 結構化輸出（JSON），
將使用者輸入拆分為：
1. 非結構化語意（narrative）-> 送入模組 A（LLM + RAG）
2. 結構化實體（URL / LINE ID / 電話 / 銀行帳號）-> 送入模組 B（Trust System）

所有萃取與外部匯入之實體皆共用本模組之正規化函式，確保比對鍵值一致。
"""

import json
import logging
import re
from typing import Callable, List, Optional, Set
from urllib.parse import urlparse

import config
from src.schemas import ExtractedEntities

logger = logging.getLogger(__name__)

# ==============================================================================
# Regex 樣式定義
# ==============================================================================
# 1. 完整網址或無 scheme 之常見網域（如 bit.ly/xyz、fake-shop.com/login）
_FULL_URL_PATTERN = re.compile(
    r"https?://[^\s\u4e00-\u9fff<>\"'()\[\]{}]+",
    re.IGNORECASE,
)
_BARE_DOMAIN_PATTERN = re.compile(
    r"(?<![A-Za-z0-9@._-])"
    r"(?:[A-Za-z0-9-]+\.)+"
    r"(?:com|tw|net|org|edu|gov|io|ly|cc|xyz|vip|shop|club|info|top|me|co|app|site|online|biz|live|fun)"
    r"(?:\.[A-Za-z]{2,3})?"
    r"(?:/[^\s\u4e00-\u9fff<>\"'()\[\]{}]*)?",
    re.IGNORECASE,
)

# 2. LINE ID（需搭配上下文關鍵字以降低誤判）
_LINE_ID_PATTERN = re.compile(
    r"(?:LINE\s*(?:ID|帳號)?|加\s*LINE|加\s*賴|賴\s*(?:ID|帳號)?)"
    r"\s*[:：為是]?\s*"
    r"([@A-Za-z0-9][A-Za-z0-9._-]{1,29})",
    re.IGNORECASE,
)

# 3. 台灣手機與市話/0800
_MOBILE_PHONE_PATTERN = re.compile(
    r"(?<![\d])(?:\+?886[-\s]?)?0?9\d{2}[-\s]?\d{3}[-\s]?\d{3}(?![\d])"
)
_LANDLINE_PHONE_PATTERN = re.compile(
    r"(?<![\d])(?:0800[-\s]?\d{3}[-\s]?\d{3}|0[2-8][-\s]?\d{3,4}[-\s]?\d{4})(?![\d])"
)

# 4. 銀行帳號：
#    (a) 搭配匯款/銀行/帳號關鍵字之 10~16 碼數字（允許連字號）
#    (b) 獨立出現之 11~16 碼連續數字（避開 10 碼手機）
_CONTEXT_BANK_PATTERN = re.compile(
    r"(?:帳號|帳戶|匯款|轉帳|戶頭|銀行)\s*[:：為是]?\s*"
    r"(?:\(\d{3}\)\s*)?"
    r"(\d(?:[-\s]?\d){9,15})",
)
_STANDALONE_BANK_PATTERN = re.compile(r"(?<![\d-])\d{11,16}(?![\d-])")

_TRAILING_PUNCTUATION = ".,;:!?)]}'\"。，；：！？）」』】"


# ==============================================================================
# 實體正規化函式（供萃取與 165/社群資料匯入共用）
# ==============================================================================
def normalize_url(raw_url: str) -> str:
    """正規化 URL 或網域：轉小寫、移除協定與 www. 前綴及尾部斜線。"""
    cleaned = raw_url.strip().rstrip(_TRAILING_PUNCTUATION)
    if not cleaned:
        return ""

    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", cleaned):
        parsed = urlparse(f"https://{cleaned}")
    else:
        parsed = urlparse(cleaned)

    host = parsed.netloc.lower()
    if host.startswith("www."):
        host = host[4:]

    path = parsed.path.rstrip("/")
    query = f"?{parsed.query}" if parsed.query else ""
    return f"{host}{path}{query}"


def normalize_line_id(raw_id: str) -> str:
    """正規化 LINE ID：去除前後空白與標點並轉小寫。"""
    cleaned = raw_id.strip().rstrip(_TRAILING_PUNCTUATION)
    return cleaned.lower()


def normalize_phone(raw_phone: str) -> str:
    """正規化台灣電話號碼：移除分隔符號，並將 +886/886 開頭手機轉為 09 開頭。"""
    digits = re.sub(r"[^\d]", "", raw_phone)
    if digits.startswith("886") and len(digits) == 12 and digits[3] == "9":
        return "0" + digits[3:]
    if len(digits) == 9 and digits.startswith("9"):
        return "0" + digits
    return digits


def normalize_bank_account(raw_account: str) -> str:
    """正規化銀行帳號：僅保留數字字元。"""
    return re.sub(r"[^\d]", "", raw_account)


def _deduplicate_preserve_order(
    items: List[str], normalizer: Callable[[str], str]
) -> List[str]:
    """套用正規化並依出現順序去重。"""
    seen: Set[str] = set()
    result: List[str] = []
    for item in items:
        norm = normalizer(item)
        if norm and norm not in seen:
            seen.add(norm)
            result.append(norm)
    return result


# ==============================================================================
# 萃取器實作
# ==============================================================================
def extract_with_regex(text: str) -> ExtractedEntities:
    """使用純正規表達式從文字中萃取結構化實體與語意內容。"""
    if not text or not text.strip():
        return ExtractedEntities()

    # 1. URL / 網域
    full_urls = _FULL_URL_PATTERN.findall(text)
    bare_domains = _BARE_DOMAIN_PATTERN.findall(text)
    urls = _deduplicate_preserve_order(full_urls + bare_domains, normalize_url)

    # 2. LINE ID（排除誤抓到純 http 開頭字串）
    raw_line_ids = [
        match
        for match in _LINE_ID_PATTERN.findall(text)
        if not match.lower().startswith("http")
    ]
    line_ids = _deduplicate_preserve_order(raw_line_ids, normalize_line_id)

    # 3. 電話號碼
    raw_phones = _MOBILE_PHONE_PATTERN.findall(text) + _LANDLINE_PHONE_PATTERN.findall(
        text
    )
    phones = _deduplicate_preserve_order(raw_phones, normalize_phone)
    phone_set = set(phones)

    # 4. 銀行帳號（排除已被識別為電話號碼的數字串）
    raw_accounts = _CONTEXT_BANK_PATTERN.findall(
        text
    ) + _STANDALONE_BANK_PATTERN.findall(text)
    bank_accounts = [
        acc
        for acc in _deduplicate_preserve_order(raw_accounts, normalize_bank_account)
        if acc not in phone_set and 10 <= len(acc) <= 16
    ]

    narrative = re.sub(r"\s+", " ", text).strip()

    return ExtractedEntities(
        narrative=narrative,
        urls=urls,
        line_ids=line_ids,
        phones=phones,
        bank_accounts=bank_accounts,
    )


class EntityExtractor:
    """前置實體萃取與分流器（Regex 為主，可選 LLM 結構化增強）。"""

    _LLM_SYSTEM_PROMPT = (
        "你是一個防詐騙系統的前置實體萃取器。請從使用者輸入的文字中，"
        "精準萃取出結構化實體並輸出純 JSON，欄位包含："
        '{"narrative": "語意摘要", "urls": [], "line_ids": [], "phones": [], "bank_accounts": []}。'
        "若某欄位沒有對應資訊請回傳空陣列。"
    )

    def __init__(self, use_llm_by_default: bool = False) -> None:
        self.use_llm_by_default = use_llm_by_default

    def extract(
        self, text: str, use_llm: Optional[bool] = None
    ) -> ExtractedEntities:
        """萃取文字中的實體與語意，必要時結合 LLM 進行補全。"""
        regex_result = extract_with_regex(text)
        should_use_llm = (
            self.use_llm_by_default if use_llm is None else use_llm
        )

        if not should_use_llm or not config.LLM_API_KEY:
            return regex_result

        llm_result = self._extract_with_llm(text)
        if llm_result is None:
            return regex_result

        return self._merge_results(regex_result, llm_result)

    def _extract_with_llm(self, text: str) -> Optional[ExtractedEntities]:
        """透過設定的 LLM Provider 進行結構化 JSON 實體萃取。"""
        try:
            if config.LLM_PROVIDER.lower() == "gemini":
                from google import genai
                from google.genai import types

                client = genai.Client(api_key=config.LLM_API_KEY)
                response = client.models.generate_content(
                    model=config.LLM_MODEL,
                    contents=f"{self._LLM_SYSTEM_PROMPT}\n\n輸入文字：\n{text}",
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=0.0,
                    ),
                )
                payload = json.loads(response.text)
            else:
                from openai import OpenAI

                client = OpenAI(api_key=config.LLM_API_KEY)
                completion = client.chat.completions.create(
                    model=config.LLM_MODEL,
                    messages=[
                        {"role": "system", "content": self._LLM_SYSTEM_PROMPT},
                        {"role": "user", "content": text},
                    ],
                    response_format={"type": "json_object"},
                    temperature=0.0,
                )
                content = completion.choices[0].message.content or "{}"
                payload = json.loads(content)

            return ExtractedEntities.model_validate(payload)
        except Exception as exc:
            logger.warning("LLM 實體萃取失敗，降級使用 Regex 結果：%s", exc)
            return None

    @staticmethod
    def _merge_results(
        base: ExtractedEntities, extra: ExtractedEntities
    ) -> ExtractedEntities:
        """合併 Regex 與 LLM 萃取結果，並套用一致的正規化與去重。"""
        urls = _deduplicate_preserve_order(base.urls + extra.urls, normalize_url)
        line_ids = _deduplicate_preserve_order(
            base.line_ids + extra.line_ids, normalize_line_id
        )
        phones = _deduplicate_preserve_order(base.phones + extra.phones, normalize_phone)
        phone_set = set(phones)
        bank_accounts = [
            acc
            for acc in _deduplicate_preserve_order(
                base.bank_accounts + extra.bank_accounts, normalize_bank_account
            )
            if acc not in phone_set and 10 <= len(acc) <= 16
        ]

        narrative = base.narrative or extra.narrative
        return ExtractedEntities(
            narrative=narrative,
            urls=urls,
            line_ids=line_ids,
            phones=phones,
            bank_accounts=bank_accounts,
        )
