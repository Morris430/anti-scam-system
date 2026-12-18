"""截圖多模態辨識模組。

透過 Gemini Multimodal API 將使用者上傳的簡訊、聊天對話或可疑網頁截圖
轉換為純文字內容（保留網址、LINE ID、電話與銀行帳號），供後續防詐管線分析。
"""

import logging
from typing import Tuple

import config

logger = logging.getLogger(__name__)

_IMAGE_OCR_PROMPT = (
    "你是一個防詐騙系統的截圖文字辨識器。"
    "請精準辨識並抄錄這張截圖中的所有文字內容，特別留意任何網址（URL）、"
    "LINE ID、電話號碼、銀行帳號與對話話術。"
    "請直接輸出辨識出的文字內容（繁體中文），不要加入多餘的免責聲明。"
)


def extract_text_from_image(
    image_bytes: bytes, mime_type: str = "image/png"
) -> Tuple[bool, str]:
    """從圖片位元組中辨識文字內容，回傳 (是否成功, 辨識文字或錯誤訊息)。"""
    if not image_bytes:
        return False, "上傳的圖片內容為空。"

    if not config.LLM_API_KEY:
        return False, "未設定 LLM_API_KEY，無法進行截圖辨識，請改以文字貼上。"

    if config.LLM_PROVIDER.lower() != "gemini":
        return (
            False,
            f"目前截圖多模態辨識僅支援 Gemini（目前設定為 {config.LLM_PROVIDER}）。",
        )

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=config.LLM_API_KEY)
        response = client.models.generate_content(
            model=config.LLM_MODEL,
            contents=[
                types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
                _IMAGE_OCR_PROMPT,
            ],
            config=types.GenerateContentConfig(temperature=0.0),
        )
        extracted_text = (response.text or "").strip()
        if not extracted_text:
            return False, "未能從截圖中辨識出文字內容，請確認圖片是否清晰。"
        return True, extracted_text
    except Exception as exc:
        logger.warning("截圖多模態辨識失敗：%s", exc)
        return False, f"截圖辨識失敗：{exc}"
