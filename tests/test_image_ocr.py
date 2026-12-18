"""截圖多模態文字辨識模組單元測試。"""

from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from src.image_ocr import extract_text_from_image


class TestImageOCR(unittest.TestCase):
    """驗證截圖上傳辨識邏輯與錯誤降級處理。"""

    def test_empty_image_bytes(self) -> None:
        ok, msg = extract_text_from_image(b"")
        self.assertFalse(ok)
        self.assertIn("為空", msg)

    def test_missing_api_key(self) -> None:
        with patch("config.LLM_API_KEY", ""):
            ok, msg = extract_text_from_image(b"fake-png-bytes")
            self.assertFalse(ok)
            self.assertIn("LLM_API_KEY", msg)

    def test_gemini_multimodal_extraction(self) -> None:
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = SimpleNamespace(
            text="恭喜中獎，請點 bit.ly/xyz 領取獎金"
        )
        with patch("config.LLM_API_KEY", "dummy-key"), patch(
            "config.LLM_PROVIDER", "gemini"
        ), patch("google.genai.Client", return_value=mock_client):
            ok, text = extract_text_from_image(b"fake-png-bytes", mime_type="image/png")
            self.assertTrue(ok)
            self.assertIn("bit.ly/xyz", text)


if __name__ == "__main__":
    unittest.main()
