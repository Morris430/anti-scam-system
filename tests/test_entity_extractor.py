"""前置層實體萃取與正規化單元測試。"""

import unittest

from src.entity_extractor import (
    EntityExtractor,
    extract_with_regex,
    normalize_bank_account,
    normalize_line_id,
    normalize_phone,
    normalize_url,
)
from src.schemas import EntityType


class TestEntityNormalization(unittest.TestCase):
    """測試各類實體正規化函式。"""

    def test_normalize_url(self) -> None:
        self.assertEqual(
            normalize_url("https://www.Fake-Shop.com/login/"),
            "fake-shop.com/login",
        )
        self.assertEqual(normalize_url("bit.ly/xyz。"), "bit.ly/xyz")

    def test_normalize_line_id(self) -> None:
        self.assertEqual(normalize_line_id(" Scam123，"), "scam123")
        self.assertEqual(normalize_line_id("@VIP_Invest"), "@vip_invest")

    def test_normalize_phone(self) -> None:
        self.assertEqual(normalize_phone("+886-912-345-678"), "0912345678")
        self.assertEqual(normalize_phone("02-2345-6789"), "0223456789")

    def test_normalize_bank_account(self) -> None:
        self.assertEqual(
            normalize_bank_account("1234-5678-9012-34"), "12345678901234"
        )


class TestEntityExtractor(unittest.TestCase):
    """測試綜合文字的實體萃取與分流。"""

    def test_spec_example(self) -> None:
        text = "恭喜中獎，請點 bit.ly/xyz 或加專員 LINE: scam123"
        result = extract_with_regex(text)

        self.assertEqual(result.urls, ["bit.ly/xyz"])
        self.assertEqual(result.line_ids, ["scam123"])
        self.assertEqual(result.phones, [])
        self.assertEqual(result.bank_accounts, [])
        self.assertIn("恭喜中獎", result.narrative)

        pairs = result.to_entity_pairs()
        self.assertIn((EntityType.URL, "bit.ly/xyz"), pairs)
        self.assertIn((EntityType.LINE_ID, "scam123"), pairs)

    def test_mixed_entities_without_phone_bank_collision(self) -> None:
        text = (
            "請立即聯繫 0912-345-678 或加賴 @invest888，"
            "並於今日內匯款至帳號 012-1234567890123，"
            "網址：https://www.scam-vip.tw/pay/"
        )
        extractor = EntityExtractor(use_llm_by_default=False)
        result = extractor.extract(text)

        self.assertEqual(result.phones, ["0912345678"])
        self.assertEqual(result.line_ids, ["@invest888"])
        self.assertEqual(result.bank_accounts, ["0121234567890123"])
        self.assertEqual(result.urls, ["scam-vip.tw/pay"])

    def test_empty_and_plain_text(self) -> None:
        self.assertEqual(extract_with_regex("   ").to_entity_pairs(), [])
        plain = extract_with_regex("請問這家網拍安全嗎？對方一直催我趕快下單。")
        self.assertEqual(plain.to_entity_pairs(), [])
        self.assertEqual(
            plain.narrative, "請問這家網拍安全嗎？對方一直催我趕快下單。"
        )


if __name__ == "__main__":
    unittest.main()
