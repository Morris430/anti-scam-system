"""165 Open Data 與歷史防詐案例匯入 CLI 腳本。

使用方式：
1. 產生並匯入範例資料（供快速打通 MVP）：
   python scripts/ingest_data.py --init-sample

2. 匯入自訂 165 CSV/JSON 與 PTT 歷史案例：
   python scripts/ingest_data.py --blacklist data/raw/165.csv --cases data/raw/ptt_cases.json
"""

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Tuple

# 確保可直接從專案根目錄執行腳本
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.database import DatabaseManager
from src.ingestion import ingest_blacklist_file, ingest_scam_cases_file


def create_sample_datasets(raw_dir: Path) -> Tuple[Path, Path]:
    """在 data/raw/ 建立測試用 165 黑名單與 PTT 歷史案例範例檔。"""
    raw_dir.mkdir(parents=True, exist_ok=True)
    blacklist_path = raw_dir / "sample_165_blacklist.csv"
    cases_path = raw_dir / "sample_ptt_cases.json"

    blacklist_rows = [
        {
            "網站名稱": "極速飆股投資學院",
            "網址": "https://www.vip-stock888.tw/",
            "詐騙LINE ID": "@stock888",
            "類別": "假投資",
            "通報日期": "2026-09-15",
        },
        {
            "網站名稱": "限時清倉名牌鞋館",
            "網址": "http://cheap-shoes.shop/promo",
            "電話": "+886-912-345-678",
            "類別": "假網拍",
            "通報日期": "2026-09-20",
        },
        {
            "網站名稱": "郵局包裹異常驗證中心",
            "網址": "bit.ly/post-verify-tw",
            "類別": "釣魚簡訊",
            "通報日期": "2026-10-01",
        },
    ]

    with blacklist_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["網站名稱", "網址", "詐騙LINE ID", "電話", "類別", "通報日期"],
        )
        writer.writeheader()
        writer.writerows(blacklist_rows)

    sample_cases = [
        {
            "case_id": "PTT_BUNCO_001",
            "title": "[心得] 差點被假投資老師帶單群組騙光積蓄",
            "content": (
                "在臉書看到免費領取飆股名單廣告，加入專員 LINE: @stock888 後，"
                "對方保證每月獲利 30% 且穩賺不賠，要求我點擊 vip-stock888.tw 註冊儲值。"
            ),
            "scam_type": "假投資",
            "source": "ptt",
            "published_at": "2026-09-16T10:30:00",
        },
        {
            "case_id": "PTT_BUNCO_002",
            "title": "[警告] 假冒賣家要求加 LINE 私下交易並操作 ATM",
            "content": (
                "買家說網拍系統凍結，傳了 bit.ly/post-verify-tw 連結給我，"
                "假客服打 0912-345-678 叫我去 ATM 解除分期付款設定。"
            ),
            "scam_type": "解除分期付款",
            "source": "ptt",
            "published_at": "2026-09-25T18:45:00",
        },
        {
            "case_id": "PTT_BUNCO_003",
            "title": "[情報] 假冒監理站汽燃費逾期釣魚簡訊",
            "content": (
                "收到簡訊通知汽燃費逾期未繳將罰鍰，附上偽造的 gov-tw.vip 網址要求輸入信用卡號。"
            ),
            "scam_type": "釣魚簡訊",
            "source": "ptt",
            "published_at": "2026-10-02T09:10:00",
        },
    ]

    with cases_path.open("w", encoding="utf-8") as f:
        json.dump(sample_cases, f, ensure_ascii=False, indent=2)

    return blacklist_path, cases_path


def main() -> None:
    parser = argparse.ArgumentParser(description="165 Open Data 與歷史案例匯入工具")
    parser.add_argument("--blacklist", type=Path, help="165 黑名單檔案路徑 (CSV/JSON)")
    parser.add_argument("--cases", type=Path, help="歷史案例檔案路徑 (JSON/JSONL/CSV)")
    parser.add_argument(
        "--init-sample",
        action="store_true",
        help="建立並匯入 data/raw/ 下的範例資料集",
    )
    parser.add_argument(
        "--skip-vector",
        action="store_true",
        help="略過 ChromaDB 向量索引建立（僅寫入 SQLite）",
    )
    args = parser.parse_args()

    config.ensure_directories()
    db = DatabaseManager()

    blacklist_path = args.blacklist
    cases_path = args.cases

    if args.init_sample:
        sample_bl, sample_cases = create_sample_datasets(config.RAW_DATA_DIR)
        blacklist_path = blacklist_path or sample_bl
        cases_path = cases_path or sample_cases
        print(f"已產生範例資料：\n  - {sample_bl}\n  - {sample_cases}")

    if not blacklist_path and not cases_path:
        parser.print_help()
        return

    if blacklist_path:
        bl_summary = ingest_blacklist_file(blacklist_path, db=db)
        print(
            f"[165 黑名單匯入完成] 寫入 {bl_summary.blacklist_inserted} 筆實體，"
            f"略過 {bl_summary.skipped_rows} 列"
        )

    if cases_path:
        vector_store = None
        if not args.skip_vector:
            try:
                from src.vector_store import ScamCaseVectorStore

                vector_store = ScamCaseVectorStore()
            except ImportError as exc:
                print(f"[警告] {exc}，本次僅寫入 SQLite。")

        case_summary = ingest_scam_cases_file(
            cases_path, db=db, vector_store=vector_store
        )
        print(
            f"[歷史案例匯入完成] SQLite 寫入 {case_summary.cases_inserted_sqlite} 筆，"
            f"ChromaDB 索引 {case_summary.cases_indexed_vector} 筆，"
            f"略過 {case_summary.skipped_rows} 列"
        )


if __name__ == "__main__":
    main()
