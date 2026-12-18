"""實驗一執行腳本：真實時間軸切分測試（Entity Extraction + RAG 效能驗證）。

使用方式：
  python scripts/run_experiment1.py
  python scripts/run_experiment1.py --use-llm
  python scripts/run_experiment1.py --dataset data/processed/my_exp1.json
"""

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.database import DatabaseManager
from src.experiments.exp1_timeline import run_experiment1
from src.schemas import ScamCase


def generate_benchmark_dataset(output_path: Path) -> Dict[str, Any]:
    """生成對齊 SPEC.md（2026-10-01 切分點，50 詐騙 + 50 正常）之標準測試資料集。"""
    kb_cases = [
        {
            "case_id": "KB_001",
            "title": "[心得] 飆股群組假投資專員誘導儲值",
            "content": "社群廣告推薦加入飆股群組，專員保證每月高報酬且零風險，要求點擊不明網站開戶入金，要出金時要求繳交稅金。",
            "scam_type": "假投資",
            "source": "ptt",
            "published_at": "2026-08-15T10:00:00",
        },
        {
            "case_id": "KB_002",
            "title": "[警告] 假冒郵局/黑貓包裹異常釣魚簡訊",
            "content": "簡訊通知包裹地址錯誤無法投遞，附上短網址要求點擊重新確認地址並輸入信用卡資料驗證身分。",
            "scam_type": "釣魚簡訊",
            "source": "165",
            "published_at": "2026-08-22T14:20:00",
        },
        {
            "case_id": "KB_003",
            "title": "[情報] 假賣場誘導私下加聯絡方式匯款",
            "content": "拍賣網站賣家聲稱平台系統維護中，要求改用外部通訊軟體私下交易並先轉帳訂金，收到款項後隨即封鎖。",
            "scam_type": "假網拍",
            "source": "ptt",
            "published_at": "2026-09-05T09:15:00",
        },
        {
            "case_id": "KB_004",
            "title": "[心得] 假冒客服通知重複扣款要求操作提款機",
            "content": "自稱電商客服來電表示誤設高級會員分期扣款，要求前往鄰近提款機依指示輸入代碼取消設定。",
            "scam_type": "解除分期付款",
            "source": "165",
            "published_at": "2026-09-12T16:40:00",
        },
        {
            "case_id": "KB_005",
            "title": "[警告] 假冒監理或稅務機關逾期罰鍰通知",
            "content": "簡訊通知汽燃費或交通罰單逾期未繳將加倍裁罰，附上偽造政府縮網址要求線上刷卡繳費。",
            "scam_type": "釣魚簡訊",
            "source": "165",
            "published_at": "2026-09-25T11:30:00",
        },
    ]

    scam_templates = [
        "【內部名額】老師親自帶單佈局下週潛力股，點 vip-stock{i}.tw 或加賴 stock_vip{i} 領取免費名單",
        "您的宅配包裹因收件資訊不完整暫停配送，請於 24 小時內點 bit.ly/pkg-{i} 補填並驗證信用卡",
        "系統檢測您的網拍訂單重複下單將自動扣款，請立即聯繫專員 LINE: cs_help{i} 協助辦理取消",
        "通知：您的汽燃費逾期未繳將依法強制執行，請點擊 tw-gov{i}.vip 立即線上繳納以免受罰",
        "蝦皮賣場暫時異常，請直接加我 LINE: seller_{i} 私下交易享免運優惠，先匯訂金馬上出貨",
    ]
    normal_templates = [
        "請問這件外套 M 號還有現貨嗎？如果有的話我直接在蝦皮賣場下單，謝謝！",
        "明天中午 12 點在公司樓下牛肉麵店集合好嗎？記得帶雨傘，氣象說會下雨。",
        "剛剛已經在官方 App 完成信用卡帳單繳費了，下週出國前記得再檢查一次護照效期。",
        "這週末想去台中看展覽，高鐵票已經訂好早上九點半的車次，到時候站內碰面。",
        "感謝分享食譜！我昨天照著步驟做一次馬鈴薯燉肉，家人覺得味道很不錯。",
    ]

    test_cases: List[Dict[str, Any]] = []
    for idx in range(50):
        tmpl = scam_templates[idx % len(scam_templates)]
        test_cases.append(
            {
                "id": f"TEST_SCAM_{idx+1:03d}",
                "text": tmpl.format(i=idx + 1),
                "label": 1,
                "published_at": f"2026-10-{(idx % 28) + 1:02d}T10:00:00",
            }
        )
    for idx in range(50):
        tmpl = normal_templates[idx % len(normal_templates)]
        test_cases.append(
            {
                "id": f"TEST_NORM_{idx+1:03d}",
                "text": tmpl,
                "label": 0,
                "published_at": f"2026-10-{(idx % 28) + 1:02d}T15:00:00",
            }
        )

    dataset = {
        "cutoff_date": "2026-10-01T00:00:00",
        "kb_cases": kb_cases,
        "test_cases": test_cases,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(dataset, f, ensure_ascii=False, indent=2)
    return dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="執行實驗一：真實時間軸切分測試")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=config.PROCESSED_DATA_DIR / "exp1_dataset.json",
        help="時間軸切分資料集 JSON 路徑",
    )
    parser.add_argument(
        "--regenerate",
        action="store_true",
        help="強制重新生成標準測試資料集",
    )
    parser.add_argument(
        "--use-llm",
        action="store_true",
        help="啟用真實 LLM API（需先設定 LLM_API_KEY）",
    )
    args = parser.parse_args()

    config.ensure_directories()
    if args.regenerate or not args.dataset.exists():
        dataset = generate_benchmark_dataset(args.dataset)
        print(f"已生成標準測試資料集：{args.dataset}")
    else:
        with args.dataset.open("r", encoding="utf-8") as f:
            dataset = json.load(f)

    cutoff_dt = datetime.fromisoformat(dataset["cutoff_date"])
    kb_cases = [ScamCase.model_validate(c) for c in dataset["kb_cases"]]
    test_items = dataset["test_cases"]

    exp_db_path = config.PROCESSED_DATA_DIR / "exp1_temp.db"
    if exp_db_path.exists():
        exp_db_path.unlink()
    db = DatabaseManager(db_path=exp_db_path)

    results = run_experiment1(
        kb_cases=kb_cases,
        test_items=test_items,
        cutoff_dt=cutoff_dt,
        db=db,
        use_llm=args.use_llm,
    )

    # 儲存 JSON 與 CSV 報表
    json_out = config.PROCESSED_DATA_DIR / "exp1_results.json"
    with json_out.open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    csv_out = config.PROCESSED_DATA_DIR / "exp1_metrics.csv"
    with csv_out.open("w", encoding="utf-8-sig", newline="") as f:
        fieldnames = [
            "model_name",
            "total",
            "tp",
            "fp",
            "tn",
            "fn",
            "accuracy",
            "precision",
            "recall",
            "f1_score",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results["metrics"])

    print(
        f"\n=== 實驗一結果（切分點：{results['cutoff_date']}，"
        f"KB 案例數：{results['kb_total_before_cutoff']}，"
        f"測試集：{results['test_scam_count']} 詐騙 + {results['test_normal_count']} 正常）==="
    )
    print(
        "| 模型 | Accuracy | Precision | Recall | F1-score | TP | FP | TN | FN |"
    )
    print("|---|---|---|---|---|---|---|---|---|")
    for m in results["metrics"]:
        print(
            f"| {m['model_name']} | {m['accuracy']:.4f} | {m['precision']:.4f} | "
            f"{m['recall']:.4f} | {m['f1_score']:.4f} | {m['tp']} | {m['fp']} | "
            f"{m['tn']} | {m['fn']} |"
        )
    print(f"\n詳細結果已儲存至：\n- {json_out}\n- {csv_out}")


if __name__ == "__main__":
    main()
