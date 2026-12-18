"""實驗二執行腳本：網軍對抗性模擬實驗（10% / 30% / 50% 滲透率對照）。

使用方式：
  python scripts/run_experiment2.py
"""

import argparse
import csv
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.experiments.exp2_sybil import run_experiment2


def main() -> None:
    parser = argparse.ArgumentParser(description="執行實驗二：網軍對抗性模擬實驗")
    parser.add_argument("--nodes", type=int, default=100, help="模擬社群節點總數")
    parser.add_argument(
        "--ai-score", type=float, default=0.85, help="目標詐騙網址之基準 AI 風險分數"
    )
    args = parser.parse_args()

    config.ensure_directories()
    output = run_experiment2(total_nodes=args.nodes, ai_risk_score=args.ai_score)

    json_out = config.PROCESSED_DATA_DIR / "exp2_results.json"
    with json_out.open("w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    csv_out = config.PROCESSED_DATA_DIR / "exp2_metrics.csv"
    with csv_out.open("w", encoding="utf-8-sig", newline="") as f:
        fieldnames = list(output["results"][0].keys())
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output["results"])

    print(
        f"\n=== 實驗二結果（總節點數：{output['total_nodes']}，目標網址 R_AI={output['ai_risk_score']}）==="
    )
    print(
        "| 情境 | 網軍比例 | 傳統平均法分數 | 傳統偏移量 | 本系統最終分數 | 本系統偏移量 | R_Crowd | W_total |"
    )
    print("|---|---|---|---|---|---|---|---|")
    for r in output["results"]:
        print(
            f"| {r['scenario']} | {int(r['sybil_ratio']*100)}% | "
            f"{r['naive_score']:.4f} | {r['naive_drift']:.4f} | "
            f"{r['system_final_score']:.4f} | {r['system_drift']:.4f} | "
            f"{r['system_crowd_score']:.4f} | {r['system_w_total']:.2f} |"
        )
    print(f"\n詳細結果已儲存至：\n- {json_out}\n- {csv_out}")


if __name__ == "__main__":
    main()
