# 結合群眾智慧與大型語言模型之社群防詐騙預警與信任評估系統

本專題建構一套**「AI 語意理解 × 網路科學信任評估」**雙引擎防詐騙預警系統，整合政府 165 反詐騙公開資料、LLM 與 RAG 案例檢索，以及抗女巫攻擊（Sybil Attack）與防資料投毒（Pending Pool）之社群信任演算法。

詳細系統設計規格與數學推導請參閱 [SPEC.md](SPEC.md)。

---

## 核心功能與系統架構

1. **前置層：實體萃取與分流（`src/entity_extractor.py`）**
   - 結合 Regex 與可選 LLM 結構化輸出，將使用者輸入拆分為非結構化語意（送入模組 A）與標準化實體（URL / LINE ID / 電話 / 銀行帳號，送入模組 B）。
   - 額外支援**可疑簡訊／對話截圖上傳**（`src/image_ocr.py`），透過 Gemini 多模態模型自動辨識圖片文字與實體。
2. **模組 A：LLM 語意與 RAG 案例相似度（`src/module_a.py`）**
   - 拆解五大詐騙心理話術特徵，並透過 ChromaDB 檢索歷史案例，產出語意風險分數 $R_{\text{AI}}$ 與白話文解釋（無 API Key 時自動降級為離線規則＋RAG 模式）。
3. **模組 B：社群關係與信任評估（`src/module_b.py`）**
   - 計算節點信任權重 $W_i = \min(W_{\max}, \alpha S_{\text{static}} + (1 - \alpha) S_{\text{dynamic}})$ 與評價時間衰減 $e^{-\lambda \Delta t}$。
   - 在相同評價方向子圖上以加權 Jaccard 相似度（$\theta = 0.6$）執行連通分量分群，並套用對數群體折減 $W_{\text{eff}}(C_k) = \max(W_i \cdot e^{-\lambda \Delta t_i})(1 + \gamma \ln m_k)$ 防禦女巫攻擊。
   - 內建 **Pending Pool 安全閘門**，須命中 165 官方名單或累積 $\ge 3$ 個獨立高信譽連通分量共識方可晉升。
4. **模組 C：綜合決策與雙引擎融合（`src/module_c.py`）**
   - 命中 165 黑名單直接觸發最高警報（$R_{\text{final}} = 1.0$）；其餘透過平滑飽和函數 $\beta = \beta_{\max} \cdot \frac{W_{\text{total}}}{W_{\text{total}} + \tau}$ 動態融合 $R_{\text{AI}}$ 與 $R_{\text{Crowd}}$。
5. **互動展示介面（`app.py`）**
   - Streamlit 風險儀表板，內建 **角色切換模擬器（Persona Switcher）**、截圖上傳辨識、Pending Pool 回饋閉環與相似案例清單。

---

## 快速開始（安裝與執行）

### 1. 建立虛擬環境並安裝套件
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. 設定環境變數
複製 `.env.example` 為 `.env`，並填入您的 API Key：
```env
LLM_PROVIDER=gemini
LLM_API_KEY=your_api_key_here
LLM_MODEL=gemini-3.5-flash-lite
```

### 3. 匯入資料至 SQLite 與 ChromaDB
```powershell
# 使用內建範例資料快速初始化
python scripts/ingest_data.py --init-sample

# 或匯入 165 Open Data CSV 與歷史案例
python scripts/ingest_data.py --blacklist data/raw/NPA_WEBURL.csv --cases data/raw/NPA_165.csv
```

### 4. 啟動 Streamlit 展示網頁
```powershell
streamlit run app.py
```

### 5. 執行單元測試與兩階段實驗
```powershell
# 執行全部 33 項單元測試
python -m unittest discover -s tests -v

# 實驗一：時間軸切分測試（加上 --use-llm 啟用真實 LLM）
python scripts/run_experiment1.py --use-llm

# 實驗二：網軍對抗性模擬實驗
python scripts/run_experiment2.py
```

---

## 實驗結果摘要

### 實驗一：真實時間軸切分測試（100 筆：50 詐騙 + 50 正常）
| 模型 | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| Baseline 1: 純關鍵字比對 | 0.5000 | 0.0000 | 0.0000 | 0.0000 |
| Baseline 2: 純 LLM（無 RAG/實體萃取） | 0.6800 | 1.0000 | 0.3600 | 0.5294 |
| **本系統: Entity Extraction + AI + RAG** | **0.8500** | **1.0000** | **0.7000** | **0.8235** |

### 實驗二：網軍對抗性模擬實驗（50% 網軍滲透洗白情境）
| 情境 | 傳統平均法偏移量 | 本系統偏移量 | 本系統最終分數 |
|---|---|---|---|
| 情境 A：低信譽免洗分身 ($W_i=0.1$) | 0.5000 | **0.0043** | 0.9340 |
| 情境 B：潛伏養號中信譽網軍 ($W_i=0.5$) | 0.5000 | **0.0147** | 0.9236 |

---

## 專案目錄結構

```text
anti-scam-system/
├── app.py                   # Streamlit 互動展示介面
├── config.py                # 路徑與演算法超參數設定
├── requirements.txt         # 套件依賴清單
├── .env.example             # 環境變數範例
├── SPEC.md                  # 系統規格與企劃書
├── scripts/
│   ├── ingest_data.py       # 165 Open Data 與案例匯入腳本
│   ├── run_experiment1.py   # 實驗一執行腳本
│   └── run_experiment2.py   # 實驗二執行腳本
├── src/
│   ├── schemas.py           # Pydantic 資料模型
│   ├── database.py          # SQLite 資料存取層
│   ├── vector_store.py      # ChromaDB 向量庫封裝
│   ├── entity_extractor.py  # 前置實體萃取與正規化
│   ├── image_ocr.py         # 截圖多模態文字辨識
│   ├── ingestion.py         # 資料清洗與批次匯入
│   ├── module_a.py          # 模組 A（話術拆解 + RAG + LLM）
│   ├── module_b.py          # 模組 B（抗女巫信任評估 + Pending Pool）
│   ├── module_c.py          # 模組 C（雙引擎平滑融合決策）
│   ├── demo_helpers.py      # 角色模擬器與 Demo 輔助
│   └── experiments/         # 實驗一與實驗二核心邏輯
└── tests/                   # 單元測試套件（共 33 項測試）
```
