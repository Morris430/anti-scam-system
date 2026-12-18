"""全域設定與演算法超參數配置模組。

所有路徑、模型參數、網路科學信任權重公式超參數與安全閘門閾值皆集中於此管理，
數值嚴格對齊 SPEC.md 規格設計。
"""

import math
import os
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


# ==============================================================================
# 1. 專案目錄與資料庫路徑
# ==============================================================================
BASE_DIR: Path = Path(__file__).resolve().parent
DATA_DIR: Path = BASE_DIR / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
CHROMA_DIR: Path = DATA_DIR / "chroma"
SQLITE_DB_PATH: Path = Path(
    os.getenv("SQLITE_DB_PATH", str(DATA_DIR / "anti_scam.db"))
)


def ensure_directories() -> None:
    """確保系統運作所需的資料與資料庫目錄存在。"""
    for directory in (DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, CHROMA_DIR):
        directory.mkdir(parents=True, exist_ok=True)


# ==============================================================================
# 2. LLM 與向量檢索設定（模組 A）
# ==============================================================================
LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "gemini")
LLM_API_KEY: str = os.getenv("LLM_API_KEY", "")
LLM_MODEL: str = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")
EMBEDDING_MODEL: str = os.getenv(
    "EMBEDDING_MODEL", "paraphrase-multilingual-MiniLM-L12-v2"
)
RAG_TOP_K: int = int(os.getenv("RAG_TOP_K", "5"))


# ==============================================================================
# 3. 網路科學與信任評估超參數（模組 B）
# ==============================================================================
# 單一節點信任權重：W_i = min(W_MAX, ALPHA * S_static + (1 - ALPHA) * S_dynamic)
W_MAX: float = 1.0
ALPHA: float = 0.4

# 評價新鮮度時間衰減：exp(-LAMBDA * delta_t_days)
TIME_DECAY_HALF_LIFE_DAYS: float = 30.0
TIME_DECAY_LAMBDA: float = math.log(2.0) / TIME_DECAY_HALF_LIFE_DAYS

# 社交圖譜 Jaccard 相似度與連通分量分群
JACCARD_BOARD_WEIGHT: float = 0.5
JACCARD_THREAD_WEIGHT: float = 0.5
JACCARD_THRESHOLD: float = 0.6  # theta = 0.6

# 對數群體折減：W_eff(C_k) = max(W_i * decay) * (1 + GAMMA * ln(m_k))
CLUSTER_DISCOUNT_GAMMA: float = 0.2


# ==============================================================================
# 4. 雙引擎動態融合超參數（模組 C）
# ==============================================================================
# beta = BETA_MAX * (W_total / (W_total + FUSION_TAU))
BETA_MAX: float = 0.6
FUSION_TAU: float = 1.5

# 風險等級閾值
RISK_THRESHOLD_HIGH: float = 0.7
RISK_THRESHOLD_MEDIUM: float = 0.4


# ==============================================================================
# 5. 安全回饋閉環與身分對齊（Pending Pool）
# ==============================================================================
PENDING_MIN_INDEPENDENT_NODES: int = 3  # 至少 3 個不同連通分量之獨立節點
PENDING_MIN_NODE_WEIGHT: float = 0.6  # 節點信任權重門檻 W_i >= 0.6
GUEST_STATIC_TRUST: float = 0.05  # 未綁定訪客預設靜態信譽 S_static = 0.05
