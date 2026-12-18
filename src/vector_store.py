"""ChromaDB 向量知識庫封裝模組。

負責管理歷史防詐案例之語意向量索引，供資料匯入腳本寫入與模組 A（RAG）檢索使用。
"""

from pathlib import Path
from typing import Any, Dict, List, Optional

import config
from src.schemas import ScamCase


class ScamCaseVectorStore:
    """基於 ChromaDB 的歷史詐騙案例向量資料庫。"""

    COLLECTION_NAME = "scam_cases"

    def __init__(
        self,
        persist_directory: Optional[Path] = None,
        collection_name: str = COLLECTION_NAME,
        embedding_function: Optional[Any] = None,
    ) -> None:
        try:
            import chromadb
        except ImportError as exc:
            raise ImportError(
                "尚未安裝 chromadb，請執行 pip install -r requirements.txt 後再使用向量庫。"
            ) from exc

        self.persist_directory = (
            Path(persist_directory) if persist_directory else config.CHROMA_DIR
        )
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(self.persist_directory))

        ef = embedding_function or self._build_default_embedding_function()
        kwargs: Dict[str, Any] = {"name": collection_name}
        if ef is not None:
            kwargs["embedding_function"] = ef

        self.collection = self.client.get_or_create_collection(**kwargs)

    @staticmethod
    def _build_default_embedding_function() -> Optional[Any]:
        """優先載入設定的多語系 SentenceTransformer；失敗時交由 ChromaDB 預設處理。"""
        try:
            from chromadb.utils import embedding_functions

            return embedding_functions.SentenceTransformerEmbeddingFunction(
                model_name=config.EMBEDDING_MODEL
            )
        except Exception:
            return None

    def upsert_cases(self, cases: List[ScamCase]) -> int:
        """將歷史詐騙案例寫入或更新至 ChromaDB，回傳處理筆數。"""
        if not cases:
            return 0

        ids: List[str] = []
        documents: List[str] = []
        metadatas: List[Dict[str, Any]] = []

        for case in cases:
            ids.append(case.case_id)
            documents.append(f"{case.title}\n{case.content}".strip())
            metadatas.append(
                {
                    "case_id": case.case_id,
                    "title": case.title,
                    "scam_type": case.scam_type or "",
                    "source": case.source,
                    "published_at": (
                        case.published_at.isoformat() if case.published_at else ""
                    ),
                }
            )

        self.collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
        return len(cases)

    def query_similar(
        self, query_text: str, top_k: int = config.RAG_TOP_K
    ) -> List[Dict[str, Any]]:
        """依語意檢索最相似的歷史防詐案例。"""
        if not query_text.strip():
            return []

        count = self.collection.count()
        if count == 0:
            return []

        results = self.collection.query(
            query_texts=[query_text],
            n_results=min(top_k, count),
        )

        ids = results.get("ids", [[]])[0]
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        hits: List[Dict[str, Any]] = []
        for idx, case_id in enumerate(ids):
            hits.append(
                {
                    "case_id": case_id,
                    "document": docs[idx] if idx < len(docs) else "",
                    "metadata": metas[idx] if idx < len(metas) else {},
                    "distance": distances[idx] if idx < len(distances) else None,
                }
            )
        return hits
