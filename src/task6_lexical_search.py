"""
Task 6 — Lexical Search Module (BM25).

Mặc định sử dụng BM25. Nếu dùng phương pháp khác (TF-IDF, Elasticsearch,
Weaviate BM25 built-in), hãy giải thích cơ chế trong buổi demo → +5 bonus.

Cài đặt:
    pip install rank-bm25

BM25 hoạt động thế nào:
    - Term Frequency (TF): từ xuất hiện nhiều trong document → điểm cao
    - Inverse Document Frequency (IDF): từ hiếm → quan trọng hơn
    - Document length normalization: document dài không bị ưu tiên quá mức
    - Formula: score(q,d) = Σ IDF(qi) * (tf(qi,d) * (k1+1)) / (tf(qi,d) + k1*(1-b+b*|d|/avgdl))
    - k1=1.5 (term saturation), b=0.75 (length normalization)
"""

import json
import numpy as np
from pathlib import Path
from rank_bm25 import BM25Okapi

# Đường dẫn vector store (để load corpus đã chunk)
VECTOR_STORE_FILE = Path(__file__).parent.parent / "data" / "vector_store.json"
STANDARDIZED_DIR = Path(__file__).parent.parent / "data" / "standardized"

# Cache BM25 index và corpus
_bm25_index = None
_corpus: list[dict] = []


def _load_corpus() -> list[dict]:
    """
    Load corpus từ vector_store.json (chunks đã tạo ở Task 4).
    Nếu chưa có vector store, load trực tiếp từ markdown files.
    """
    global _corpus

    if _corpus:
        return _corpus

    # Ưu tiên load từ vector store (đã chunk sẵn)
    if VECTOR_STORE_FILE.exists():
        with open(VECTOR_STORE_FILE, "r", encoding="utf-8") as f:
            chunks = json.load(f)
        _corpus = [{"content": c["content"], "metadata": c.get("metadata", {})} for c in chunks]
        return _corpus

    # Fallback: load trực tiếp từ markdown files
    if STANDARDIZED_DIR.exists():
        for md_file in STANDARDIZED_DIR.rglob("*.md"):
            content = md_file.read_text(encoding="utf-8")
            doc_type = "legal" if "legal" in str(md_file) else "news"
            _corpus.append({
                "content": content,
                "metadata": {"source": md_file.name, "type": doc_type}
            })

    return _corpus


def _build_bm25_index() -> BM25Okapi:
    """
    Xây dựng BM25 index từ corpus.

    Tokenization: sử dụng simple whitespace split + lowercase.
    Cho tiếng Việt, cách này hoạt động khá tốt vì:
    - Từ tiếng Việt phổ biến đã tách sẵn (space-separated)
    - BM25 chỉ cần keyword matching, không cần semantic understanding
    """
    global _bm25_index

    if _bm25_index is not None:
        return _bm25_index

    corpus = _load_corpus()
    if not corpus:
        return None

    # Tokenize corpus: lowercase + split by whitespace
    tokenized_corpus = [doc["content"].lower().split() for doc in corpus]
    _bm25_index = BM25Okapi(tokenized_corpus)

    return _bm25_index


def lexical_search(query: str, top_k: int = 10) -> list[dict]:
    """
    Tìm kiếm từ khóa sử dụng BM25.

    Args:
        query: Câu truy vấn
        top_k: Số lượng kết quả tối đa

    Returns:
        List of {
            'content': str,
            'score': float,      # BM25 score
            'metadata': dict
        }
        Sorted by score descending.
    """
    corpus = _load_corpus()
    bm25 = _build_bm25_index()

    if not corpus or bm25 is None:
        return []

    # Tokenize query
    tokenized_query = query.lower().split()

    # Tính BM25 scores cho tất cả documents
    scores = bm25.get_scores(tokenized_query)

    # Lấy top_k indices (sorted descending by score)
    top_indices = np.argsort(scores)[::-1][:top_k]

    # Build kết quả — chỉ lấy documents có score > 0
    results = []
    for idx in top_indices:
        if scores[idx] > 0:
            results.append({
                "content": corpus[idx]["content"],
                "score": float(scores[idx]),
                "metadata": corpus[idx].get("metadata", {})
            })

    return results


if __name__ == "__main__":
    # Test
    test_queries = [
        "Điều 248 tàng trữ trái phép chất ma tuý",
        "nghệ sĩ bị bắt ma tuý",
        "luật phòng chống ma tuý 2021",
    ]
    for q in test_queries:
        print(f"\nQuery: {q}")
        print("-" * 50)
        results = lexical_search(q, top_k=5)
        for i, r in enumerate(results, 1):
            print(f"  {i}. [{r['score']:.3f}] {r['content'][:80]}...")
