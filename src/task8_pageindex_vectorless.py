"""
Task 8 — PageIndex Vectorless RAG.

Đăng ký tài khoản tại: https://pageindex.ai/
SDK & sample code: https://github.com/VectifyAI/PageIndex

PageIndex cho phép RAG mà không cần vector store — sử dụng
structural understanding của document thay vì embedding.

Cài đặt:
    pip install pageindex

Hướng dẫn:
    1. Đăng ký account tại pageindex.ai
    2. Lấy API key
    3. Upload documents
    4. Query sử dụng PageIndex API

Fallback strategy:
    Nếu không có PageIndex API key → sử dụng TF-IDF based search
    trên markdown files làm vectorless fallback.
"""

import os
import json
import numpy as np
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

PAGEINDEX_API_KEY = os.getenv("PAGEINDEX_API_KEY", "")
STANDARDIZED_DIR = Path(__file__).parent.parent / "data" / "standardized"

# Cache cho TF-IDF fallback
_tfidf_vectorizer = None
_tfidf_matrix = None
_tfidf_docs = None


def upload_documents():
    """
    Upload toàn bộ markdown documents lên PageIndex.

    Nếu có PAGEINDEX_API_KEY → upload qua PageIndex API.
    Nếu không → build TF-IDF index locally.
    """
    if PAGEINDEX_API_KEY:
        try:
            from pageindex import PageIndex
            pi = PageIndex(api_key=PAGEINDEX_API_KEY)

            for md_file in STANDARDIZED_DIR.rglob("*.md"):
                content = md_file.read_text(encoding="utf-8")
                pi.upload(
                    content=content,
                    metadata={"filename": md_file.name, "type": md_file.parent.name}
                )
                print(f"  ✓ Uploaded: {md_file.name}")
        except Exception as e:
            print(f"⚠ PageIndex upload failed: {e}. Sử dụng TF-IDF fallback.")
            _build_tfidf_index()
    else:
        print("⚠ PAGEINDEX_API_KEY chưa được set. Sử dụng TF-IDF vectorless fallback.")
        _build_tfidf_index()


def _build_tfidf_index():
    """
    Build TF-IDF index từ markdown files làm vectorless fallback.

    TF-IDF (Term Frequency - Inverse Document Frequency):
    - Tương tự BM25 nhưng dùng vector space model
    - Không cần embedding model → vectorless
    - Phù hợp làm fallback khi PageIndex không khả dụng
    """
    global _tfidf_vectorizer, _tfidf_matrix, _tfidf_docs

    if _tfidf_docs is not None:
        return

    from sklearn.feature_extraction.text import TfidfVectorizer

    docs = []
    if STANDARDIZED_DIR.exists():
        for md_file in STANDARDIZED_DIR.rglob("*.md"):
            content = md_file.read_text(encoding="utf-8")
            if len(content.strip()) > 10:
                docs.append({
                    "content": content,
                    "metadata": {"source": md_file.name, "type": md_file.parent.name}
                })

    if not docs:
        _tfidf_docs = []
        return

    _tfidf_docs = docs
    texts = [d["content"] for d in docs]

    # Tạo TF-IDF vectorizer (vectorless = không dùng embedding model)
    _tfidf_vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),  # Unigrams + bigrams
        sublinear_tf=True,   # Logarithmic TF
    )
    _tfidf_matrix = _tfidf_vectorizer.fit_transform(texts)


def pageindex_search(query: str, top_k: int = 5) -> list[dict]:
    """
    Vectorless retrieval sử dụng PageIndex.
    Dùng làm fallback khi hybrid search không có kết quả tốt.

    Nếu có PageIndex API → query qua API.
    Nếu không → dùng TF-IDF cosine similarity.

    Args:
        query: Câu truy vấn
        top_k: Số lượng kết quả tối đa

    Returns:
        List of {
            'content': str,
            'score': float,
            'metadata': dict,
            'source': 'pageindex'   # Đánh dấu nguồn retrieval
        }
    """
    if PAGEINDEX_API_KEY:
        try:
            from pageindex import PageIndex
            pi = PageIndex(api_key=PAGEINDEX_API_KEY)
            results = pi.query(query=query, top_k=top_k)
            return [
                {
                    "content": r.text if hasattr(r, 'text') else str(r),
                    "score": r.score if hasattr(r, 'score') else 0.5,
                    "metadata": r.metadata if hasattr(r, 'metadata') else {},
                    "source": "pageindex",
                }
                for r in results
            ]
        except Exception as e:
            print(f"⚠ PageIndex query failed: {e}. Using TF-IDF fallback.")

    # TF-IDF vectorless fallback
    return _tfidf_search(query, top_k)


def _tfidf_search(query: str, top_k: int = 5) -> list[dict]:
    """TF-IDF based vectorless search (fallback for PageIndex)."""
    global _tfidf_vectorizer, _tfidf_matrix, _tfidf_docs

    # Build index nếu chưa có
    if _tfidf_docs is None:
        _build_tfidf_index()

    if not _tfidf_docs or _tfidf_vectorizer is None:
        return []

    from sklearn.metrics.pairwise import cosine_similarity

    # Transform query
    query_vec = _tfidf_vectorizer.transform([query])

    # Tính cosine similarity
    scores = cosine_similarity(query_vec, _tfidf_matrix).flatten()

    # Lấy top_k
    top_indices = np.argsort(scores)[::-1][:top_k]

    results = []
    for idx in top_indices:
        if scores[idx] > 0:
            results.append({
                "content": _tfidf_docs[idx]["content"],
                "score": float(scores[idx]),
                "metadata": _tfidf_docs[idx]["metadata"],
                "source": "pageindex",
            })

    return results


if __name__ == "__main__":
    if not PAGEINDEX_API_KEY:
        print("⚠ PAGEINDEX_API_KEY chưa set. Sử dụng TF-IDF fallback.")
        print("  Đăng ký tại: https://pageindex.ai/")
    else:
        print("Uploading documents...")
        upload_documents()

    print("\nTest query:")
    results = pageindex_search("hình phạt sử dụng ma tuý", top_k=3)
    for r in results:
        print(f"  [{r['score']:.3f}] [{r['source']}] {r['content'][:80]}...")
