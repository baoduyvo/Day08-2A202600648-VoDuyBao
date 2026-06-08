"""
Task 5 — Semantic Search Module.

Viết module tìm kiếm ngữ nghĩa (dense retrieval) trên vector store.

Cơ chế hoạt động:
    - Load chunks + embeddings từ vector_store.json (đã tạo ở Task 4)
    - Embed query bằng cùng model embedding
    - Tính cosine similarity giữa query embedding và tất cả chunk embeddings
    - Sort kết quả theo score giảm dần, trả về top_k

Yêu cầu:
    - Input: query string + top_k
    - Output: danh sách chunks có score, sorted descending
    - Phải tương thích với embedding model và vector store ở Task 4
"""

import json
import numpy as np
from pathlib import Path

# Đường dẫn vector store (tạo từ Task 4)
VECTOR_STORE_FILE = Path(__file__).parent.parent / "data" / "vector_store.json"

# Cache để không load lại mỗi lần query
_cached_chunks = None
_cached_embeddings = None


def _load_vector_store():
    """Load chunks và embeddings từ vector_store.json."""
    global _cached_chunks, _cached_embeddings

    if _cached_chunks is not None:
        return _cached_chunks, _cached_embeddings

    if not VECTOR_STORE_FILE.exists():
        print(f"⚠ Vector store chưa tồn tại: {VECTOR_STORE_FILE}")
        print("  Hãy chạy Task 4 trước: python -m src.task4_chunking_indexing")
        return [], np.array([])

    with open(VECTOR_STORE_FILE, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    # Tách embeddings thành numpy array để tính toán nhanh
    embeddings = np.array([c["embedding"] for c in chunks])
    _cached_chunks = chunks
    _cached_embeddings = embeddings

    return chunks, embeddings


def _cosine_similarity(query_vec: np.ndarray, doc_vecs: np.ndarray) -> np.ndarray:
    """
    Tính cosine similarity giữa 1 query vector và nhiều document vectors.

    cosine_sim(a, b) = (a · b) / (||a|| * ||b||)

    Args:
        query_vec: (dim,) — embedding của query
        doc_vecs: (n_docs, dim) — embeddings của tất cả chunks

    Returns:
        (n_docs,) — cosine similarity scores
    """
    # Normalize query
    query_norm = np.linalg.norm(query_vec)
    if query_norm == 0:
        return np.zeros(len(doc_vecs))
    query_normalized = query_vec / query_norm

    # Normalize documents
    doc_norms = np.linalg.norm(doc_vecs, axis=1, keepdims=True)
    doc_norms = np.where(doc_norms == 0, 1, doc_norms)  # Avoid division by zero
    doc_normalized = doc_vecs / doc_norms

    # Dot product = cosine similarity (vì đã normalize)
    similarities = doc_normalized @ query_normalized

    return similarities


def semantic_search(query: str, top_k: int = 10) -> list[dict]:
    """
    Tìm kiếm ngữ nghĩa sử dụng vector similarity.

    Args:
        query: Câu truy vấn
        top_k: Số lượng kết quả tối đa

    Returns:
        List of {
            'content': str,      # Nội dung chunk
            'score': float,      # Cosine similarity score
            'metadata': dict     # source, doc_type, chunk_index
        }
        Sorted by score descending.
    """
    # Bước 1: Load vector store
    chunks, embeddings = _load_vector_store()
    if not chunks:
        return []

    # Bước 2: Embed query bằng cùng model ở Task 4
    from .task4_chunking_indexing import get_embedding_model
    model = get_embedding_model()
    query_embedding = model.encode(query)

    # Bước 3: Tính cosine similarity
    scores = _cosine_similarity(query_embedding, embeddings)

    # Bước 4: Lấy top_k indices (sorted descending)
    top_indices = np.argsort(scores)[::-1][:top_k]

    # Bước 5: Build kết quả
    results = []
    for idx in top_indices:
        results.append({
            "content": chunks[idx]["content"],
            "score": float(scores[idx]),
            "metadata": chunks[idx].get("metadata", {})
        })

    return results


if __name__ == "__main__":
    # Test
    test_queries = [
        "hình phạt cho tội tàng trữ ma tuý",
        "nghệ sĩ bị bắt vì ma tuý",
        "luật phòng chống ma tuý 2021",
    ]
    for q in test_queries:
        print(f"\nQuery: {q}")
        print("-" * 50)
        results = semantic_search(q, top_k=3)
        for i, r in enumerate(results, 1):
            print(f"  {i}. [{r['score']:.3f}] {r['content'][:80]}...")
