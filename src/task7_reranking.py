"""
Task 7 — Reranking Module.

Implement 3 phương pháp reranking:
    1. RRF (Reciprocal Rank Fusion): gộp kết quả từ nhiều ranker
    2. MMR (Maximal Marginal Relevance): chọn diverse results
    3. Cross-encoder: dùng Jina API hoặc fallback sang RRF

RRF (Cormack et al., 2009):
    - Gộp nhiều ranked lists thành 1 list duy nhất
    - Score: RRF(d) = Σ 1 / (k + rank_r(d))
    - k=60 (smoothing constant)

MMR (Carbonell & Goldstein, 1998):
    - Chọn candidates vừa relevant vừa diverse
    - MMR = λ * sim(query, doc) - (1-λ) * max(sim(doc, selected_docs))
    - λ=0.7 (ưu tiên relevance hơn diversity)
"""

import os
import numpy as np
from typing import Optional
from dotenv import load_dotenv

load_dotenv()

JINA_API_KEY = os.getenv("JINA_API_KEY", "")


def _cosine_similarity_pair(vec_a: list, vec_b: list) -> float:
    """Tính cosine similarity giữa 2 vectors."""
    a = np.array(vec_a)
    b = np.array(vec_b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def rerank_cross_encoder(
    query: str, candidates: list[dict], top_k: int = 5
) -> list[dict]:
    """
    Rerank candidates sử dụng cross-encoder model.

    Nếu có JINA_API_KEY → dùng Jina Reranker API (multilingual, tốt cho tiếng Việt).
    Nếu không → fallback sang RRF với score-based sorting.

    Args:
        query: Câu truy vấn
        candidates: List of {'content': str, 'score': float, 'metadata': dict}
        top_k: Số lượng kết quả sau rerank

    Returns:
        List of top_k candidates, re-scored và sorted by rerank_score descending.
    """
    if JINA_API_KEY:
        # Dùng Jina Reranker API
        try:
            import requests
            response = requests.post(
                "https://api.jina.ai/v1/rerank",
                headers={
                    "Authorization": f"Bearer {JINA_API_KEY}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": "jina-reranker-v2-base-multilingual",
                    "query": query,
                    "documents": [c["content"] for c in candidates],
                    "top_n": top_k,
                },
                timeout=30,
            )
            if response.status_code == 200:
                reranked = response.json()["results"]
                return [
                    {**candidates[r["index"]], "score": r["relevance_score"]}
                    for r in reranked
                ]
        except Exception as e:
            print(f"⚠ Jina reranker failed: {e}. Falling back to score-based sort.")

    # Fallback: sắp xếp lại theo score hiện có + keyword relevance boost
    scored = []
    query_terms = set(query.lower().split())
    for c in candidates:
        base_score = c.get("score", 0)
        # Boost score nếu content chứa nhiều query terms
        content_lower = c["content"].lower()
        match_count = sum(1 for term in query_terms if term in content_lower)
        keyword_boost = match_count / max(len(query_terms), 1) * 0.3
        final_score = base_score + keyword_boost
        scored.append({**c, "score": final_score})

    # Sort descending
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:top_k]


def rerank_mmr(
    query_embedding: list[float],
    candidates: list[dict],
    top_k: int = 5,
    lambda_param: float = 0.7,
) -> list[dict]:
    """
    Maximal Marginal Relevance — chọn candidates vừa relevant vừa diverse.

    MMR = λ * sim(query, doc) - (1-λ) * max(sim(doc, selected_docs))

    Giải thích tham số:
        - λ=0.7: ưu tiên relevance (70%) hơn diversity (30%)
        - λ=1.0: chỉ relevance, giống top-k thông thường
        - λ=0.0: chỉ diversity, chọn documents khác nhau nhất

    Args:
        query_embedding: Vector embedding của query
        candidates: List of {'content': str, 'score': float, 'embedding': list, 'metadata': dict}
        top_k: Số lượng kết quả
        lambda_param: Trade-off giữa relevance và diversity

    Returns:
        List of top_k candidates selected by MMR.
    """
    if not candidates:
        return []

    selected_indices = []
    remaining = list(range(len(candidates)))

    for _ in range(min(top_k, len(candidates))):
        best_idx = None
        best_score = float("-inf")

        for idx in remaining:
            # Relevance to query
            cand_emb = candidates[idx].get("embedding")
            if cand_emb:
                relevance = _cosine_similarity_pair(query_embedding, cand_emb)
            else:
                # Nếu không có embedding, dùng score hiện có
                relevance = candidates[idx].get("score", 0)

            # Max similarity to already selected documents
            max_sim_to_selected = 0.0
            for sel_idx in selected_indices:
                sel_emb = candidates[sel_idx].get("embedding")
                cand_emb_curr = candidates[idx].get("embedding")
                if sel_emb and cand_emb_curr:
                    sim = _cosine_similarity_pair(cand_emb_curr, sel_emb)
                    max_sim_to_selected = max(max_sim_to_selected, sim)

            # MMR score
            mmr_score = lambda_param * relevance - (1 - lambda_param) * max_sim_to_selected

            if mmr_score > best_score:
                best_score = mmr_score
                best_idx = idx

        if best_idx is not None:
            selected_indices.append(best_idx)
            remaining.remove(best_idx)

    results = []
    for idx in selected_indices:
        item = {k: v for k, v in candidates[idx].items() if k != "embedding"}
        results.append(item)
    return results


def rerank_rrf(
    ranked_lists: list[list[dict]], top_k: int = 5, k: int = 60
) -> list[dict]:
    """
    Reciprocal Rank Fusion — gộp kết quả từ nhiều ranker.

    RRF(d) = Σ 1 / (k + rank_r(d))

    Giải thích:
        - Mỗi ranker cho 1 ranked list
        - Document ở vị trí rank r nhận score = 1/(k + r)
        - Gộp scores từ tất cả rankers
        - k=60 (từ paper Cormack et al. 2009) giúp smooth ranking

    Args:
        ranked_lists: List of ranked result lists (mỗi list từ 1 ranker)
        top_k: Số lượng kết quả cuối cùng
        k: Smoothing constant (default=60)

    Returns:
        List of top_k candidates sorted by RRF score descending.
    """
    rrf_scores = {}    # content hash → RRF score
    content_map = {}   # content hash → full dict

    for ranked_list in ranked_lists:
        for rank, item in enumerate(ranked_list, 1):
            # Dùng content làm key (unique identifier)
            key = item["content"][:200]  # Truncate để tránh key quá dài
            rrf_scores[key] = rrf_scores.get(key, 0) + 1.0 / (k + rank)

            # Lưu item đầy đủ (ưu tiên item có metadata nhiều hơn)
            if key not in content_map or len(str(item.get("metadata", {}))) > len(str(content_map[key].get("metadata", {}))):
                content_map[key] = item

    # Sort by RRF score descending
    sorted_items = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)

    results = []
    for content_key, rrf_score in sorted_items[:top_k]:
        item = content_map[content_key].copy()
        item["score"] = rrf_score
        # Remove embedding to reduce output size
        item.pop("embedding", None)
        results.append(item)

    return results


# =============================================================================
# Main rerank interface
# =============================================================================

def rerank(
    query: str,
    candidates: list[dict],
    top_k: int = 5,
    method: str = "cross_encoder",  # "cross_encoder" | "mmr" | "rrf"
) -> list[dict]:
    """
    Unified reranking interface.

    Args:
        query: Câu truy vấn
        candidates: Danh sách candidates từ retrieval
        top_k: Số lượng kết quả sau rerank
        method: Phương pháp reranking

    Returns:
        List of top_k reranked candidates.
    """
    if not candidates:
        return []

    if method == "cross_encoder":
        return rerank_cross_encoder(query, candidates, top_k)
    elif method == "mmr":
        # MMR cần query_embedding — embed query trước
        try:
            from .task4_chunking_indexing import get_embedding_model
            model = get_embedding_model()
            query_embedding = model.encode(query).tolist()
            return rerank_mmr(query_embedding, candidates, top_k)
        except Exception:
            # Fallback nếu không embed được
            return rerank_cross_encoder(query, candidates, top_k)
    elif method == "rrf":
        # RRF cần nhiều ranked lists — wrap thành single list
        return rerank_rrf([candidates], top_k)
    else:
        raise ValueError(f"Unknown rerank method: {method}")


if __name__ == "__main__":
    # Test with dummy data
    dummy_candidates = [
        {"content": "Điều 248: Tội tàng trữ trái phép chất ma tuý", "score": 0.8, "metadata": {}},
        {"content": "Nghệ sĩ X bị bắt vì sử dụng ma tuý", "score": 0.7, "metadata": {}},
        {"content": "Hình phạt tù từ 2-7 năm cho tội tàng trữ", "score": 0.6, "metadata": {}},
        {"content": "Python programming tutorial", "score": 0.4, "metadata": {}},
    ]

    print("=== Cross-encoder rerank ===")
    results = rerank("hình phạt tàng trữ ma tuý", dummy_candidates, top_k=2)
    for r in results:
        print(f"  [{r['score']:.3f}] {r['content']}")

    print("\n=== RRF rerank ===")
    list1 = dummy_candidates[:3]
    list2 = list(reversed(dummy_candidates[:3]))
    results = rerank_rrf([list1, list2], top_k=2)
    for r in results:
        print(f"  [{r['score']:.4f}] {r['content']}")
