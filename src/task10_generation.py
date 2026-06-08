"""
Task 10 — Generation Có Citation.

Hướng dẫn:
    1. Chọn top_k, top_p phù hợp (giải thích lý do)
    2. Sắp xếp lại chunks sau reranking để tránh "lost in the middle"
    3. Inject context vào prompt
    4. Yêu cầu LLM trả lời có citation
    5. Nếu không đủ evidence → "I cannot verify this information"

Tham khảo:
    Liu et al. (2023), "Lost in the Middle: How Language Models Use Long Contexts"
"""

import os
from dotenv import load_dotenv

load_dotenv()

from .task9_retrieval_pipeline import retrieve


# =============================================================================
# CONFIGURATION — Giải thích lựa chọn
# =============================================================================

# top_k: Số chunks đưa vào context
# Chọn 5 vì: đủ evidence cho câu trả lời đầy đủ mà không quá dài
# gây lost in the middle effect. 5 chunks × ~500 chars = ~2500 chars context.
TOP_K = 5

# top_p (nucleus sampling): Xác suất tích luỹ cho token generation
# Chọn 0.9 vì: đủ diverse để tạo câu trả lời tự nhiên
# nhưng không quá random gây hallucination.
TOP_P = 0.9

# temperature: Độ ngẫu nhiên của output
# Chọn 0.3 vì: RAG cần factual, bám sát context.
# Temperature thấp → ít sáng tạo, ít hallucination.
TEMPERATURE = 0.3


# =============================================================================
# SYSTEM PROMPT
# =============================================================================

SYSTEM_PROMPT = """Answer the following question comprehensively in Vietnamese.
For every statement of fact or claim, immediately insert a citation in brackets
linking to the specific source (e.g., [Luật Phòng chống ma tuý 2021, Điều 3]
or [VnExpress, 2024]).

If the information is not explicitly stated in the provided context or knowledge
base, state 'Tôi không thể xác minh thông tin này từ nguồn hiện có' rather than
guessing.

Rules:
- Only use information from the provided context
- Every factual claim MUST have a citation
- If context is insufficient, say so clearly
- Structure your answer with clear paragraphs"""


# =============================================================================
# DOCUMENT REORDERING (tránh lost in the middle)
# =============================================================================

def reorder_for_llm(chunks: list[dict]) -> list[dict]:
    """
    Sắp xếp chunks để tránh "lost in the middle" effect.

    LLM nhớ tốt thông tin ở ĐẦU và CUỐI prompt, quên thông tin ở GIỮA.
    (Liu et al., 2023)

    Strategy: đặt chunks quan trọng nhất ở đầu và cuối, kém quan trọng ở giữa.

    Input order (by score):  [1, 2, 3, 4, 5]
    Output order:            [1, 3, 5, 4, 2]
    (best first, worst in middle, second-best last)

    Args:
        chunks: List sorted by score descending (from retrieval)

    Returns:
        List reordered để maximize LLM attention.
    """
    if len(chunks) <= 2:
        return list(chunks)

    # Tách thành 2 nhóm:
    # - Odd positions (0, 2, 4, ...): đặt ở đầu (giữ thứ tự)
    # - Even positions (1, 3, 5, ...): đặt ở cuối (đảo ngược)
    first_half = []   # Chunks ở vị trí lẻ (index 0, 2, 4...) → đầu context
    second_half = []  # Chunks ở vị trí chẵn (index 1, 3, 5...) → cuối context (đảo)

    for i, chunk in enumerate(chunks):
        if i % 2 == 0:
            first_half.append(chunk)
        else:
            second_half.append(chunk)

    # Đảo ngược second_half để chunk quan trọng thứ 2 ở cuối cùng
    second_half.reverse()

    return first_half + second_half


# =============================================================================
# CONTEXT FORMATTING
# =============================================================================

def format_context(chunks: list[dict]) -> str:
    """
    Format chunks thành context string cho prompt.
    Mỗi chunk có label source để LLM có thể cite.

    Args:
        chunks: List of {'content': str, 'metadata': dict, 'score': float}

    Returns:
        Formatted context string.
    """
    context_parts = []
    for i, chunk in enumerate(chunks, 1):
        source = chunk.get("metadata", {}).get("source", f"Source {i}")
        doc_type = chunk.get("metadata", {}).get("type", "unknown")
        score = chunk.get("score", 0)

        context_parts.append(
            f"[Document {i} | Source: {source} | Type: {doc_type} | Relevance: {score:.3f}]\n"
            f"{chunk['content']}\n"
        )

    return "\n---\n".join(context_parts)


# =============================================================================
# GENERATION
# =============================================================================

def _call_llm(system_prompt: str, user_message: str) -> str:
    """
    Gọi LLM để generate response.

    Thứ tự ưu tiên:
    1. OpenAI API (nếu có OPENAI_API_KEY)
    2. Google Gemini (nếu có GOOGLE_API_KEY)
    3. Template-based fallback (không cần API key)
    """
    # Try OpenAI
    openai_key = os.getenv("OPENAI_API_KEY", "")
    if openai_key:
        try:
            from openai import OpenAI
            client = OpenAI(api_key=openai_key)
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message},
                ],
                temperature=TEMPERATURE,
                top_p=TOP_P,
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"⚠ OpenAI API failed: {e}")

    # Try Google Gemini
    google_key = os.getenv("GOOGLE_API_KEY", "")
    if google_key:
        try:
            import google.generativeai as genai
            genai.configure(api_key=google_key)
            model = genai.GenerativeModel("gemini-1.5-flash")
            response = model.generate_content(
                f"{system_prompt}\n\n{user_message}",
                generation_config=genai.types.GenerationConfig(
                    temperature=TEMPERATURE,
                    top_p=TOP_P,
                ),
            )
            return response.text
        except Exception as e:
            print(f"⚠ Gemini API failed: {e}")

    # Template-based fallback (không cần API key)
    return _template_based_answer(user_message)


def _template_based_answer(user_message: str) -> str:
    """
    Tạo câu trả lời dựa trên template khi không có LLM API.
    Trích xuất thông tin từ context chunks.
    """
    # Tách context và question
    parts = user_message.split("Question:")
    if len(parts) < 2:
        return "Tôi không thể xác minh thông tin này từ nguồn hiện có."

    context = parts[0]
    question = parts[1].strip()

    # Trích xuất các document sources
    import re
    sources = re.findall(r'\[Document \d+ \| Source: ([^\]]+)\]', context)
    source_names = [s.split(" | ")[0] for s in sources]

    # Trích xuất nội dung từ context
    doc_contents = re.split(r'\[Document \d+', context)
    doc_contents = [d.strip() for d in doc_contents if d.strip()]

    # Tạo câu trả lời từ context
    answer_parts = []
    answer_parts.append(f"Dựa trên các tài liệu thu thập được, về câu hỏi \"{question}\":\n")

    for i, (content, source) in enumerate(zip(doc_contents[:3], source_names[:3])):
        # Lấy 2 câu đầu tiên của mỗi document
        sentences = content.split(". ")
        relevant_text = ". ".join(sentences[1:3]) if len(sentences) > 1 else sentences[0][:200]
        if relevant_text.strip():
            answer_parts.append(f"- {relevant_text.strip()} [{source}]")

    if not answer_parts or len(answer_parts) <= 1:
        return "Tôi không thể xác minh thông tin này từ nguồn hiện có."

    return "\n\n".join(answer_parts)


def generate_with_citation(query: str, top_k: int = TOP_K) -> dict:
    """
    End-to-end RAG generation có citation.

    Pipeline:
        1. Retrieve relevant chunks
        2. Reorder để tránh lost in the middle
        3. Format context với source labels
        4. Build prompt (system + context + query)
        5. Call LLM
        6. Return answer + sources

    Args:
        query: Câu hỏi của user
        top_k: Số chunks đưa vào context

    Returns:
        {
            'answer': str,           # Câu trả lời có citation
            'sources': list[dict],   # Các chunks đã dùng
            'retrieval_source': str  # 'hybrid' hoặc 'pageindex'
        }
    """
    # Step 1: Retrieve
    chunks = retrieve(query, top_k=top_k)

    if not chunks:
        return {
            "answer": "Tôi không thể xác minh thông tin này từ nguồn hiện có. "
                      "Không tìm thấy tài liệu liên quan trong cơ sở dữ liệu.",
            "sources": [],
            "retrieval_source": "none",
        }

    # Step 2: Reorder chunks để tránh lost in the middle
    reordered = reorder_for_llm(chunks)

    # Step 3: Format context với source labels
    context = format_context(reordered)

    # Step 4: Build prompt
    user_message = f"""Context:
{context}

---

Question: {query}"""

    # Step 5: Call LLM
    answer = _call_llm(SYSTEM_PROMPT, user_message)

    # Step 6: Return
    retrieval_source = chunks[0].get("source", "hybrid") if chunks else "none"

    return {
        "answer": answer,
        "sources": chunks,
        "retrieval_source": retrieval_source,
    }


if __name__ == "__main__":
    test_queries = [
        "Hình phạt cho tội tàng trữ trái phép chất ma tuý theo pháp luật Việt Nam?",
        "Những nghệ sĩ nào đã bị bắt vì liên quan tới ma tuý?",
        "Quy trình cai nghiện bắt buộc theo Luật Phòng chống ma tuý 2021?",
    ]

    for q in test_queries:
        print(f"\n{'='*70}")
        print(f"Q: {q}")
        print("=" * 70)
        result = generate_with_citation(q)
        print(f"\nA: {result['answer']}")
        print(f"\n[Sources: {len(result['sources'])} chunks | via {result['retrieval_source']}]")
