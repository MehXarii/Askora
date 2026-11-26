import os
import json
import streamlit as st
from groq import Groq
from config import API_KEY, LLM_MODEL, TOP_K_RESULTS
from src.embeddings import search_index


def get_groq_client():
    key = API_KEY
    if not key:
        try:
            if "API_KEY" in st.secrets:
                key = st.secrets["API_KEY"]
            elif "GROQ_API_KEY" in st.secrets:
                key = st.secrets["GROQ_API_KEY"]
        except Exception:
            pass
    if not key:
        key = os.getenv("API_KEY") or os.getenv("GROQ_API_KEY")
    return Groq(api_key=key)


client = get_groq_client()

INSUFFICIENT_MSG = (
    "I could not find enough supporting information in the selected material. "
    "Try selecting another file or rephrasing the question."
)


def describe_groq_error(e: Exception) -> str:
    """Return a clean, user-friendly error message for Groq API or network issues."""
    error_type = type(e).__name__
    err_str = str(e).lower()
    if "Connection" in error_type or "timeout" in err_str:
        return "🌐 Connection Error: Unable to reach the AI service. Check your internet connection and try again."
    if "rate_limit" in err_str or "429" in err_str:
        return "⏱️ Rate Limit: Too many requests. Please wait a moment and try again."
    if "authentication" in err_str or "401" in err_str or "invalid" in err_str or "groqerror" in error_type.lower():
        return "🔑 Authentication Error: Missing or invalid API key. Check your configuration."
    return f"⚠️ Error: {str(e)[:100]}"


def make_snippet(text: str, max_words: int = 35) -> str:
    """Create a concise excerpt from a passage."""
    cleaned = " ".join((text or "").split())
    words = cleaned.split()
    if len(words) <= max_words:
        return cleaned
    return " ".join(words[:max_words]) + "..."


def _format_place(chunk: dict) -> str:
    """Format location cleanly: Slide N for PPTX, Page N for PDF, Section for DOCX."""
    source_name = chunk["source"].split("\\")[-1].split("/")[-1].lower()
    if chunk.get("label"):
        return chunk["label"]
    if source_name.endswith(".pptx"):
        return f"Slide {chunk.get('page', '?')}"
    if source_name.endswith(".docx"):
        return f"Section {chunk.get('page', '?')}"
    return f"Page {chunk.get('page', '?')}"


def build_context(chunks: list[dict]) -> str:
    """Build plain formatted context from retrieved chunks."""
    context_parts = []
    for chunk in chunks:
        source = chunk["source"].split("\\")[-1].split("/")[-1]
        place = _format_place(chunk)
        context_parts.append(f"[Source: {source} · {place}]\n{chunk['text'].strip()}")
    return "\n\n---\n\n".join(context_parts)


def build_tagged_context(chunks: list[dict]) -> tuple[str, dict]:
    """Build numbered passage tags so the LLM can cite ONLY the chunks it actually used."""
    context_parts = []
    chunk_lookup = {}
    for idx, chunk in enumerate(chunks, start=1):
        tag_id = f"PASSAGE_{idx}"
        source = chunk["source"].split("\\")[-1].split("/")[-1]
        place = _format_place(chunk)
        chunk_lookup[tag_id] = {
            "source": source,
            "place": place,
            "passage": chunk["text"].strip(),
            "snippet": make_snippet(chunk["text"]),
            "score": round(float(chunk.get("score", 0.0)), 3),
        }
        context_parts.append(
            f"[{tag_id} | {source} · {place}]\n{chunk['text'].strip()}"
        )
    return "\n\n---\n\n".join(context_parts), chunk_lookup


def calculate_retrieval_relevance(chunks: list[dict]) -> dict:
    """Convert cosine similarity into an honest Retrieval Relevance indicator."""
    if not chunks:
        return {"label": "Low match", "percentage": 10, "color": "red", "raw_score": 0.0}

    top_score = max(chunk["score"] for chunk in chunks)
    avg_score = sum(chunk["score"] for chunk in chunks) / len(chunks)
    blended = (0.6 * top_score) + (0.4 * avg_score)
    percentage = max(10, min(98, int((blended / 0.65) * 100)))

    if percentage >= 60:
        label = "Strong match"
        color = "green"
    elif percentage >= 35:
        label = "Moderate match"
        color = "orange"
    else:
        label = "Weak match"
        color = "red"

    return {
        "label": label,
        "percentage": percentage,
        "color": color,
        "raw_score": round(float(top_score), 3),
    }


def build_chat_history_messages(chat_history: list[dict]) -> list[dict]:
    messages = []
    for chat in chat_history[-6:]:
        messages.append({"role": "user", "content": chat["question"]})
        messages.append({"role": "assistant", "content": chat["answer"]})
    return messages


def _parse_grounded_response(raw_text: str) -> dict:
    try:
        cleaned = raw_text.strip()
        if "```json" in cleaned:
            cleaned = cleaned.split("```json")[1].split("```")[0].strip()
        elif "```" in cleaned:
            cleaned = cleaned.split("```")[1].split("```")[0].strip()
        return json.loads(cleaned)
    except Exception:
        return {"supported": True, "answer": raw_text.strip(), "used_passages": []}


def answer_question(query: str, index, chunks: list[dict], chat_history: list[dict] = None) -> dict:
    retrieval_query = query
    if chat_history and len(query.split()) <= 8:
        last_turn = chat_history[-1]
        retrieval_query = f"{last_turn['question']} {query}"

    relevant_chunks = search_index(retrieval_query, index, chunks, top_k=TOP_K_RESULTS)
    relevance = calculate_retrieval_relevance(relevant_chunks)

    if not relevant_chunks or relevance["raw_score"] < 0.22:
        return {
            "error": False,
            "supported": False,
            "answer": INSUFFICIENT_MSG,
            "sources": [],
            "relevance": relevance,
        }

    context, chunk_lookup = build_tagged_context(relevant_chunks)

    system_prompt = f"""You are Askora, an evidence-grounded academic assistant.
Use the conversation history ONLY to resolve pronouns or follow-up references (such as "explain the second condition"), while using ONLY the tagged passages below as factual evidence.

Rules:
1. If the tagged passages do NOT contain enough information to answer the question, set "supported" to false, set "answer" to "{INSUFFICIENT_MSG}", and set "used_passages" to [].
2. Never use outside knowledge or guess missing facts.
3. In "used_passages", list ONLY the exact passage IDs (e.g., ["PASSAGE_1"]) that directly support your answer—do not list unused passages.

Return ONLY valid JSON in this exact format:
{{
  "supported": true,
  "answer": "Clear, well-structured academic answer grounded strictly in the passages.",
  "used_passages": ["PASSAGE_1"]
}}"""

    messages = [{"role": "system", "content": system_prompt}]
    if chat_history:
        messages.extend(build_chat_history_messages(chat_history))

    messages.append({
        "role": "user",
        "content": f"Tagged Course Passages:\n{context}\n\nStudent Question: {query}"
    })

    try:
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=messages
        )
    except Exception as e:
        return {
            "error": True,
            "message": describe_groq_error(e)
        }

    parsed = _parse_grounded_response(response.choices[0].message.content)
    supported = parsed.get("supported", True)
    answer_text = parsed.get("answer", "").strip() or INSUFFICIENT_MSG

    if not supported or INSUFFICIENT_MSG[:40].lower() in answer_text.lower():
        return {
            "error": False,
            "supported": False,
            "answer": INSUFFICIENT_MSG,
            "sources": [],
            "relevance": relevance,
        }

    supporting_sources = []
    seen = set()
    used_ids = parsed.get("used_passages") or []
    for pid in used_ids:
        item = chunk_lookup.get(pid)
        if item:
            dedup_key = f"{item['source']}-{item['place']}"
            if dedup_key not in seen:
                seen.add(dedup_key)
                supporting_sources.append(item)

    if not supporting_sources and "PASSAGE_1" in chunk_lookup:
        supporting_sources.append(chunk_lookup["PASSAGE_1"])

    return {
        "error": False,
        "supported": True,
        "answer": answer_text,
        "sources": supporting_sources,
        "relevance": relevance,
    }