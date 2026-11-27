import json
import re
from config import LLM_MODEL, TOP_K_RESULTS
from src.embeddings import search_index
from src.retriever import (
    get_groq_client,
    describe_groq_error,
    build_context,
    make_snippet,
)

client = get_groq_client()

MARK_BREAKDOWNS = {
    2: [
        ("Core concept / definition", 1),
        ("Key detail, example, or mechanism", 1),
    ],
    5: [
        ("Clear explanation of core concept", 2),
        ("Key mechanisms, conditions, or steps", 2),
        ("Relevant example or takeaway", 1),
    ],
    10: [
        ("Comprehensive definition and context", 2),
        ("Detailed explanation of mechanisms / components", 4),
        ("Comparison, trade-offs, or edge cases", 2),
        ("Concrete example or application", 2),
    ],
}


def _basename(path_str: str) -> str:
    return (path_str or "").split("\\")[-1].split("/")[-1]


def _filter_chunks_to_active(
    chunks: list[dict], active_files: list[str] | None = None
) -> list[dict]:
    """Keep ONLY chunks belonging to active_files when active_files is provided."""
    if not chunks:
        return []
    if active_files is not None:
        if not active_files:
            return []
        allowed = {_basename(f).lower() for f in active_files}
        return [
            c for c in chunks
            if _basename(c.get("source", "")).lower() in allowed
        ]
    return chunks


def _topic_keywords(topic: str) -> list[str]:
    cleaned = (topic or "").strip().lower()
    if not cleaned:
        return []
    words = re.findall(r"[a-z0-9\-]{2,}", cleaned)
    stopwords = {
        "the", "and", "for", "with", "from", "into", "about",
        "what", "how", "in", "of", "to", "on", "is", "are"
    }
    keywords = [w for w in words if w not in stopwords]
    return keywords or words


def _filter_chunks_by_topic(chunks: list[dict], topic: str) -> list[dict]:
    """Prefer chunks whose text actually mentions the topic keywords."""
    keywords = _topic_keywords(topic)
    if not keywords or not chunks:
        return chunks

    text_matched = []
    source_matched = []
    for ch in chunks:
        text_haystack = (ch.get("text") or "").lower()
        source_haystack = (ch.get("source") or "").lower()
        if any(kw in text_haystack for kw in keywords):
            text_matched.append(ch)
        elif any(kw in source_haystack for kw in keywords):
            source_matched.append(ch)

    if text_matched:
        return text_matched
    if source_matched:
        return source_matched
    return chunks


def _format_source_ref(chunk: dict) -> str:
    source = _basename(chunk.get("source", "Selected Material"))
    low = source.lower()
    if chunk.get("label"):
        place = str(chunk["label"])
    elif low.endswith(".pptx"):
        place = f"Slide {chunk.get('page', '?')}"
    elif low.endswith(".docx"):
        place = f"Section {chunk.get('page', '?')}"
    else:
        place = f"Page {chunk.get('page', '?')}"
    return f"{source} · {place}"


def _select_best_chunk(chunks: list[dict], query_texts: list[str]) -> dict | None:
    if not chunks:
        return None

    combined = " ".join(t for t in query_texts if t).lower()
    tokens = {w for w in re.findall(r"[a-z0-9]{2,}", combined)}
    if not tokens:
        return chunks[0]

    best_chunk = chunks[0]
    best_score = -1.0
    for idx, ch in enumerate(chunks):
        ch_text = (ch.get("text") or "").lower()
        overlap = sum(1 for tok in tokens if tok in ch_text)
        rank_bonus = max(0, len(chunks) - idx) * 0.05
        score = overlap + rank_bonus
        if score > best_score:
            best_score = score
            best_chunk = ch
    return best_chunk


def _extract_grounding_excerpt(chunk: dict, candidate_passage: str = "") -> str:
    chunk_text = " ".join((chunk.get("text") or "").split())
    if not chunk_text:
        return make_snippet(candidate_passage, max_words=32)

    cleaned_cand = " ".join((candidate_passage or "").split())
    if cleaned_cand and cleaned_cand.lower() in chunk_text.lower():
        return make_snippet(cleaned_cand, max_words=35)

    return make_snippet(chunk_text, max_words=32)


def _attach_verified_evidence(
    questions: list[dict], relevant_chunks: list[dict]
) -> list[dict]:
    if not relevant_chunks:
        return questions

    verified = []
    for q in questions:
        if not isinstance(q, dict):
            continue
        best_chunk = _select_best_chunk(
            relevant_chunks,
            [
                q.get("question", ""),
                q.get("explanation", ""),
                q.get("supporting_passage", ""),
            ],
        )
        if best_chunk:
            q["source_ref"] = _format_source_ref(best_chunk)
            q["supporting_passage"] = _extract_grounding_excerpt(
                best_chunk, q.get("supporting_passage", "")
            )
        verified.append(q)
    return verified


def _extract_list_from_parsed(parsed) -> list:
    if isinstance(parsed, list):
        return [item for item in parsed if isinstance(item, dict)]
    if isinstance(parsed, dict):
        if "question" in parsed and "options" in parsed:
            return [parsed]
        for val in parsed.values():
            if isinstance(val, list) and val and isinstance(val[0], dict):
                return val
    return []


def _parse_json_list(raw_text: str) -> list:
    cleaned = (raw_text or "").strip()
    if "```json" in cleaned:
        cleaned = cleaned.split("```json", 1)[1].split("```", 1)[0].strip()
    elif "```" in cleaned:
        cleaned = cleaned.split("```", 1)[1].split("```", 1)[0].strip()

    try:
        items = _extract_list_from_parsed(json.loads(cleaned))
        if items:
            return items
    except Exception:
        pass

    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        start = cleaned.find(open_ch)
        end = cleaned.rfind(close_ch)
        if start != -1 and end != -1 and end > start:
            try:
                items = _extract_list_from_parsed(json.loads(cleaned[start : end + 1]))
                if items:
                    return items
            except Exception:
                pass

    return []


def _call_llm_json(system_prompt: str, user_prompt: str) -> str:
    """Call Groq with JSON object enforcement, falling back cleanly if unsupported."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    try:
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=messages,
            response_format={"type": "json_object"},
        )
    except Exception:
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=messages,
        )
    return response.choices[0].message.content or ""


def _retrieve_topic_chunks(
    query: str,
    topic: str,
    index,
    chunks: list[dict],
    active_files: list[str] | None = None,
    top_k: int = TOP_K_RESULTS,
) -> list[dict]:
    active_chunks = _filter_chunks_to_active(chunks, active_files)
    if not active_chunks:
        return []

    # Always pass the same `chunks` list aligned with `index` to search_index(),
    # then filter the retrieved results down to active_files and topic keywords.
    search_k = min(len(chunks), max(top_k * 6, 25))
    try:
        raw_results = search_index(query, index, chunks, top_k=search_k)
    except Exception:
        raw_results = []

    filtered = _filter_chunks_to_active(raw_results, active_files)
    topic_filtered = _filter_chunks_by_topic(filtered, topic)
    if topic_filtered:
        return topic_filtered[:top_k]

    # Direct keyword scan over active_chunks in case FAISS top-k missed short acronyms (e.g. "DHCP")
    direct_topic_hits = _filter_chunks_by_topic(active_chunks, topic)
    if direct_topic_hits:
        return direct_topic_hits[:top_k]

    if filtered:
        return filtered[:top_k]
    return active_chunks[:top_k]


def generate_mcqs(
    topic: str,
    index,
    chunks: list[dict],
    num_questions: int = 5,
    difficulty: str = "Medium",
    active_files: list[str] | None = None,
) -> dict:
    """Generate multiple-choice questions strictly on the requested topic from active files."""
    relevant_chunks = _retrieve_topic_chunks(
        f"{topic} definition purpose working steps protocol examples",
        topic,
        index,
        chunks,
        active_files=active_files,
        top_k=max(TOP_K_RESULTS, 6),
    )
    if not relevant_chunks:
        return {
            "error": True,
            "message": "No course chunks match the currently selected files. Select or process your files first.",
        }

    context = build_context(relevant_chunks)
    topic_label = (topic or "").strip() or "Key topics in selected material"
    system_prompt = (
        "You are a strict academic quiz generator. Create multiple-choice questions ONLY about "
        f"the requested topic ('{topic_label}') using ONLY facts from the provided course passages. "
        "Do NOT use outside knowledge. Respond ONLY with a valid JSON object of the form: "
        '{"questions": [{"question": "...", "options": ["A. ...", "B. ...", "C. ...", "D. ..."], '
        '"answer": "A", "explanation": "...", "concept": "...", "source_ref": "...", "supporting_passage": "..."}]}'
    )
    user_prompt = (
        f"Requested Topic (STRICT): {topic_label}\n"
        f"Difficulty: {difficulty}\n"
        f"Number of Questions: {num_questions}\n\n"
        f"Course Material:\n{context}"
    )

    try:
        raw = _call_llm_json(system_prompt, user_prompt)
    except Exception as e:
        return {"error": True, "message": describe_groq_error(e)}

    questions = _parse_json_list(raw)
    questions = _attach_verified_evidence(questions, relevant_chunks)
    if not questions:
        return {
            "error": True,
            "message": f"Could not generate valid MCQs for '{topic_label}' from the selected material.",
        }

    return {"error": False, "questions": questions[:num_questions]}


def generate_followup_mcq(
    original_question: dict,
    user_choice: str,
    index,
    chunks: list[dict],
    active_files: list[str] | None = None,
) -> dict:
    """Generate a targeted remediation MCQ on the same concept from active files."""
    if isinstance(original_question, str):
        orig_dict = {"question": original_question, "concept": original_question}
    else:
        orig_dict = original_question or {}

    concept = (
        orig_dict.get("concept")
        or orig_dict.get("question")
        or "core concept"
    )
    relevant_chunks = _retrieve_topic_chunks(
        f"{concept} {orig_dict.get('question', '')} {orig_dict.get('supporting_passage', '')}",
        concept,
        index,
        chunks,
        active_files=active_files,
        top_k=max(TOP_K_RESULTS, 5),
    )
    if not relevant_chunks:
        return {
            "error": True,
            "message": "No active course material available for a follow-up question.",
        }

    context = build_context(relevant_chunks)
    system_prompt = (
        "You are an academic tutor creating ONE new follow-up multiple-choice question testing the "
        f"same concept ('{concept}') from a fresh angle, grounded strictly in the provided course passages. "
        "Respond ONLY with a valid JSON object of the form: "
        '{"questions": [{"question": "...", "options": ["A. ...", "B. ...", "C. ...", "D. ..."], '
        '"answer": "A", "explanation": "...", "concept": "...", "source_ref": "...", "supporting_passage": "..."}]}'
    )
    user_prompt = (
        f"Previous Question: {orig_dict.get('question', '')}\n"
        f"Correct Answer: {orig_dict.get('answer', '')}\n"
        f"Student Selected: {user_choice or 'None'}\n"
        f"Concept: {concept}\n\n"
        f"Course Material:\n{context}"
    )

    try:
        raw = _call_llm_json(system_prompt, user_prompt)
    except Exception as e:
        return {"error": True, "message": describe_groq_error(e)}

    items = _parse_json_list(raw)
    items = _attach_verified_evidence(items, relevant_chunks)
    if not items:
        return {
            "error": True,
            "message": "Could not generate a follow-up question right now.",
        }

    return {"error": False, "question": items[0], "followup": items[0]}


def generate_marks_based_questions(
    topic: str,
    marks: int,
    index,
    chunks: list[dict],
    num_questions: int = 2,
    active_files: list[str] | None = None,
) -> dict:
    """Generate 2-, 5-, or 10-mark questions strictly on the requested topic from active files."""
    marks = marks if marks in (2, 5, 10) else 5
    relevant_chunks = _retrieve_topic_chunks(
        f"{topic} explanation definition comparison steps example",
        topic,
        index,
        chunks,
        active_files=active_files,
        top_k=max(TOP_K_RESULTS, 6),
    )
    if not relevant_chunks:
        return {
            "error": True,
            "message": "No course chunks match the currently selected files. Select or process your files first.",
        }

    context = build_context(relevant_chunks)
    topic_label = (topic or "").strip() or "Key concepts in selected material"
    default_breakdown = [
        {"criterion": desc, "marks": pts} for desc, pts in MARK_BREAKDOWNS[marks]
    ]

    system_prompt = (
        f"You are an academic exam practice generator creating {marks}-mark questions ONLY about "
        f"'{topic_label}' using ONLY facts from the provided course passages. "
        "Respond ONLY with a valid JSON object of the form: "
        '{"questions": [{"question": "...", "marks": ' + str(marks) + ', "answer_points": ["..."], '
        '"marking_breakdown": [{"criterion": "...", "marks": 1}], "source_ref": "...", "supporting_passage": "..."}]}'
    )
    user_prompt = (
        f"Requested Topic (STRICT): {topic_label}\n"
        f"Marks per question: {marks}\n"
        f"Number of Questions: {num_questions}\n\n"
        f"Course Material:\n{context}"
    )

    try:
        raw = _call_llm_json(system_prompt, user_prompt)
    except Exception as e:
        return {"error": True, "message": describe_groq_error(e)}

    questions = _parse_json_list(raw)
    for q in questions:
        if isinstance(q, dict):
            q["marks"] = marks
            if not isinstance(q.get("answer_points"), list) or not q["answer_points"]:
                q["answer_points"] = ["Refer to the supporting passage for key points."]
            if not isinstance(q.get("marking_breakdown"), list) or not q["marking_breakdown"]:
                q["marking_breakdown"] = default_breakdown

    questions = _attach_verified_evidence(questions, relevant_chunks)
    if not questions:
        return {
            "error": True,
            "message": f"Could not generate structured practice questions for '{topic_label}'.",
        }

    return {"error": False, "questions": questions[:num_questions]}