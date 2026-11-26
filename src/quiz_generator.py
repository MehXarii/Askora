import os
import json
import streamlit as st
from groq import Groq
from config import API_KEY, LLM_MODEL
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


def safe_json_parse(text: str):
    """Safely extract and parse JSON from text with markdown code blocks."""
    try:
        if "```json" in text:
            text = text.split("```json")[1].split("```")[0].strip()
        elif "```" in text:
            text = text.split("```")[1].split("```")[0].strip()
        return json.loads(text)
    except json.JSONDecodeError:
        return []


def _format_place(chunk: dict) -> str:
    source_name = chunk["source"].split("\\")[-1].split("/")[-1].lower()
    if chunk.get("label"):
        return chunk["label"]
    if source_name.endswith(".pptx"):
        return f"Slide {chunk.get('page', '?')}"
    if source_name.endswith(".docx"):
        return f"Section {chunk.get('page', '?')}"
    return f"Page {chunk.get('page', '?')}"


def _format_chunks_with_sources(chunks: list[dict]) -> str:
    parts = []
    for chunk in chunks:
        source_name = chunk["source"].split("\\")[-1].split("/")[-1]
        place = _format_place(chunk)
        parts.append(f"\n{chunk['text'].strip()}")
    return "\n\n---\n\n".join(parts)


def _handle_groq_error(e: Exception) -> dict:
    error_type = type(e).__name__
    err_str = str(e).lower()
    if "Connection" in error_type or "timeout" in err_str:
        return {
            "error": True,
            "message": "🌐 Connection Error: Unable to reach the AI service. Check your internet and try again."
        }
    elif "rate_limit" in err_str or "429" in err_str:
        return {
            "error": True,
            "message": "⏱️ Rate Limit: Too many requests. Please wait a moment and try again."
        }
    elif "authentication" in err_str or "401" in err_str or "invalid" in err_str or "groqerror" in error_type.lower():
        return {
            "error": True,
            "message": "🔑 Authentication Error: Invalid or missing API key. Check your configuration."
        }
    return {
        "error": True,
        "message": f"⚠️ Error: {str(e)[:80]}"
    }


def generate_mcqs(topic: str, index, chunks: list[dict], num_questions: int = 5) -> dict:
    relevant_chunks = search_index(topic, index, chunks, top_k=8)
    context = _format_chunks_with_sources(relevant_chunks)

    prompt = f"""You are an academic quiz generator. Based ONLY on the tagged course passages below, generate exactly {num_questions} multiple choice questions.

Context:
{context}

Include the exact source citation (file name + Page/Slide number) and a short supporting quote from the passage for every question.

Return ONLY a JSON array in this exact format, nothing else:
[
  {{
    "question": "Question text here?",
    "options": {{
      "A": "First option",
      "B": "Second option",
      "C": "Third option",
      "D": "Fourth option"
    }},
    "correct": "A",
    "explanation": "Clear explanation grounded in the selected lecture.",
    "source_ref": "Operating_Systems.pptx · Slide 18",
    "supporting_passage": "Exact short supporting quote from the lecture."
  }}
]"""

    try:
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[{"role": "user", "content": prompt}]
        )
        questions = safe_json_parse(response.choices[0].message.content.strip())

        if not questions or not isinstance(questions, list):
            return {
                "error": True,
                "message": "⚠️ Quiz Generation Failed: Could not parse the response. Please try again."
            }

        return {"error": False, "questions": questions}
    except Exception as e:
        return _handle_groq_error(e)


def generate_followup_mcq(original_question: str, index, chunks: list[dict]) -> dict:
    """Generate 1 fresh MCQ testing the same concept from the course material."""
    relevant_chunks = search_index(original_question, index, chunks, top_k=5)
    context = _format_chunks_with_sources(relevant_chunks)

    prompt = f"""Create ONE new multiple-choice practice question testing the same underlying concept as this question, grounded strictly in the course passages below. Do not repeat the exact wording.

Original Question: {original_question}

Course Context:
{context}

Return ONLY a valid JSON object in this exact format:
{{
  "question": "New practice question?",
  "options": {{
    "A": "Option A",
    "B": "Option B",
    "C": "Option C",
    "D": "Option D"
  }},
  "correct": "B",
  "explanation": "Source-linked explanation of the correct answer.",
  "source_ref": "File.pdf · Page 4",
  "supporting_passage": "Exact short supporting quote from the passage."
}}"""

    try:
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[{"role": "user", "content": prompt}]
        )
        data = safe_json_parse(response.choices[0].message.content.strip())

        if not data or not isinstance(data, dict) or "question" not in data:
            return {
                "error": True,
                "message": "⚠️ Could not generate another practice question. Try again."
            }

        return {"error": False, "followup": data}
    except Exception as e:
        return _handle_groq_error(e)


def generate_marks_based_questions(topic: str, index, chunks: list[dict], marks: int, num_questions: int = 3) -> dict:
    relevant_chunks = search_index(topic, index, chunks, top_k=10)
    context = _format_chunks_with_sources(relevant_chunks)

    if marks == 2:
        cognitive_focus = "Focus on precise definitions, core distinctions, or short factual recall (2-mark level)."
    elif marks == 5:
        cognitive_focus = "Focus on explaining a mechanism, comparing approaches, or applying a concept with an example (5-mark level)."
    else:
        cognitive_focus = "Focus on deep system design, multi-step analysis, trade-offs, and limitations (10-mark level)."

    prompt = f"""You are a university exam designer. Based ONLY on the tagged course passages below, generate exactly {num_questions} practice exam questions worth {marks} marks each.

Context:
{context}

Design instructions:
- {cognitive_focus}
- Provide concrete "answer_points" grounded in the passages.
- Provide a realistic "marking_breakdown" list where the mark allocations sum to exactly {marks} and fit the question naturally.
- Include the exact "source_ref" and "supporting_passage" from the context.

Return ONLY a JSON array in this exact format, nothing else:
[
  {{
    "question": "Exam question text here?",
    "marks": {marks},
    "answer_points": [
      "First key point from the lecture",
      "Second key point from the lecture"
    ],
    "marking_breakdown": [
      {{"criterion": "Define the concept", "marks": 1}},
      {{"criterion": "Explain the mechanism", "marks": 2}}
    ],
    "source_ref": "File.pdf · Page 4",
    "supporting_passage": "Exact short supporting quote from the passage."
  }}
]"""

    try:
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[{"role": "user", "content": prompt}]
        )
        questions = safe_json_parse(response.choices[0].message.content.strip())

        if not questions or not isinstance(questions, list):
            return {
                "error": True,
                "message": "⚠️ Exam Question Generation Failed: Could not parse the response. Please try again."
            }

        return {"error": False, "questions": questions}
    except Exception as e:
        return _handle_groq_error(e)