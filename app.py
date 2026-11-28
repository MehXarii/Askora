import inspect
import os
import shutil
import base64
import streamlit as st
import streamlit.components.v1 as components
from config import UPLOAD_DIR, FAISS_INDEX_PATH, LLM_MODEL, CHUNK_SIZE, CHUNK_OVERLAP, TOP_K_RESULTS
from src.pdf_processor import process_file
from src.embeddings import build_faiss_index, load_faiss_index, index_exists
from src.retriever import answer_question
from src.quiz_generator import (
    generate_mcqs,
    generate_marks_based_questions,
    generate_followup_mcq,
)
from src.summarizer import summarize_topic, SUMMARY_MODES
from src.revision import generate_flashcards, generate_revision_sheet

# Custom geometric "A" logo for ASKORA
RAW_SVG = """<svg viewBox="0 0 100 100" xmlns="http://www.w3.org/2000/svg">
  <rect width="100" height="100" fill="#1E3A8A" rx="22"/>
  <g fill="#FFFFFF">
    <path d="M50,16 C47.5,16 45.2,17.4 44.1,19.6 L18.6,65.6 C17.1,68.3 19.1,71.6 22.2,71.6 L34.5,71.6 C37.8,71.6 39.7,68.9 40.5,66.1 L46.2,46.5 C46.8,44.2 49.5,43.2 51.5,44.7 C54.3,46.7 54.8,50.7 52.6,53.3 L42.8,64.8 C40.8,67.2 42.5,70.8 45.6,70.8 L77.8,70.8 C80.9,70.8 82.9,67.5 81.4,64.8 L55.9,19.6 C54.8,17.4 52.5,16 50,16 Z M50,30 L66,60 L54,60 C51.5,60 49.5,58 49.5,55.5 C49.5,54.2 50.1,53.1 51,52.3 L44,40 Z"/>
  </g>
</svg>"""

B64_SVG = base64.b64encode(RAW_SVG.encode("utf-8")).decode("utf-8")
SVG_DATA_URI = f"data:image/svg+xml;base64,{B64_SVG}"

# MUST BE THE FIRST STREAMLIT COMMAND:
st.set_page_config(
    page_title="Askora",
    page_icon=SVG_DATA_URI,
    layout="wide",
    initial_sidebar_state="expanded"
)


def _basename(path_str: str) -> str:
    return (path_str or "").replace("\\", "/").split("/")[-1].strip()


def _clean_source_name(raw_source: str, fallback: str = "Document") -> str:
    """Return a clean file name without directory prefixes or slashes."""
    if not raw_source:
        return fallback
    cleaned = _basename(str(raw_source))
    return cleaned or fallback


def _normalize_chunks_source(chunks: list[dict], forced_name: str | None = None) -> list[dict]:
    """Ensure every chunk stores a clean file name in chunk['source']."""
    for ch in chunks or []:
        if isinstance(ch, dict):
            base = forced_name if forced_name else ch.get("source", "")
            ch["source"] = _clean_source_name(base)
    return chunks


def _normalize_mcq_options(raw_options) -> dict[str, str]:
    """Normalize MCQ options whether returned as a dict or a list of strings."""
    if isinstance(raw_options, dict):
        return {str(k).strip().upper(): str(v).strip() for k, v in raw_options.items()}

    normalized: dict[str, str] = {}
    letters = ["A", "B", "C", "D", "E", "F"]
    if isinstance(raw_options, list):
        for idx, item in enumerate(raw_options):
            s = str(item).strip()
            if len(s) >= 2 and s[0].upper() in letters and s[1] in (".", ")", ":"):
                key = s[0].upper()
                val = s[2:].strip()
            else:
                key = letters[idx] if idx < len(letters) else str(idx + 1)
                val = s
            normalized[key] = val
    return normalized


def _extract_correct_letter(q: dict, opts: dict[str, str]) -> str:
    """Extract normalized answer letter (e.g., 'A'..'D') across possible generator keys."""
    for key in ("correct", "answer", "correct_answer", "correct_option"):
        val = q.get(key)
        if val is None:
            continue
        s = str(val).strip()
        if not s:
            continue
        first = s[0].upper()
        if first in opts and (len(s) == 1 or s[1] in (".", ")", ":", " ", "-")):
            return first
        for letter, text in opts.items():
            if s.lower() == text.lower() or s.lower() == f"{letter.lower()}. {text.lower()}":
                return letter
        if first.isalpha():
            return first
    return ""


def _call_marks_generator(
    topic: str,
    index,
    chunks: list[dict],
    marks: int,
    num_questions: int,
    active_files: list[str],
):
    """Call generate_marks_based_questions safely across different signature layouts."""
    sig = inspect.signature(generate_marks_based_questions)
    params = sig.parameters
    accepts_kwargs = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )

    extra_kwargs = {}
    for name, val in (
        ("num_questions", num_questions),
        ("num_q", num_questions),
        ("count", num_questions),
        ("n", num_questions),
    ):
        if name in params or accepts_kwargs:
            extra_kwargs[name] = val
            break

    if "active_files" in params or accepts_kwargs:
        extra_kwargs["active_files"] = active_files

    attempts = [
        ((topic, marks, index, chunks), extra_kwargs),
        ((topic, index, chunks, marks), extra_kwargs),
        ((topic, index, marks, chunks), extra_kwargs),
        ((topic, marks, index, chunks), {}),
        ((topic, index, chunks, marks), {}),
        ((topic, index, marks, chunks), {}),
    ]

    last_err = None
    for pos_args, kw_args in attempts:
        try:
            return generate_marks_based_questions(*pos_args, **kw_args)
        except TypeError as exc:
            last_err = exc

    raise last_err


def _call_followup_generator(
    original_question: dict,
    user_choice: str,
    index,
    chunks: list[dict],
    active_files: list[str],
):
    """Call generate_followup_mcq matching (original_question, user_choice, index, chunks)."""
    sig = inspect.signature(generate_followup_mcq)
    params = sig.parameters
    accepts_kwargs = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )

    kwargs = {}
    if "active_files" in params or accepts_kwargs:
        kwargs["active_files"] = active_files

    attempts = [
        ((original_question, user_choice, index, chunks), kwargs),
        ((original_question, user_choice, index, chunks), {}),
        ((original_question, index, chunks), kwargs),
        ((original_question, index, chunks), {}),
    ]

    last_err = None
    for pos_args, kw_args in attempts:
        try:
            return generate_followup_mcq(*pos_args, **kw_args)
        except TypeError as exc:
            last_err = exc

    raise last_err


def load_css(file_name):
    if os.path.exists(file_name):
        with open(file_name, encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


load_css("src/style.css")

# Keep fixed chat bar aligned with sidebar & visible ONLY when the "Ask" tab is selected
components.html(
    """
    <script>
    (function() {
        const parentDoc = window.parent.document;
        function syncAskChatBar() {
            const sidebar = parentDoc.querySelector('[data-testid="stSidebar"]');
            const isExpanded = sidebar && sidebar.getAttribute('aria-expanded') === 'true' && sidebar.offsetWidth > 0;
            const offset = isExpanded ? sidebar.offsetWidth : 0;
            parentDoc.documentElement.style.setProperty('--sidebar-offset', offset + 'px');

            const tabs = Array.from(parentDoc.querySelectorAll('[data-baseweb="tab"]'));
            const askTab = tabs.find(t => t.textContent && t.textContent.trim() === 'Ask');
            const isAskActive = askTab ? askTab.getAttribute('aria-selected') === 'true' : true;

            const chatInputs = parentDoc.querySelectorAll('[data-testid="stChatInput"]');
            chatInputs.forEach(el => {
                el.style.display = isAskActive ? 'block' : 'none';
            });
        }

        syncAskChatBar();
        const observer = new MutationObserver(syncAskChatBar);
        observer.observe(parentDoc.body, { attributes: true, childList: true, subtree: true });
        window.parent.addEventListener('resize', syncAskChatBar);
    })();
    </script>
    """,
    height=0,
)

SAMPLE_DIR = "samples"
SAMPLE_FILES = []
if os.path.isdir(SAMPLE_DIR):
    SAMPLE_FILES = [
        name for name in sorted(os.listdir(SAMPLE_DIR))
        if name.lower().endswith((".pdf", ".docx", ".pptx"))
    ]

# ─── Session State Initialization ────────────────────────────
defaults = {
    "index": None,
    "chunks": None,
    "all_files": [],
    "active_files": [],
    "chat_history": [],
    "last_quiz": None,
    "quiz_submitted": False,
    "followup_cache": {},
    "last_summary": None,
    "cards": [],
    "cards_original": [],
    "card_i": 0,
    "show_back": False,
    "got_it": 0,
    "revision_sheet": None,
    "revise_sources": [],
    "confirm_reset": False,
    "is_busy": False,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# Recover active file list if index already exists on disk
if st.session_state.index is None and index_exists(FAISS_INDEX_PATH):
    idx, chks = load_faiss_index(FAISS_INDEX_PATH)
    chks = _normalize_chunks_source(chks)
    st.session_state.index = idx
    st.session_state.chunks = chks
    recovered = sorted({c["source"] for c in chks})
    st.session_state.all_files = recovered
    st.session_state.active_files = list(recovered)


def get_active_chunks() -> list[dict]:
    """Return ONLY chunks belonging to currently selected active_files."""
    chunks = st.session_state.chunks or []
    active = st.session_state.active_files or []
    if not chunks or not active:
        return []
    allowed = {_clean_source_name(f).lower() for f in active}
    return [
        c for c in chunks
        if _clean_source_name(c.get("source", "")).lower() in allowed
    ]


# ─── Header & Workflow Progression ───────────────────────────
st.markdown(
    f"""
    <div style="display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:12px; padding-bottom:6px;">
        <div style="display:flex; align-items:center; gap:14px;">
            <img src="{SVG_DATA_URI}" width="44" style="border-radius:8px;"/>
            <div>
                <div style="font-size:1.75rem; font-weight:800; letter-spacing:-0.03em; color:#1E3A8A; line-height:1.1;">ASKORA</div>
                <div style="font-size:0.82rem; color:#64748B; font-weight:500; margin-top:2px;">Evidence-Grounded Study & Exam Assistant</div>
            </div>
        </div>
        <div style="background:#EFF6FF; border:1px solid #DBEAFE; border-radius:8px; padding:6px 14px; font-size:0.8rem; font-weight:600; color:#1E3A8A;">
            1. Upload &nbsp;→&nbsp; 2. Ask &nbsp;→&nbsp; 3. Practise &nbsp;→&nbsp; 4. Revise
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

st.divider()


# ─── Rendering Helpers ───────────────────────────────────────
def render_retrieval_relevance(rel: dict):
    """Display honest Retrieval Relevance indicator with explicit explanatory caption."""
    color_map = {"green": "#22C55E", "orange": "#F59E0B", "red": "#EF4444"}
    bar_color = color_map.get(rel.get("color", "orange"), "#F59E0B")
    pct = rel.get("percentage", 0)
    label = rel.get("label", "Moderate match")

    st.markdown(
        f"""
        <div style="margin-bottom:4px;">
            <span style="font-size:0.76rem; color:{bar_color}; font-weight:700; letter-spacing:0.03em;">
                RETRIEVAL RELEVANCE: {label.upper()} ({pct}%)
            </span>
        </div>
        <div style="background:#E2E8F0; border-radius:99px; height:5px; width:100%; margin-bottom:4px;">
            <div style="background:{bar_color}; width:{pct}%; height:100%; border-radius:99px;"></div>
        </div>
        """,
        unsafe_allow_html=True
    )
    st.caption(
        "This indicates how closely the retrieved text matches your question. "
        "It is not a probability that the answer is correct."
    )


def render_supporting_evidence(sources: list):
    """Show exact supporting evidence (file, page/slide, quote) with expandable full passage."""
    if not sources:
        return

    st.markdown("**Supporting evidence**")
    for idx, src in enumerate(sources, start=1):
        filename = _clean_source_name(
            src.get("source") or src.get("filename") or src.get("file_name"),
            fallback="Document"
        )
        place = src.get("place") or src.get("label") or f"Page {src.get('page', '?')}"
        full_passage = src.get("passage") or src.get("snippet", "")
        words = full_passage.split()
        short_quote = " ".join(words[:32]) + ("..." if len(words) > 32 else "")

        st.markdown(
            f"""
            <div style="background:#F8FAFC; border-left:3px solid #2563EB; padding:10px 14px; border-radius:0 6px 6px 0; margin-bottom:6px;">
                <div style="font-size:0.82rem; font-weight:700; color:#1E3A8A; margin-bottom:4px;">
                    {filename} &nbsp;·&nbsp; {place}
                </div>
                <div style="font-size:0.86rem; color:#334155; font-style:italic;">
                    “{short_quote}”
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )
        with st.expander(f"Expand supporting passage ({filename} · {place})"):
            st.write(full_passage)


def render_revise_sources(sources: list):
    if not sources:
        return
    with st.expander(f"Supporting source passages ({len(sources)})"):
        for src in sources:
            if isinstance(src, dict):
                name = _clean_source_name(
                    src.get("source") or src.get("filename") or src.get("file_name"),
                    fallback="Document"
                )
                low = name.lower()
                if src.get("label"):
                    place = src["label"]
                elif low.endswith(".pptx"):
                    place = f"Slide {src.get('page', '?')}"
                elif low.endswith(".docx"):
                    place = f"Section {src.get('page', '?')}"
                else:
                    place = f"Page {src.get('page', '?')}"

                st.markdown(f"**{name} — {place}**")
                st.caption(f'“{src.get("snippet", "")}”')
                st.divider()


def quiz_to_markdown(q_data: dict) -> str:
    lines = [f"# {q_data.get('type', 'Quiz')} - {q_data.get('topic', '')}", ""]
    for i, q in enumerate(q_data.get("questions", []), start=1):
        if q_data.get("type") == "MCQs":
            lines.append(f"**Q{i}. {q.get('question', '')}**")
            opts = _normalize_mcq_options(q.get("options"))
            correct_letter = _extract_correct_letter(q, opts)
            for opt, text in opts.items():
                lines.append(f"- {opt}. {text}")
            lines.append(f"Answer: {correct_letter}")
            if q.get("explanation"):
                lines.append(f"Explanation: {q['explanation']}")
            if q.get("source_ref"):
                lines.append(f"Source: {q['source_ref']}")
        else:
            lines.append(f"**Q{i}. {q.get('question', '')}** ({q.get('marks', '')} marks)")
            lines.append("Suggested answer points:")
            for pt in q.get("answer_points", []):
                lines.append(f"- {pt}")
            if q.get("marking_breakdown"):
                lines.append("Proposed marking breakdown (Practice rubric—not an official marking scheme):")
                for row in q["marking_breakdown"]:
                    lines.append(f"- {row.get('criterion', '')}: {row.get('marks', '')} mark(s)")
            if q.get("source_ref"):
                lines.append(f"Source: {q['source_ref']}")
        lines.append("")
    return "\n".join(lines)


def execute_reset():
    try:
        if os.path.exists(UPLOAD_DIR):
            shutil.rmtree(UPLOAD_DIR)
        if os.path.exists(FAISS_INDEX_PATH):
            shutil.rmtree(FAISS_INDEX_PATH)
        for k, v in defaults.items():
            st.session_state[k] = [] if isinstance(v, list) else ({} if isinstance(v, dict) else v)
    except Exception as e:
        st.error(f"Reset failed: {str(e)}")


def load_sample_pack():
    with st.status("Preparing sample course pack...", expanded=True) as status:
        try:
            st.write("Step 1/2: Extracting text from sample documents...")
            all_chunks = []
            for name in SAMPLE_FILES:
                clean_name = _clean_source_name(name)
                file_chunks = process_file(os.path.join(SAMPLE_DIR, clean_name))
                all_chunks.extend(_normalize_chunks_source(file_chunks, forced_name=clean_name))
            if not all_chunks:
                status.update(label="Extraction failed", state="error")
                st.error("No text could be extracted from the sample files.")
                return

            st.write(f"Step 2/2: Building FAISS vector index ({len(all_chunks)} passages)...")
            build_faiss_index(all_chunks)
            index, chunks = load_faiss_index(FAISS_INDEX_PATH)
            chunks = _normalize_chunks_source(chunks)
            st.session_state.index = index
            st.session_state.chunks = chunks
            st.session_state.all_files = [_clean_source_name(n) for n in SAMPLE_FILES]
            st.session_state.active_files = list(st.session_state.all_files)
            st.session_state.last_quiz = None
            st.session_state.quiz_submitted = False
            st.session_state.followup_cache = {}
            status.update(label="Document ready", state="complete", expanded=False)
        except Exception as e:
            status.update(label="Setup failed", state="error")
            st.error(f"Could not load the sample pack: {str(e)[:100]}")


# ─── Flashcard Callbacks ─────────────────────────────────────
def flip_card():
    st.session_state.show_back = not st.session_state.show_back


def next_card(known: bool):
    i = st.session_state.card_i
    if known:
        st.session_state.got_it += 1
    else:
        st.session_state.cards.append(st.session_state.cards[i])
    st.session_state.card_i += 1
    st.session_state.show_back = False


def restart_deck():
    st.session_state.cards = list(st.session_state.cards_original)
    st.session_state.card_i = 0
    st.session_state.got_it = 0
    st.session_state.show_back = False


# ─── Sidebar ─────────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        f'<div style="display:flex; align-items:center; margin-bottom:1.2rem; padding-bottom:1rem; border-bottom:1px solid #E2E8F0;"><img src="{SVG_DATA_URI}" width="40" style="border-radius:8px;"/></div>',
        unsafe_allow_html=True
    )

    # Visible Document Ready State + Active File Selector
    if st.session_state.index is not None and st.session_state.all_files:
        active_chunks_preview = get_active_chunks()
        st.success(f"Document ready ({len(active_chunks_preview)} active passages)")
        selected = st.multiselect(
            "Selected files",
            options=st.session_state.all_files,
            default=[f for f in st.session_state.active_files if f in st.session_state.all_files],
        )
        if selected != st.session_state.active_files:
            st.session_state.active_files = selected
            st.session_state.last_quiz = None
            st.session_state.quiz_submitted = False
            st.session_state.followup_cache = {}
            st.session_state.last_summary = None
            st.rerun()
        st.divider()

    st.header("1. Upload Material")
    uploaded_files = st.file_uploader(
        "Upload course material",
        type=["pdf", "docx", "pptx"],
        accept_multiple_files=True,
        label_visibility="collapsed"
    )

    if uploaded_files and st.button("Process Documents", type="primary", disabled=st.session_state.is_busy, use_container_width=True):
        st.session_state.is_busy = True
        with st.status("Processing uploaded files...", expanded=True) as status:
            try:
                st.write("Step 1/2: Extracting text and page/slide locations...")
                if os.path.exists(UPLOAD_DIR):
                    shutil.rmtree(UPLOAD_DIR, ignore_errors=True)
                os.makedirs(UPLOAD_DIR, exist_ok=True)
                all_chunks = []
                names = []
                for uploaded_file in uploaded_files:
                    clean_name = _clean_source_name(uploaded_file.name)
                    save_path = os.path.join(UPLOAD_DIR, clean_name)
                    with open(save_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                    chunks = process_file(save_path)
                    all_chunks.extend(_normalize_chunks_source(chunks, forced_name=clean_name))
                    names.append(clean_name)

                if not all_chunks:
                    status.update(label="Extraction failed", state="error")
                    st.error("No text could be extracted. Check your files and try again.")
                else:
                    st.write(f"Step 2/2: Indexing {len(all_chunks)} passages into FAISS...")
                    build_faiss_index(all_chunks)
                    index, chunks = load_faiss_index(FAISS_INDEX_PATH)
                    chunks = _normalize_chunks_source(chunks)
                    st.session_state.index = index
                    st.session_state.chunks = chunks
                    st.session_state.all_files = names
                    st.session_state.active_files = list(names)
                    st.session_state.last_quiz = None
                    st.session_state.quiz_submitted = False
                    st.session_state.followup_cache = {}
                    st.session_state.last_summary = None
                    status.update(label="Document ready", state="complete", expanded=False)
            except Exception as e:
                status.update(label="Processing failed", state="error")
                st.error(f"Processing failed: {str(e)[:100]}")
            finally:
                st.session_state.is_busy = False
        st.rerun()

    if SAMPLE_FILES:
        if st.button("Load sample course pack", use_container_width=True, disabled=st.session_state.is_busy):
            st.session_state.is_busy = True
            load_sample_pack()
            st.session_state.is_busy = False
            st.rerun()

    st.divider()

    # Session History
    if st.session_state.chat_history:
        st.header("Session Questions")
        for i, chat in enumerate(reversed(st.session_state.chat_history)):
            short_q = chat["question"][:42] + "..." if len(chat["question"]) > 42 else chat["question"]
            st.caption(f"Q{len(st.session_state.chat_history) - i}. {short_q}")

        if st.button("Clear Chat", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()
        st.divider()

    # Reset Session with Confirmation
    if not st.session_state.confirm_reset:
        if st.button("Reset session", use_container_width=True, type="secondary"):
            st.session_state.confirm_reset = True
            st.rerun()
    else:
        st.warning("Clear all uploaded files, chat history, and quiz progress?")
        c_yes, c_no = st.columns(2)
        if c_yes.button("Confirm reset", type="primary", use_container_width=True):
            execute_reset()
            st.rerun()
        if c_no.button("Cancel", use_container_width=True):
            st.session_state.confirm_reset = False
            st.rerun()

    st.divider()

    # About / How It Works Panel (Keeps Technical Architecture Out of Main UI)
    with st.expander("About / How it works"):
        st.markdown(
            f"""
            **Askora** answers questions strictly from your uploaded course documents using Retrieval-Augmented Generation (RAG):
            - **Extraction:** Parses PDF pages, PPTX slides, and DOCX sections with location metadata.
            - **Chunking & Indexing:** Splits text (`{CHUNK_SIZE}` chars, `{CHUNK_OVERLAP}` overlap) into a local **FAISS** vector index.
            - **Evidence-First Generation:** Retrieves the top `{TOP_K_RESULTS}` passages, generates an answer via **{LLM_MODEL}**, and displays only the passages supporting that answer.
            """
        )


active_chunks = get_active_chunks()

# ─── Main Tabs ───────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(["Ask", "Practise", "Summarise", "Revise"])

# ─── TAB 1: ASK (Evidence Inspection) ────────────────────────
with tab1:
    st.subheader("Ask your course material")
    st.caption("Every supported answer displays its exact source file, page or slide number, and expandable supporting passage.")

    if st.session_state.index is None or not active_chunks:
        st.info("Upload and select at least one document in the sidebar to begin.")
    else:
        for chat in st.session_state.chat_history:
            with st.chat_message("user"):
                st.write(chat["question"])
            with st.chat_message("assistant"):
                if "relevance" in chat:
                    render_retrieval_relevance(chat["relevance"])
                st.write(chat["answer"])
                if chat.get("supported", True) and chat.get("sources"):
                    render_supporting_evidence(chat["sources"])

        question = st.chat_input(
            "Ask a question from your selected course material...",
            disabled=st.session_state.is_busy
        )
        if question and not st.session_state.is_busy:
            st.session_state.is_busy = True
            with st.spinner("Searching lecture passages and generating grounded answer..."):
                # CHANGED #1 (kept as active_chunks): Ask tab passes active_chunks directly to answer_question.
                result = answer_question(
                    question,
                    st.session_state.index,
                    active_chunks,
                    chat_history=st.session_state.chat_history
                )
            st.session_state.is_busy = False

            if result.get("error"):
                st.error(result["message"])
            else:
                st.session_state.chat_history.append({
                    "question": question,
                    "supported": result.get("supported", True),
                    "answer": result["answer"],
                    "sources": result["sources"],
                    "relevance": result["relevance"],
                })
                st.rerun()

# ─── TAB 2: PRACTISE (Attempt -> Explain -> Practise Again & Exam Practice) ───
with tab2:
    st.subheader("Exam & Concept Practice")
    st.caption("Test your understanding before viewing solutions, or practise structured 2-, 5-, and 10-mark university exam questions.")

    if st.session_state.index is None or not active_chunks:
        st.info("Upload and select at least one document in the sidebar to generate practice questions.")
    else:
        practice_mode = st.selectbox(
            "Practice Format",
            [
                "Multiple Choice Quiz (Attempt → Explain → Practise Again)",
                "2 Marks Practice Questions",
                "5 Marks Practice Questions",
                "10 Marks Practice Questions",
            ]
        )

        col1, col2 = st.columns(2)
        with col1:
            quiz_topic = st.text_input("Concept or Topic", placeholder="e.g. Deadlock, Shortest Path Routing")
        with col2:
            if practice_mode.startswith("Multiple Choice"):
                num_q = st.slider("Number of Questions", 3, 10, 5)
            elif practice_mode.startswith("2 Marks"):
                num_q = st.slider("Number of Questions", 2, 8, 3)
            elif practice_mode.startswith("5 Marks"):
                num_q = st.slider("Number of Questions", 2, 6, 3)
            else:
                num_q = st.slider("Number of Questions", 1, 4, 2)

        if st.button("Generate Practice Set", type="primary", disabled=st.session_state.is_busy):
            if not quiz_topic.strip():
                st.error("Enter a topic from your uploaded material first.")
            else:
                st.session_state.is_busy = True
                with st.spinner("Generating grounded practice questions..."):
                    if practice_mode.startswith("Multiple Choice"):
                        # CHANGED TO st.session_state.chunks so FAISS index indices stay aligned;
                        # quiz_generator filters to st.session_state.active_files internally.
                        result = generate_mcqs(
                            quiz_topic, st.session_state.index,
                            st.session_state.chunks, num_q,
                            active_files=st.session_state.active_files,
                        )
                        q_type = "MCQs"
                    elif practice_mode.startswith("2 Marks"):
                        # CHANGED TO st.session_state.chunks to match full FAISS index indices.
                        result = _call_marks_generator(
                            quiz_topic, st.session_state.index,
                            st.session_state.chunks, marks=2, num_questions=num_q,
                            active_files=st.session_state.active_files,
                        )
                        q_type = "2 Marks Questions"
                    elif practice_mode.startswith("5 Marks"):
                        # CHANGED TO st.session_state.chunks to match full FAISS index indices.
                        result = _call_marks_generator(
                            quiz_topic, st.session_state.index,
                            st.session_state.chunks, marks=5, num_questions=num_q,
                            active_files=st.session_state.active_files,
                        )
                        q_type = "5 Marks Questions"
                    else:
                        # CHANGED TO st.session_state.chunks to match full FAISS index indices.
                        result = _call_marks_generator(
                            quiz_topic, st.session_state.index,
                            st.session_state.chunks, marks=10, num_questions=num_q,
                            active_files=st.session_state.active_files,
                        )
                        q_type = "10 Marks Questions"

                st.session_state.is_busy = False

                if result.get("error"):
                    st.error(result["message"])
                else:
                    st.session_state.last_quiz = {
                        "type": q_type,
                        "topic": quiz_topic,
                        "questions": result.get("questions", [])
                    }
                    st.session_state.quiz_submitted = False
                    st.session_state.followup_cache = {}
                    st.rerun()

        if st.session_state.last_quiz:
            q_data = st.session_state.last_quiz
            st.markdown(f"### {q_data['type']} — {q_data['topic']}")

            st.download_button(
                "Download practice set (.md)",
                data=quiz_to_markdown(q_data),
                file_name="askora_practice.md",
                mime="text/markdown",
                key="download_quiz",
            )

            # Workflow A: Attempt -> Explain -> Practise Again
            if q_data["type"] == "MCQs":
                questions = q_data["questions"]
                for i, q in enumerate(questions):
                    st.markdown(f"**Q{i+1}. {q['question']}**")
                    opts = _normalize_mcq_options(q.get("options"))
                    option_labels = [f"{k}. {v}" for k, v in opts.items()]
                    st.radio(
                        f"Choose an option for Q{i+1}",
                        option_labels,
                        index=None,
                        key=f"mcq_choice_{i}",
                        label_visibility="collapsed"
                    )

                if st.button("Check Answers", type="primary"):
                    st.session_state.quiz_submitted = True

                if st.session_state.quiz_submitted:
                    score = 0
                    missed_indices = []
                    for i, q in enumerate(questions):
                        opts = _normalize_mcq_options(q.get("options"))
                        correct_letter = _extract_correct_letter(q, opts)
                        selected = st.session_state.get(f"mcq_choice_{i}")
                        selected_letter = selected.split(".")[0].strip().upper() if selected else None
                        if correct_letter and selected_letter == correct_letter:
                            score += 1
                        else:
                            missed_indices.append(i)

                    st.info(f"**Result: {score} / {len(questions)} correct**")
                    if missed_indices:
                        st.caption(f"Review these concepts: Questions {', '.join(str(idx + 1) for idx in missed_indices)}")
                    st.divider()

                    for i, q in enumerate(questions):
                        selected = st.session_state.get(f"mcq_choice_{i}")
                        selected_letter = selected.split(".")[0].strip().upper() if selected else "None"
                        opts = _normalize_mcq_options(q.get("options"))
                        correct_letter = _extract_correct_letter(q, opts)

                        st.markdown(f"**Q{i+1}. {q['question']}**")
                        if correct_letter and selected_letter == correct_letter:
                            st.success(f"Correct ({correct_letter}. {opts.get(correct_letter, '')}) — {q.get('explanation', '')}")
                        else:
                            correct_display = (
                                f"{correct_letter}. {opts.get(correct_letter, '')}".strip(". ")
                                if correct_letter else "Unavailable in quiz item"
                            )
                            st.error(f"Your answer: {selected or 'Unanswered'} | Correct: {correct_display}")
                            if q.get("explanation"):
                                st.info(f"**Explanation:** {q.get('explanation', '')}")

                        if q.get("source_ref"):
                            st.caption(f"Source: {q['source_ref']}")
                        if q.get("supporting_passage"):
                            with st.expander(f"View supporting passage (Q{i+1})"):
                                st.write(f"“{q['supporting_passage']}”")

                        # Practise Again option for missed items
                        if selected_letter != correct_letter:
                            if i not in st.session_state.followup_cache:
                                if st.button(f"Practise one new question on this concept (Q{i+1})", key=f"fup_btn_{i}"):
                                    with st.spinner("Generating follow-up practice question..."):
                                        # CHANGED TO st.session_state.chunks so FAISS index indices stay aligned;
                                        # quiz_generator filters to st.session_state.active_files internally.
                                        res = _call_followup_generator(
                                            q,
                                            selected or "None",
                                            st.session_state.index,
                                            st.session_state.chunks,
                                            active_files=st.session_state.active_files,
                                        )
                                        st.session_state.followup_cache[i] = res
                                        st.rerun()
                            else:
                                cached = st.session_state.followup_cache[i]
                                if cached.get("error"):
                                    st.warning(cached["message"])
                                else:
                                    fq = cached.get("question") or cached.get("followup") or {}
                                    st.markdown(f"**Follow-up Practice (Q{i+1}):** {fq.get('question', '')}")
                                    f_opts = _normalize_mcq_options(fq.get("options"))
                                    f_labels = [f"{k}. {v}" for k, v in f_opts.items()]
                                    f_pick = st.radio("Select follow-up answer:", f_labels, index=None, key=f"fup_radio_{i}")
                                    if f_pick:
                                        f_correct = _extract_correct_letter(fq, f_opts)
                                        if f_correct and f_pick.split(".")[0].strip().upper() == f_correct:
                                            st.success(f"Correct! {fq.get('explanation', '')}")
                                        else:
                                            st.error(f"Correct answer is {f_correct}. {fq.get('explanation', '')}")
                                        if fq.get("source_ref"):
                                            st.caption(f"Source: {fq['source_ref']}")
                        st.divider()

            # Workflow B: Deliberate 2-, 5-, and 10-Mark Exam Practice
            else:
                for i, q in enumerate(q_data["questions"]):
                    marks = q.get("marks", "")
                    st.markdown(f"**Q{i+1}. {q['question']}** ({marks} marks)")
                    with st.expander("View suggested answer points & marking breakdown"):
                        st.markdown("**Suggested answer points:**")
                        for pt in q.get("answer_points", []):
                            st.write(f"- {pt}")

                        if q.get("marking_breakdown"):
                            st.markdown("**Proposed marking breakdown:**")
                            breakdown_rows = [
                                {"Suggested allocation": row.get("criterion", ""), "Marks": row.get("marks", "")}
                                for row in q["marking_breakdown"]
                            ]
                            st.table(breakdown_rows)
                            st.caption("Practice rubric—not an official marking scheme.")

                        if q.get("source_ref"):
                            st.caption(f"Source: {q['source_ref']}")
                        if q.get("supporting_passage"):
                            st.markdown(f"> “{q['supporting_passage']}”")
                    st.divider()

# ─── TAB 3: SUMMARISE ────────────────────────────────────────
with tab3:
    st.subheader("Summarise")
    st.caption("Create structured study summaries grounded in your uploaded material.")

    if st.session_state.index is None or not active_chunks:
        st.info("Upload and select at least one document in the sidebar to summarise topics.")
    else:
        col1, col2 = st.columns(2)
        with col1:
            summary_topic = st.text_input("Topic to summarise", placeholder="e.g. Process Scheduling")
        with col2:
            summary_mode = st.selectbox("Summary Style", list(SUMMARY_MODES.keys()))

        if st.button("Summarise", type="primary", disabled=st.session_state.is_busy):
            if not summary_topic.strip():
                st.error("Enter a topic first.")
            else:
                st.session_state.is_busy = True
                with st.spinner("Generating grounded summary..."):
                    # Kept as active_chunks: Summarise tab uses filtered active_chunks.
                    result = summarize_topic(
                        summary_topic,
                        st.session_state.index,
                        active_chunks,
                        summary_mode
                    )
                st.session_state.is_busy = False
                if result.get("error"):
                    st.error(result["message"])
                else:
                    st.session_state.last_summary = {
                        "topic": summary_topic,
                        "mode": summary_mode,
                        "text": result.get("text", "")
                    }

        if st.session_state.last_summary:
            s_data = st.session_state.last_summary
            st.markdown(
                f"<p style='font-size:0.78rem; font-weight:600; color:#64748B;"
                f"letter-spacing:0.06em; text-transform:uppercase;'>"
                f"{s_data['mode']} &nbsp;—&nbsp; {s_data['topic']}</p>",
                unsafe_allow_html=True
            )
            st.markdown(s_data["text"])
            st.download_button(
                "Download summary (.md)",
                data=f"# {s_data['mode']} summary - {s_data['topic']}\n\n{s_data['text']}",
                file_name="askora_summary.md",
                mime="text/markdown",
                key="download_summary",
            )

# ─── TAB 4: REVISE ───────────────────────────────────────────
with tab4:
    st.subheader("Revise")
    st.caption("Convert lecture passages into active-recall flashcards or a one-page revision sheet.")

    if st.session_state.index is None or not active_chunks:
        st.info("Upload and select at least one document in the sidebar to generate revision material.")
    else:
        rev_topic = st.text_input("Topic", placeholder="e.g. OSI Model", key="rev_topic")
        rev_mode = st.radio("Format", ["Flashcards", "Revision Sheet"], horizontal=True)

        num_cards = 10
        if rev_mode == "Flashcards":
            num_cards = st.slider("Number of cards", 5, 20, 10)

        if st.button("Generate Revision Set", type="primary", key="rev_generate", disabled=st.session_state.is_busy):
            if not rev_topic.strip():
                st.error("Enter a topic first.")
            else:
                st.session_state.is_busy = True
                with st.spinner("Preparing revision material..."):
                    if rev_mode == "Flashcards":
                        # Kept as active_chunks: Flashcards use filtered active_chunks.
                        res = generate_flashcards(
                            rev_topic, num_cards,
                            st.session_state.index, active_chunks
                        )
                    else:
                        # Kept as active_chunks: Revision sheet uses filtered active_chunks.
                        res = generate_revision_sheet(
                            rev_topic,
                            st.session_state.index, active_chunks
                        )
                st.session_state.is_busy = False

                if res.get("error"):
                    st.error(res["message"])
                else:
                    st.session_state.revise_sources = res["sources"]
                    if rev_mode == "Flashcards":
                        st.session_state.cards_original = list(res["cards"])
                        restart_deck()
                    else:
                        st.session_state.revision_sheet = res["sheet"]

        if rev_mode == "Flashcards" and st.session_state.cards:
            cards = st.session_state.cards
            i = st.session_state.card_i
            total = len(st.session_state.cards_original)

            if i >= len(cards):
                st.success(f"Deck finished. Mastered {st.session_state.got_it} of {total} cards.")
                st.button("Restart deck", on_click=restart_deck)
            else:
                card = cards[i]
                st.caption(f"Card {i + 1} of {len(cards)}  |  Mastered: {st.session_state.got_it} of {total}")
                st.markdown(f"### {card['front']}")

                if st.session_state.show_back:
                    st.info(card["back"])
                    c1, c2 = st.columns(2)
                    c1.button("Got it", on_click=next_card, args=(True,), use_container_width=True)
                    c2.button("Again", on_click=next_card, args=(False,), use_container_width=True)
                else:
                    st.button("Show answer", on_click=flip_card, type="primary")

        if rev_mode == "Revision Sheet" and st.session_state.revision_sheet:
            st.markdown(st.session_state.revision_sheet)
            st.download_button(
                "Download sheet (.md)",
                data=st.session_state.revision_sheet,
                file_name="askora_revision_sheet.md",
                mime="text/markdown",
                key="download_sheet",
            )

        if st.session_state.revise_sources:
            render_revise_sources(st.session_state.revise_sources)
