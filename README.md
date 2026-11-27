# Askora: Evidence-Grounded Study & Exam Assistant

> AI That Actually Reads With You

**Live Demo:** https://askora-bot.streamlit.app/

---

## Overview

Askora is an evidence-grounded AI study and exam preparation assistant built with Python and Streamlit. Students upload their own lecture material (`PDF`, `DOCX`, or `PPTX`), select which files are active, and use Askora to ask questions, practise exam-style questions, generate structured summaries, and build active-recall revision decks. Powered by Retrieval-Augmented Generation (RAG), every generated response is anchored strictly to the selected course documents and cites the exact source file, page/slide number, and supporting passage.

---

## Key Features

- **Evidence-Grounded Q&A (`Ask`):** Ask questions in plain language and receive answers backed by exact file names, page/slide locations, short inline quotes, and expandable full supporting passages.
- **Honest Retrieval Relevance Indicator:** Displays a color-coded similarity bar (`Strong Match`, `Moderate Match`, or `Low Match`) with an explicit disclaimer clarifying that the percentage reflects text-retrieval similarity rather than answer correctness.
- **Exam & Concept Practice (`Practise`):**
  - **Attempt → Explain → Practise Again (MCQs):** Answer multiple-choice questions before revealing solutions, inspect explanations and source passages, and generate targeted follow-up MCQs on missed concepts.
  - **2-, 5-, and 10-Mark University Exam Questions:** Generate structured short- and long-answer questions with suggested answer points, proposed practice marking rubrics, and source citations.
- **Topic Summarizer (`Summarise`):** Generate grounded summaries across multiple study styles (such as Detailed, Bullet Points, or simplified explanations) with one-click Markdown export.
- **Active-Recall Revision (`Revise`):**
  - **Interactive Flashcards:** Flip cards grounded in lecture wording, track mastered cards, and re-queue cards marked `"Again"`.
  - **One-Page Revision Sheets:** Generate and download structured `.md` revision sheets alongside supporting source passages.
- **Active File Filtering & Multi-Document Search:** Upload multiple files at once and toggle specific documents on or off in the sidebar so queries, quizzes, summaries, and revision sets stay isolated to the selected material.
- **Built-in Sample Course Pack & Scanned PDF OCR:** Test immediately with bundled sample documents (when available) or upload scanned PDFs handled via automatic OCR fallback.

---

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core application logic |
| Streamlit | Interactive web interface & session workflow |
| Groq API | Fast LLM inference |
| GPT OSS 120B (`openai/gpt-oss-120b`) | Language model for grounded answers, MCQs, mark-based questions, summaries, and revision material |
| FAISS | Local vector similarity search (cosine similarity) |
| Sentence Transformers (`all-MiniLM-L6-v2`) | Dense text embeddings |
| LangChain Text Splitters | Overlapping document chunking |
| PyMuPDF (`fitz`) | PDF text extraction |
| Tesseract OCR + `pdf2image` | OCR fallback for scanned/image-based PDF pages |
| `python-docx`, `python-pptx` | Word section and PowerPoint slide extraction |

---

## How It Works

```
Uploaded or Sample Files (PDF / DOCX / PPTX)
                    |
   Text extraction with page / slide / section metadata (OCR fallback for scans)
                    |
   Chunking with overlap
                    |
   Dense embeddings (all-MiniLM-L6-v2)
                    |
   FAISS vector index (cosine similarity)
                    |
   Active-file filtering & semantic retrieval of top matching passages
                    |
   LLM generation via Groq (strictly grounded in retrieved context)
                    |
   Grounded answer, practice set, summary, or revision deck
   with source citations, supporting excerpts & Markdown export
```

---

## Project Structure

```
Askora/
|-- app.py
|-- config.py
|-- requirements.txt
|-- packages.txt
|-- .gitignore
|-- README.md
|-- .streamlit/
|   `-- config.toml
|-- screenshots/
|   |-- interface.png
|   |-- ask.png
|   |-- quiz.png
|   |-- summarizer.png
|   `-- revise.png
`-- src/
    |-- __init__.py
    |-- embeddings.py
    |-- pdf_processor.py
    |-- quiz_generator.py
    |-- retriever.py
    |-- revision.py
    |-- summarizer.py
    `-- style.css
```

---

## Screenshots

### Main Interface
![Askora Interface](screenshots/interface.png)

### Ask Questions
![Askora Question Answering](screenshots/ask.png)

### Exam & Concept Practice
![Askora Practice](screenshots/quiz.png)

### Summarizer
![Askora Summarizer](screenshots/summarizer.png)

### Revise
![Askora Revise](screenshots/revise.png)

---

## Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/MehXarii/Askora.git
cd Askora
```

### 2. Create and activate a virtual environment

Windows:

```bash
python -m venv venv
venv\Scripts\activate
```

macOS / Linux:

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 4. Install OCR tools (only needed for scanned PDFs)

- Install [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) and [Poppler](https://github.com/oschwartz10612/poppler-windows), and make sure both are added to your system `PATH`.

### 5. Configure your API key

Create a `.env` file in the project root:

```env
API_KEY=your_groq_api_key_here
```

Get a free API key at [console.groq.com](https://console.groq.com). Never commit your `.env` file.

### 6. Run the app

```bash
streamlit run app.py
```

---

## Deploy on Streamlit Cloud

1. Push your repository to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) and create a new app pointing to `app.py`.
3. Open **Advanced settings → Secrets** and add:

```toml
API_KEY = "your_groq_api_key_here"
```

4. Click **Deploy**. `packages.txt` automatically installs Tesseract OCR and Poppler on the Streamlit Cloud container.

---

## Model Configuration

The active language model is configured in `config.py`:

```python
LLM_MODEL = "openai/gpt-oss-120b"
```

If a model is deprecated or unavailable on your Groq account, Askora surfaces the available models for your key so you can update `LLM_MODEL` in `config.py`.

---

## Use Cases

- Evidence-verified Q&A directly from university lecture slides and notes
- Active self-testing with MCQs and targeted concept remediation
- Structured exam preparation with 2-, 5-, and 10-mark practice rubrics
- Fast revision using flashcards and downloadable Markdown study sheets
- Cross-searching or isolating specific files within multi-lecture course packs

---

## Security & Privacy

API keys are loaded via environment variables (`.env`) or Streamlit Secrets and are excluded from Git via `.gitignore`. Uploaded documents and local FAISS indexes can be cleared at any time using the **Reset session** control in the sidebar.

---

## Future Improvements

- Bilingual / Urdu concept explanations
- Exporting practice sets and revision sheets as formatted PDF or DOCX files
- Persistent user accounts and saved study progress analytics

---

## Author

**Mehak Ansari**  
BSCS, University of Central Punjab, Rawalpindi

GitHub: [@MehXarii](https://github.com/MehXarii)

---

## License

This project is available for educational and portfolio purposes.
