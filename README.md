# AI-Powered Lecture Notes Summarization & Study Assistant

A modular Python & Streamlit application that processes text-based Turkish/English lecture PDFs in-session, builds a lightweight in-session Okapi BM25 text search index, and provides **independent Short & Detailed Summaries**, **UTF-8 Turkish/English PDF Export**, **BM25-grounded Question Answering**, and a **5-Question Multiple-Choice Quiz** powered exclusively by the **Google Gemini API**.

## System Architecture

The codebase enforces a strict **unidirectional dependency architecture**:

```text
app.py (Single-Screen Turkish/English Streamlit UI)
  ├── ui_config.py (Centralized settings, Gemini model config, TEXTS dictionary, Dark/Light palettes)
  ├── ui_styles.py (CSS custom properties engine, Google Fonts, animations)
  └── core/ (Business Logic — 100% Streamlit-free)
        ├── llm/
        │   ├── __init__.py           (Package barrel exports)
        │   └── gemini_provider.py    (Standalone Google Gemini provider via google-genai)
        ├── pdf_processor.py          (PyMuPDF extraction, Turkish sanitization, page metadata)
        ├── chunker.py                (tiktoken cl100k_base, 600 tokens, 60 overlap)
        ├── bm25_search.py            (Pure-Python Okapi BM25 index, top_k=4, PDF isolation)
        ├── metrics.py                (Shared PDFIndexPipeline & stage latency metrics)
        ├── output_validator.py       (Sufficiency thresholds, metadata citations, quiz/summary guards)
        ├── summarizer.py             (Independent Short & Detailed Map-Reduce summarization)
        ├── question_answering.py     (BM25-grounded QuestionAnswerer with <source_document> isolation)
        ├── quiz_generator.py         (5-question MCQ generator & strict 5/5 grader)
        ├── pdf_exporter.py           (UTF-8 Turkish/English PDF export via PyMuPDF Story)
        └── session_manager.py        (SHA-256 cache, document isolation, temp cleanup)
              └── utils/ (Shared Foundation)
                    ├── validators.py (PDF integrity, <=50 pages, <=25 MB, >=100 chars/page)
                    └── exceptions.py (LectureSummarizerError hierarchy)
```

## Key Features & Guardrails

- **PDF Validation:** Rejects empty, corrupted, encrypted, `> 25 MB`, `> 50` pages (`InvalidPDFError`), and scanned/image-only (`< 100` chars/page, `ScannedPDFError`) PDFs.
- **Independent Summaries & UTF-8 PDF Export:** Short (2–3 paragraphs) and Detailed (adaptive density) summaries run independently over the full document in token-bounded Map-Reduce groups and export to UTF-8 PDFs.
- **Embedding-Free BM25 Question Answering:** Performs fresh `top_k=4` Okapi BM25 text retrieval per question (prior QA turns never enter model context), binds `page_numbers` strictly from retriever metadata, returns a controlled insufficient-context message when below threshold, and isolates PDF text inside `<source_document>` tags.
- **5-Question Quiz:** Generates 5 unique 4-option questions with explanations, source quotes, and verified page numbers; grades only after all 5 questions are answered.
- **Session Privacy & Isolation:** No persistent database; switching PDFs or clearing the session disposes the previous BM25 index, QA/quiz state, and temporary files.

## Project Structure

```text
Graduation_project/
├── app.py                        # Single-screen Streamlit UI + backend orchestration
├── ui_config.py                  # Theme palettes (Dark/Light), SETTINGS, TEXTS dictionary
├── ui_styles.py                  # Dynamic CSS variables & Inter font theme engine
├── core/                         # Business logic modules & Gemini provider
├── utils/                        # Validators & custom exceptions
├── eval/
│   ├── __init__.py               # Evaluation package entrypoint
│   └── benchmark.py              # SummaryEvaluator (ROUGE, Judge) & PipelineEvaluator
├── test_documents/
│   ├── generate_corpus.py        # Synthetic Turkish test PDF corpus generator
│   └── *.pdf                     # 8 Turkish test PDFs (short, long, formulas, scanned, broken)
├── tests/                        # Consolidated unit, BM25 QA, UI (AppTest), & security test suite
├── requirements.txt
├── .env.example
└── README.md
```

## Installation (Windows PowerShell)

```powershell
# 1. Create and activate a virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment variables
Copy-Item .env.example .env
# Set GEMINI_API_KEY (and optionally GEMINI_MODEL) in .env
```

## Running the Web Application

```powershell
streamlit run app.py
```

## Running Unit Tests

```powershell
pytest -v
```

## Running Evaluation Benchmarks

```powershell
python -m eval.benchmark --pdf-dir eval/samples --ref-dir eval/references --output-dir eval/results
```
