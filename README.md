# PDF Chat (Local RAG)

Ask questions about your own PDF files and get short answers (3–4 sentences) that are
based **only** on those PDFs, with the file name and page number of every source.

It runs in two ways: a **terminal chatbot** and an optional **web UI** (Streamlit).

## How it works (in one minute)

This is a **RAG** (Retrieval-Augmented Generation) app:

1. **Ingest** – each PDF is read page by page, cut into ~1000-character chunks, and every chunk is
   turned into a vector (a list of 384 numbers that captures its meaning) by a **local** embedding
   model. The vectors are stored in a local **Chroma** database (`chroma_db/`).
2. **Retrieve** – your question is turned into a vector too, and the 5 most relevant (and varied)
   chunks are fetched from the database.
3. **Generate** – those chunks plus your question go to an LLM on **Groq**, with strict
   instructions: answer only from the context, otherwise say it isn't in the PDFs.

## Tech stack

| Part | Tool |
| --- | --- |
| PDF reading | `pypdf` via LangChain `PyPDFLoader` |
| Chunking | `langchain-text-splitters` (`RecursiveCharacterTextSplitter`) |
| Embeddings | all-MiniLM-L6-v2, run locally through Chroma's ONNX runtime (no API key) |
| Vector database | Chroma (`langchain-chroma`, `chromadb`), saved in `chroma_db/` |
| LLM | Groq (`langchain-groq`), default model `openai/gpt-oss-120b` |
| Web UI | Streamlit |

## Project layout

```text
pdf_reader_rag/
├── .env               # your secrets (GROQ_API_KEY) – never commit this
├── .env.example       # template for .env
├── requirements.txt
├── docs/              # put your PDFs here
├── chroma_db/         # auto-generated vector database
├── main.py            # terminal app (chat + one-shot commands)
├── app.py             # Streamlit web UI
└── src/
    ├── config.py      # paths, model names, chunk size, TOP_K, env check
    ├── embeddings.py  # local embedding model wrapper
    ├── ingest.py      # load PDFs → chunk → embed → store
    ├── retriever.py   # open the vector store, build the retriever
    └── qa_chain.py    # prompts, question rewriting, answering, summaries
```

## Setup

Requires Python 3.10+.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

cp .env.example .env
# open .env and set:  GROQ_API_KEY=gsk_...   (no quotes, no spaces)
```

Get a free key at <https://console.groq.com>. Put your PDFs into `docs/`.

## Run it

```bash
# 1. Build the index (do this once, and again after adding/changing PDFs)
.venv/bin/python main.py --ingest
.venv/bin/python main.py --ingest --reset      # wipe and rebuild from scratch

# 2a. Terminal chatbot
.venv/bin/python main.py

# 2b. Ask a single question and exit
.venv/bin/python main.py --ask "What is ChatDOC?"

# 2c. Web UI  → open http://localhost:8501
.venv/bin/streamlit run app.py
```

First run downloads the small (~80 MB) embedding model once.

### Chat commands (terminal)

| Command | What it does |
| --- | --- |
| `/help` | list commands |
| `/docs` | list the PDFs in `docs/`, numbered |
| `/summarize [name or number]` | summarize one PDF, or all of them |
| `/only [name or number]` | search only one PDF (no argument = all PDFs) |
| `/sources` | show sources of the last answer |
| `/clear` | forget the conversation |
| `exit` / `quit` | leave |

Follow-up questions work ("tell me more about that") – the bot remembers the last 3 turns.

### Web UI features

- Chat with streaming answers and a **Sources** dropdown showing file, page and the text excerpt
- **Upload PDFs** in the sidebar and index them without rebuilding everything
- **Search in** one PDF or all PDFs
- **Summarize** button per PDF
- **Rebuild Index** and **Clear chat** buttons

## Behaviour and limits

- Answers are grounded in the PDFs; unrelated questions get
  *"I could not find the answer in the provided PDF documents."* (and no sources).
- Re-running `--ingest` is safe: each PDF replaces its own old chunks, so nothing is duplicated.
  If you **delete** a PDF from `docs/`, use `--ingest --reset` to drop it from the index too.
- Scanned (image-only) PDFs have no text and are skipped with a warning – there is no OCR.
- Very broad questions ("what are all these documents about?") work less well than specific ones;
  use `/summarize` for an overview.
- `/summarize` reads only the first 4 pages of a PDF.

## Troubleshooting

| Message | Fix |
| --- | --- |
| `GROQ_API_KEY is missing` | create `.env` from `.env.example` and add your key |
| `No vector index found` | run `python main.py --ingest` |
| `model_not_found` | Groq retired the model; set `GROQ_CHAT_MODEL` in `.env` to one your key supports |
| Nothing found for a PDF | it may be a scanned image PDF (no extractable text) |
