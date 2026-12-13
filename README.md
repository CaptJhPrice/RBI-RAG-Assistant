# RBI RAG Assistant

A local retrieval augmented generation (RAG) assistant for asking questions about Reserve Bank of India (RBI) documents. It extracts text from PDFs, splits the text into page-aware chunks, indexes them in ChromaDB, retrieves relevant passages, and asks a local Ollama model to answer from that context. The Streamlit interface displays the answer and source pages.

## How it works

1. Read PDF files from `data/pdfs/`.
2. Split extracted page text into overlapping chunks and embed them with `BAAI/bge-small-en-v1.5`.
3. Save vectors and source/page metadata in the local `chroma_db_v2/` ChromaDB collection named `pdf_collection`.
4. Embed a question, retrieve relevant chunks, and send that context to Ollama using `phi3:mini`.
5. Show the answer and document/page citations in Streamlit.

Answers are grounded in retrieved context. Check the cited source document before relying on an answer for regulatory or compliance decisions.

## Requirements

- Python 3.10 or newer
- Ollama installed and running locally
- The Ollama model `phi3:mini`
- PDF documents you are authorized to use, placed in `data/pdfs/`

The first run downloads the sentence-transformer model from Hugging Face. The vector database is generated locally and is not included in this repository.

## Setup

### Windows PowerShell

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
ollama pull phi3:mini
```

Put your PDF files in `data/pdfs/`, then build the searchable index:

```powershell
python scripts/build_vector_db_v2.py
```

Start the web app:

```powershell
streamlit run streamlit_app.py
```

The browser interface connects to Ollama at `http://localhost:11434` by default. Ollama must be running on that address when you ask a question.

For a command-line interface instead, run:

```powershell
python app.py
```

## Configuration

The current model names, ChromaDB path, collection, and Ollama URL are set in `app.py`, `streamlit_app.py`, and `scripts/build_vector_db_v2.py`. Keep the embedding model consistent between indexing and querying. If you change the embedding model or source documents, rebuild the index.

## Repository contents

- `streamlit_app.py` — Streamlit question-answering interface
- `app.py` — command-line question-answering interface
- `scripts/build_vector_db_v2.py` — extracts PDFs, chunks text, creates embeddings, and builds the ChromaDB index
- `scripts/` — document processing and retrieval experiments/utilities
- `requirements.txt` — pinned Python dependencies

PDFs, generated vector databases, model caches, local environments, logs, and outputs are intentionally excluded. Add PDFs locally under `data/pdfs/` before building the index.

## Limitations

- PDF text extraction depends on embedded text; scanned image-only PDFs may need OCR first.
- The index builder recreates the `pdf_collection` collection in `chroma_db_v2` when it runs.
- Model quality and response time depend on your local hardware and Ollama model.
- This project is a research and productivity aid, not legal or regulatory advice.
