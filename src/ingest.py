import shutil
from pathlib import Path
from typing import List, Optional

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import (
    CHROMA_DIR,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DOCS_DIR,
    validate_env,
)
from src.retriever import get_vectorstore


def load_pdfs(only: Optional[Path] = None) -> List[Document]:
    """Load every PDF in docs/, skipping corrupt, encrypted or text-less files."""
    if not DOCS_DIR.exists():
        print(f"[WARN] '{DOCS_DIR}' does not exist. Create it and add PDF files.")
        return []
    pdf_files = [only] if only else sorted(DOCS_DIR.glob("*.pdf"))
    if not pdf_files:
        print(f"[WARN] No PDF files found in '{DOCS_DIR}'. Add some and re-run --ingest.")
        return []

    documents: List[Document] = []
    for pdf in pdf_files:
        try:
            pages = PyPDFLoader(str(pdf)).load()
        except Exception as exc:  # corrupted / password-protected
            print(f"[WARN] Skipping '{pdf.name}': {exc}")
            continue
        pages = [p for p in pages if p.page_content.strip()]
        if not pages:
            print(f"[WARN] Skipping '{pdf.name}': no extractable text (scanned PDF?).")
            continue
        for p in pages:
            p.metadata["source"] = pdf.name
            p.metadata["page"] = int(p.metadata.get("page", 0)) + 1
        print(f"[INFO] Loaded '{pdf.name}': {len(pages)} pages with text.")
        documents.extend(pages)
    return documents


def _wipe_index() -> None:
    """Empty the index. Deleting the folder would break a running app (e.g. Streamlit)
    that still has the database open, so drop the collection through the live client."""
    try:
        get_vectorstore(must_exist=False).delete_collection()
        print("[INFO] Cleared the existing index.")
    except Exception:  # unreadable/corrupt index: fall back to removing the folder
        shutil.rmtree(CHROMA_DIR, ignore_errors=True)
        print(f"[INFO] Removed existing index at '{CHROMA_DIR}'.")


def add_pdf(pdf: Path) -> int:
    """Index one PDF, replacing any older copy of it (so re-running never duplicates)."""
    validate_env()
    documents = load_pdfs(only=pdf)
    chunks = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    ).split_documents(documents)
    if not chunks:
        return 0
    store = get_vectorstore(must_exist=False)
    store._collection.delete(where={"source": pdf.name})
    store.add_documents(chunks)
    print(f"[INFO] Indexed {len(chunks)} chunks from '{pdf.name}'.")
    return len(chunks)


def ingest(reset: bool = False) -> int:
    """Index every PDF in docs/. Returns the number of chunks indexed.

    Safe to run repeatedly: each PDF replaces its own old chunks. Use reset=True to
    also forget PDFs that were removed from docs/.
    """
    validate_env()
    if not DOCS_DIR.exists() or not any(DOCS_DIR.glob("*.pdf")):
        print(f"[WARN] No PDF files found in '{DOCS_DIR}'. Add some and re-run --ingest.")
        return 0
    if reset and CHROMA_DIR.exists():
        _wipe_index()
    total = sum(add_pdf(pdf) for pdf in sorted(DOCS_DIR.glob("*.pdf")))
    if total:
        print(f"[INFO] Indexed {total} chunks into '{CHROMA_DIR}'.")
    else:
        print("[INFO] Nothing to index.")
    return total
