from pathlib import Path
from typing import Callable, List, Optional, Tuple

from pypdf import PdfReader

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

from src.config import CHAT_MODEL, DOCS_DIR, MAX_HISTORY_TURNS
from src.retriever import get_retriever

NOT_FOUND = "I could not find the answer in the provided PDF documents."

SYSTEM_PROMPT = f"""You are a careful assistant answering questions about PDF documents.
Answer ONLY using the context below. Do not use outside knowledge.
If the context does not contain the answer, reply exactly: "{NOT_FOUND}"
Keep the answer concise: at most 3-4 sentences.
Ignore bibliography/reference-list entries unless the user asks about references.

Context:
{{context}}"""

prompt = ChatPromptTemplate.from_messages(
    [("system", SYSTEM_PROMPT), ("human", "{question}")]
)

condense_prompt = ChatPromptTemplate.from_template(
    "Given the conversation so far and a follow-up question, rewrite the follow-up "
    "as a single standalone question. If it is already standalone, return it unchanged. "
    "Return ONLY the question.\n\nConversation:\n{history}\n\nFollow-up: {question}\n\n"
    "Standalone question:"
)

History = List[Tuple[str, str]]


def _llm() -> ChatGroq:
    return ChatGroq(model=CHAT_MODEL, temperature=0)


def format_context(docs: List[Document]) -> str:
    return "\n\n".join(
        f"[{i}] [Source: {d.metadata.get('source', 'unknown')}, "
        f"Page {d.metadata.get('page', '?')}]\n{d.page_content}"
        for i, d in enumerate(docs, 1)
    )


def standalone_question(question: str, history: Optional[History]) -> str:
    """Turn a follow-up like 'tell me more' into a self-contained question."""
    if not history:
        return question
    text = "\n".join(f"User: {q}\nAssistant: {a}" for q, a in history[-MAX_HISTORY_TURNS:])
    chain = condense_prompt | _llm() | StrOutputParser()
    return chain.invoke({"history": text, "question": question}).strip() or question


def answer_question(
    question: str,
    history: Optional[History] = None,
    on_token: Optional[Callable[[str], None]] = None,
    only_pdf: Optional[str] = None,
) -> Tuple[str, List[Document]]:
    """Return (answer, chunks used). Chunks are empty if the answer was not found.

    history: previous (question, answer) pairs for follow-up questions.
    on_token: optional callback that receives the answer piece by piece (streaming).
    only_pdf: restrict the search to the PDF with this filename.
    """
    search_q = standalone_question(question, history)
    docs = get_retriever(only_pdf).invoke(search_q)
    chain = prompt | _llm() | StrOutputParser()
    inputs = {"context": format_context(docs), "question": search_q}

    if on_token:
        parts = []
        for piece in chain.stream(inputs):
            parts.append(piece)
            on_token(piece)
        answer = "".join(parts)
    else:
        answer = chain.invoke(inputs)

    if NOT_FOUND in answer:
        docs = []
    return answer, docs


def ask(
    question: str,
    history: Optional[History] = None,
    on_token: Optional[Callable[[str], None]] = None,
    only_pdf: Optional[str] = None,
) -> Tuple[str, List[Tuple[str, int]]]:
    """Like answer_question, but returns deduplicated [(source, page), ...] citations."""
    answer, docs = answer_question(question, history, on_token, only_pdf)
    sources: List[Tuple[str, int]] = []
    for d in docs:
        key = (d.metadata.get("source", "unknown"), d.metadata.get("page", 0))
        if key not in sources:
            sources.append(key)
    return answer, sources


SUMMARY_PAGES = 4      # how many opening pages to read
SUMMARY_MAX_CHARS = 8000

summary_prompt = ChatPromptTemplate.from_template(
    "Below is the beginning of the document '{name}'. Summarize what the document "
    "is about in 3-4 sentences, using only this text.\n\n{text}\n\nSummary:"
)


def list_pdfs() -> List[Path]:
    return sorted(DOCS_DIR.glob("*.pdf"))


def find_pdf(selector: str) -> Optional[Path]:
    """Pick a PDF by its number (as shown by /docs) or by part of its filename."""
    pdfs = list_pdfs()
    if selector.isdigit():
        i = int(selector)
        return pdfs[i - 1] if 1 <= i <= len(pdfs) else None
    matches = [p for p in pdfs if selector.lower() in p.name.lower()]
    return matches[0] if matches else None


def summarize(pdf: Path, on_token: Optional[Callable[[str], None]] = None) -> str:
    """Summarize a PDF from its first pages (no vector search involved)."""
    reader = PdfReader(str(pdf))
    pages = (p.extract_text() or "" for p in reader.pages[:SUMMARY_PAGES])
    text = "\n".join(pages).strip()[:SUMMARY_MAX_CHARS]
    if not text:
        return "This PDF has no extractable text (it may be a scanned image)."
    chain = summary_prompt | _llm() | StrOutputParser()
    inputs = {"name": pdf.name, "text": text}
    if on_token:
        parts = []
        for piece in chain.stream(inputs):
            parts.append(piece)
            on_token(piece)
        return "".join(parts)
    return chain.invoke(inputs)
