from pathlib import Path

import streamlit as st

from src.config import DOCS_DIR
from src.ingest import add_pdf, ingest
from src.qa_chain import answer_question, list_pdfs, summarize

st.set_page_config(page_title="PDF RAG", page_icon="📄")
st.title("📄 Ask your PDFs")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "uploader_key" not in st.session_state:
    st.session_state.uploader_key = 0

with st.sidebar:
    st.header("Add PDFs")
    uploads = st.file_uploader(
        "Upload PDF(s)", type="pdf", accept_multiple_files=True,
        key=f"uploader_{st.session_state.uploader_key}",
    )
    if uploads and st.button("Add to index"):
        DOCS_DIR.mkdir(exist_ok=True)
        try:
            with st.spinner("Indexing uploads..."):
                for up in uploads:
                    path = DOCS_DIR / Path(up.name).name
                    path.write_bytes(up.getbuffer())
                    n = add_pdf(path)
                    (st.success if n else st.warning)(
                        f"{up.name}: {n} chunks" if n else f"{up.name}: no extractable text"
                    )
            st.session_state.uploader_key += 1  # clear the uploader on next run
        except EnvironmentError as exc:
            st.error(str(exc))

    st.header("Search scope")
    pdf_names = [p.name for p in list_pdfs()]
    scope = st.selectbox("Search in", ["All PDFs"] + pdf_names)
    only_pdf = None if scope == "All PDFs" else scope

    st.header("Summarize")
    if pdf_names:
        choice = st.selectbox("PDF", pdf_names, key="summ_choice")
        if st.button("Summarize"):
            try:
                with st.spinner(f"Summarizing {choice}..."):
                    summary = summarize(next(p for p in list_pdfs() if p.name == choice))
                st.session_state.messages.append(
                    {"role": "user", "content": f"Summarize {choice}"}
                )
                st.session_state.messages.append({"role": "assistant", "content": summary})
            except Exception as exc:
                st.error(str(exc))
    else:
        st.caption("Add PDFs to enable summaries.")

    st.header("Maintenance")
    if st.button("Rebuild Index"):
        try:
            with st.spinner("Indexing PDFs..."):
                n = ingest(reset=True)
            st.success(f"Indexed {n} chunks." if n else "No indexable PDFs found in docs/.")
        except EnvironmentError as exc:
            st.error(str(exc))
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()


def show_sources(sources):
    """sources: list of (source, page, excerpt)."""
    if sources:
        with st.expander(f"Sources ({len(sources)})"):
            for name, page, excerpt in sources:
                st.markdown(f"**{name}, page {page}**")
                st.caption(excerpt)


def unique_sources(docs):
    seen, out = set(), []
    for d in docs:
        key = (d.metadata.get("source", "unknown"), d.metadata.get("page", 0))
        if key not in seen:
            seen.add(key)
            text = d.page_content.strip().replace("\n", " ")
            out.append((*key, text[:300] + ("…" if len(text) > 300 else "")))
    return out


for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        show_sources(m.get("sources"))

if question := st.chat_input("Ask a question about your PDFs"):
    msgs = st.session_state.messages
    history = [
        (u["content"], a["content"]) for u, a in zip(msgs[::2], msgs[1::2])
    ]
    msgs.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            box, text = st.empty(), []

            def on_token(piece):
                text.append(piece)
                box.markdown("".join(text) + "▌")

            answer, docs = answer_question(
                question, history, on_token=on_token, only_pdf=only_pdf
            )
            box.markdown(answer)
            sources = unique_sources(docs)
            show_sources(sources)
            msgs.append({"role": "assistant", "content": answer, "sources": sources})
        except (EnvironmentError, FileNotFoundError) as exc:
            msgs.pop()  # keep user/assistant pairs aligned
            st.error(str(exc))
        except Exception as exc:
            msgs.pop()
            st.error(f"Something went wrong: {exc}")
