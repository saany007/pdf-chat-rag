import argparse
import sys

from src.ingest import ingest
from src.qa_chain import ask, find_pdf, list_pdfs, summarize

HELP = """Commands:
  /help      show this help
  /docs      list the PDFs in docs/ (numbered)
  /summarize [name|number]  summarize one PDF, or all if none given
  /sources   show sources of the last answer
  /only [name|number]  search only one PDF (no argument = all PDFs)
  /clear     forget the conversation (start fresh)
  exit       leave (or 'quit')
Tip: you can ask follow-ups like "tell me more about that"."""


def print_sources(sources) -> None:
    if sources:
        print("\nSources:")
        for name, page in sources:
            print(f"  - {name}, page {page}")


def answer_once(question: str) -> None:
    _, sources = ask(question, on_token=lambda t: print(t, end="", flush=True))
    print()
    print_sources(sources)
    print()


def run_summarize(selector: str) -> None:
    if selector:
        pdf = find_pdf(selector)
        targets = [pdf] if pdf else []
        if not pdf:
            print(f"No PDF matches '{selector}'. Use /docs to see the list.")
    else:
        targets = list_pdfs()
    for pdf in targets:
        print(f"\n{pdf.name}:")
        try:
            summarize(pdf, on_token=lambda t: print(t, end="", flush=True))
        except Exception as exc:
            print(f"[ERROR] {exc}")
        print()


def chat() -> None:
    print("PDF Q&A. Type /help for commands, 'exit' to leave.")
    history, last_sources, only_pdf = [], [], None
    while True:
        try:
            q = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            continue
        cmd, _, arg = q.partition(" ")
        low, arg = cmd.lower(), arg.strip()
        if low in {"exit", "quit"}:
            break
        if low == "/help":
            print(HELP)
        elif low == "/docs":
            pdfs = list_pdfs()
            print("\n".join(f"  {i}. {p.name}" for i, p in enumerate(pdfs, 1)) or "  (no PDFs in docs/)")
        elif low == "/summarize":
            run_summarize(arg)
        elif low == "/only":
            sel = arg
            if not sel:
                only_pdf = None
                print("Searching all PDFs.")
            elif find_pdf(sel):
                only_pdf = find_pdf(sel).name
                print(f"Searching only: {only_pdf}")
            else:
                print(f"No PDF matches '{sel}'. Use /docs to see the list.")
        elif low == "/clear":
            history, last_sources = [], []
            print("Conversation cleared.")
        elif low == "/sources":
            print_sources(last_sources) if last_sources else print("No sources yet.")
        elif q.startswith("/"):
            print(f"Unknown command '{low}'. Type /help.")
        else:
            print("\nBot> ", end="", flush=True)
            try:
                answer, last_sources = ask(
                    q, history, on_token=lambda t: print(t, end="", flush=True), only_pdf=only_pdf
                )
            except KeyboardInterrupt:
                print("\n(cancelled)")
                continue
            except Exception as exc:  # network / API problems shouldn't kill the chat
                print(f"\n[ERROR] {exc}")
                continue
            print()
            print_sources(last_sources)
            history.append((q, answer))


def main() -> int:
    parser = argparse.ArgumentParser(description="Local PDF RAG")
    parser.add_argument("--ingest", action="store_true", help="index PDFs in docs/")
    parser.add_argument("--reset", action="store_true", help="wipe chroma_db before ingesting")
    parser.add_argument("--ask", metavar="QUESTION", help="ask a single question")
    args = parser.parse_args()

    try:
        if args.reset and not args.ingest:
            parser.error("--reset only works together with --ingest")
        if args.ingest:
            ingest(reset=args.reset)
            if not args.ask:
                return 0
        if args.ask:
            answer_once(args.ask)
            return 0
        chat()
    except (EnvironmentError, FileNotFoundError) as exc:
        print(f"[ERROR] {exc}")
        return 1
    except Exception as exc:  # e.g. Groq network error or rate limit
        print(f"[ERROR] {type(exc).__name__}: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
