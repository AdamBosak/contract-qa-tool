import argparse
from qa import retrieve_passages, answer_question_openai


def main():
    parser = argparse.ArgumentParser(description="Ask questions over indexed PDFs (RAG MVP).")
    parser.add_argument("--k", type=int, default=10, help="How many chunks to retrieve before filtering")
    parser.add_argument("--show_matches", action="store_true", help="Print retrieved passages for debugging")
    args = parser.parse_args()

    while True:
        q = input("Question (or 'exit'): ").strip()
        if not q:
            continue
        if q.lower() in {"exit", "quit", "q"}:
            break

        passages = retrieve_passages(q, k=args.k)

        if args.show_matches:
            print("\nTop matches:")
            for i, (doc, meta, dist) in enumerate(passages[:5], start=1):
                src = meta.get("source_file", "?")
                page = meta.get("page", "?")
                chunk = meta.get("chunk", "?")
                preview = doc[:300].replace("\n", " ")
                print(f"\n[{i}] {src} | page {page} | chunk {chunk} | distance={dist:.4f}")
                print(f"    {preview}...")
            print("\n---\n")

        result = answer_question_openai(q, passages)

        print("\nANSWER:\n" + result["answer"])
        print("\nSOURCES USED:")
        for s in result["sources"]:
            print(f"- {s['file']} | page {s['page']} | chunk {s['chunk']}")
        print("\n---\n")


if __name__ == "__main__":
    main()