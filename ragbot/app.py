from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import List

from rag import RAGBot, RetrievedChunk


def format_sources(items: List[RetrievedChunk]) -> str:
    if not items:
        return "Sources: (none)"
    refs = [f"[{i.chunk.filename}:{i.chunk.chunk_id}]" for i in items]
    return "Sources: " + ", ".join(refs)


def print_last_sources(items: List[RetrievedChunk]) -> None:
    if not items:
        print("No retrieved snippets yet. Ask a question first.")
        return

    print("Last retrieved snippets:")
    for item in items:
        snippet = item.chunk.text.replace("\n", " ").strip()
        snippet = snippet[:220] + ("..." if len(snippet) > 220 else "")
        print(f"- [{item.chunk.filename}:{item.chunk.chunk_id}] score={item.score:.3f}")
        print(f"  {snippet}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Local RAG chatbot over ./data")
    parser.add_argument("--data-dir", default="./data", help="Document folder")
    parser.add_argument("--index-dir", default="./index", help="Index folder")
    parser.add_argument(
        "--embedding-model",
        default=os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
        help="Sentence-transformers model",
    )
    parser.add_argument(
        "--ollama-model",
        default=os.getenv("OLLAMA_MODEL", "llama3"),
        help="Ollama model name",
    )
    parser.add_argument("--top-k", type=int, default=4, help="Number of chunks to retrieve")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    bot = RAGBot(
        data_dir=Path(args.data_dir),
        index_dir=Path(args.index_dir),
        embedding_model=args.embedding_model,
        ollama_model=args.ollama_model,
        top_k=args.top_k,
    )

    try:
        reindexed = bot.initialize(force_reindex=False)
        print(
            "Index status:",
            "rebuilt from documents." if reindexed else "loaded existing persisted index.",
        )
    except Exception as exc:
        print(f"Initialization error: {exc}")
        return

    print("\nRAG Bot ready. Commands: /reindex, /sources, /exit")
    while True:
        try:
            user_input = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not user_input:
            continue

        if user_input == "/exit":
            print("Bye.")
            break

        if user_input == "/sources":
            print_last_sources(bot.last_retrieved)
            continue

        if user_input == "/reindex":
            try:
                bot.initialize(force_reindex=True)
                print("Index rebuilt.")
            except Exception as exc:
                print(f"Reindex failed: {exc}")
            continue

        try:
            answer, retrieved = bot.answer(user_input)
            print(f"\nBot> {answer}")
            print(format_sources(retrieved))
        except Exception as exc:
            print(f"Error: {exc}")


if __name__ == "__main__":
    main()
