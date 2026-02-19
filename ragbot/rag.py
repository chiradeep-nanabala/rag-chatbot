from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import List, Tuple

import numpy as np
import requests
from sentence_transformers import SentenceTransformer

from ingest import Chunk, IngestConfig, Ingestor, load_index_and_metadata


FALLBACK_ANSWER = "I don't know based on the provided documents."


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float


class RAGBot:
    def __init__(
        self,
        data_dir: Path,
        index_dir: Path,
        embedding_model: str,
        ollama_model: str,
        top_k: int = 4,
    ) -> None:
        self.data_dir = data_dir
        self.index_dir = index_dir
        self.embedding_model = embedding_model
        self.ollama_model = ollama_model
        self.top_k = top_k

        self.embedder = SentenceTransformer(self.embedding_model)
        self.index = None
        self.chunks: List[Chunk] = []
        self.last_retrieved: List[RetrievedChunk] = []

    def initialize(self, force_reindex: bool = False) -> bool:
        ingestor = Ingestor(
            IngestConfig(
                data_dir=self.data_dir,
                index_dir=self.index_dir,
                embedding_model=self.embedding_model,
            )
        )
        reindexed = ingestor.build_or_load_index(force_reindex=force_reindex)
        self.index, self.chunks = load_index_and_metadata(self.index_dir)
        return reindexed

    def answer(self, question: str) -> Tuple[str, List[RetrievedChunk]]:
        if self.index is None or not self.chunks:
            raise RuntimeError("Index is not loaded. Run initialization first.")

        retrieved = self._retrieve(question)
        self.last_retrieved = retrieved

        if not retrieved:
            return FALLBACK_ANSWER, []

        prompt = self._build_prompt(question, retrieved)
        llm_answer = self._call_ollama(prompt)

        answer = llm_answer.strip() if llm_answer else FALLBACK_ANSWER
        if not answer:
            answer = FALLBACK_ANSWER
        if answer != FALLBACK_ANSWER and not self._has_valid_citation(answer, retrieved):
            answer = FALLBACK_ANSWER
        return answer, retrieved

    def _retrieve(self, question: str) -> List[RetrievedChunk]:
        query = self.embedder.encode(
            [question],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        query = np.asarray(query, dtype=np.float32)

        k = min(self.top_k, len(self.chunks))
        scores, idxs = self.index.search(query, k)  # type: ignore[union-attr]

        results: List[RetrievedChunk] = []
        for score, idx in zip(scores[0], idxs[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue
            results.append(RetrievedChunk(chunk=self.chunks[idx], score=float(score)))
        return results

    def _build_prompt(self, question: str, retrieved: List[RetrievedChunk]) -> str:
        context_lines: List[str] = []
        for item in retrieved:
            c = item.chunk
            context_lines.append(f"[{c.filename}:{c.chunk_id}] {c.text}")

        context_text = "\n\n".join(context_lines)
        return (
            "You are a strict retrieval QA assistant. "
            "Answer using only the CONTEXT below. "
            "If the answer is not present in the context, reply exactly: "
            f"\"{FALLBACK_ANSWER}\". "
            "Cite supporting sources inline as [filename:chunk_id].\n\n"
            f"CONTEXT:\n{context_text}\n\n"
            f"QUESTION: {question}\n"
            "ANSWER:"
        )

    def _call_ollama(self, prompt: str) -> str:
        url = "http://localhost:11434/api/generate"
        payload = {
            "model": self.ollama_model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.0,
            },
        }

        try:
            response = requests.post(url, json=payload, timeout=120)
        except requests.RequestException as exc:
            raise RuntimeError(
                "Could not connect to Ollama at http://localhost:11434. "
                "Start Ollama and ensure the model is pulled."
            ) from exc

        if response.status_code != 200:
            raise RuntimeError(
                f"Ollama request failed ({response.status_code}): {response.text.strip()}"
            )

        data = response.json()
        return str(data.get("response", "")).strip()

    def _has_valid_citation(
        self, answer: str, retrieved: List[RetrievedChunk]
    ) -> bool:
        valid_refs = {
            f"{item.chunk.filename}:{item.chunk.chunk_id}" for item in retrieved
        }
        found_refs = set(re.findall(r"\[([^\[\]]+:\d+)\]", answer))
        return any(ref in valid_refs for ref in found_refs)
