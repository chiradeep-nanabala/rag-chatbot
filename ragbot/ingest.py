from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Tuple

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

try:
    from pypdf import PdfReader
except Exception:  # pragma: no cover - optional at runtime
    PdfReader = None  # type: ignore[assignment]


SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf"}


@dataclass
class Chunk:
    text: str
    filename: str
    chunk_id: int


@dataclass
class IngestConfig:
    data_dir: Path
    index_dir: Path
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    chunk_size: int = 800
    chunk_overlap: int = 150


class Ingestor:
    def __init__(self, config: IngestConfig) -> None:
        self.config = config
        self.config.index_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.config.index_dir / "manifest.json"
        self.meta_path = self.config.index_dir / "chunks.json"
        self.faiss_path = self.config.index_dir / "index.faiss"

    def build_or_load_index(self, force_reindex: bool = False) -> bool:
        """
        Returns True when a reindex happened, otherwise False when existing index is reused.
        """
        if not self.config.data_dir.exists():
            raise FileNotFoundError(f"Data folder not found: {self.config.data_dir}")

        documents = self._load_documents(self.config.data_dir)
        if not documents:
            raise ValueError(
                f"No supported documents found in {self.config.data_dir}. "
                "Add .txt, .md, or .pdf files."
            )

        current_manifest = self._compute_manifest(documents)
        if (
            not force_reindex
            and self.faiss_path.exists()
            and self.meta_path.exists()
            and self.manifest_path.exists()
        ):
            saved_manifest = self._load_manifest()
            if saved_manifest == current_manifest:
                return False

        chunks = self._chunk_documents(documents)
        if not chunks:
            raise ValueError("Chunking produced no content. Check your input files.")

        model = SentenceTransformer(self.config.embedding_model)
        vectors = model.encode(
            [chunk.text for chunk in chunks],
            convert_to_numpy=True,
            show_progress_bar=True,
            normalize_embeddings=True,
        )

        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2:
            raise RuntimeError("Embedding model returned unexpected shape.")

        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        faiss.write_index(index, str(self.faiss_path))

        metadata = [asdict(chunk) for chunk in chunks]
        self.meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        self.manifest_path.write_text(
            json.dumps(current_manifest, indent=2), encoding="utf-8"
        )
        return True

    def _load_documents(self, data_dir: Path) -> Dict[str, str]:
        docs: Dict[str, str] = {}
        for path in sorted(data_dir.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue
            content = self._read_document(path)
            if content.strip():
                docs[path.name] = content
        return docs

    def _read_document(self, path: Path) -> str:
        suffix = path.suffix.lower()
        if suffix in {".txt", ".md"}:
            return path.read_text(encoding="utf-8", errors="ignore")

        if suffix == ".pdf":
            if PdfReader is None:
                raise RuntimeError(
                    "PDF support requires pypdf. Install dependencies from requirements.txt."
                )
            reader = PdfReader(str(path))
            pages = [page.extract_text() or "" for page in reader.pages]
            return "\n".join(pages)

        return ""

    def _chunk_documents(self, documents: Dict[str, str]) -> List[Chunk]:
        chunks: List[Chunk] = []
        step = self.config.chunk_size - self.config.chunk_overlap
        if step <= 0:
            raise ValueError("chunk_size must be greater than chunk_overlap")

        for filename, text in documents.items():
            clean_text = text.replace("\r\n", "\n").strip()
            chunk_id = 0
            for start in range(0, len(clean_text), step):
                end = start + self.config.chunk_size
                chunk_text = clean_text[start:end].strip()
                if chunk_text:
                    chunks.append(Chunk(text=chunk_text, filename=filename, chunk_id=chunk_id))
                    chunk_id += 1
                if end >= len(clean_text):
                    break
        return chunks

    def _compute_manifest(self, docs: Dict[str, str]) -> Dict[str, object]:
        files: List[Dict[str, str]] = []
        for filename, text in sorted(docs.items()):
            digest = hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()
            files.append({"filename": filename, "sha256": digest})

        return {
            "embedding_model": self.config.embedding_model,
            "chunk_size": self.config.chunk_size,
            "chunk_overlap": self.config.chunk_overlap,
            "files": files,
        }

    def _load_manifest(self) -> Dict[str, object]:
        return json.loads(self.manifest_path.read_text(encoding="utf-8"))


def load_index_and_metadata(index_dir: Path) -> Tuple[faiss.Index, List[Chunk]]:
    faiss_path = index_dir / "index.faiss"
    meta_path = index_dir / "chunks.json"

    if not faiss_path.exists() or not meta_path.exists():
        raise FileNotFoundError(
            f"Index files not found in {index_dir}. Run indexing first."
        )

    index = faiss.read_index(str(faiss_path))
    raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    chunks = [Chunk(**item) for item in raw_meta]

    if index.ntotal != len(chunks):
        raise RuntimeError(
            "Index and metadata are out of sync. Run /reindex to rebuild."
        )

    return index, chunks
