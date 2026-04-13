"""Embedding generation service using sentence-transformers."""

import hashlib
import logging
from dataclasses import dataclass
from typing import Optional

from sentence_transformers import SentenceTransformer

from gsift.core.config import EmbeddingConfig

logger = logging.getLogger(__name__)

# Model dimension lookup (avoid loading model just for dimensions).
# OpenAI API-based models are included so migrate-embeddings can plan the
# migration without loading the model.  Actual embedding calls for those
# models require the OPENAI_API_KEY env var and a compatible embedder.
MODEL_DIMENSIONS = {
    "sentence-transformers/all-MiniLM-L6-v2": 384,
    "sentence-transformers/all-mpnet-base-v2": 768,
    "sentence-transformers/multi-qa-MiniLM-L6-dot-v1": 384,
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
}


@dataclass
class EmbeddingResult:
    """Result of embedding generation."""

    file_id: str
    embedding: list[float]
    content_hash: str
    success: bool
    error: Optional[str] = None


class EmbeddingService:
    """Generate embeddings from file metadata and summaries.

    Uses sentence-transformers for local, free embedding generation.
    Composes embedding input from path + name + summary.
    Tracks content hash for change detection.
    """

    def __init__(self, config: EmbeddingConfig) -> None:
        """Initialize embedding service.

        Args:
            config: Embedding configuration with model, batch_size, device
        """
        self._config = config
        self._model: Optional[SentenceTransformer] = None

    @property
    def model(self) -> SentenceTransformer:
        """Lazy-load the embedding model.

        First call downloads model if not cached (~90MB for MiniLM).
        """
        if self._model is None:
            logger.info(f"Loading embedding model: {self._config.model}")
            self._model = SentenceTransformer(
                self._config.model,
                device=self._config.device,
            )
            logger.info(f"Model loaded on device: {self._model.device}")
        return self._model

    @property
    def dimensions(self) -> int:
        """Get embedding dimensions for the model."""
        if self._config.model in MODEL_DIMENSIONS:
            return MODEL_DIMENSIONS[self._config.model]
        return self.model.get_sentence_embedding_dimension()

    def compose_text(self, path: str, name: str, summary: str) -> str:
        """Compose embedding input text from file metadata.

        Format: path\nname\nsummary
        Full path included per CONTEXT.md decision.

        Args:
            path: Full folder path (e.g., "/Projects/2024/Reports")
            name: Filename (e.g., "Q4_Summary.docx")
            summary: LLM-generated summary

        Returns:
            Combined text for embedding
        """
        return f"{path}\n{name}\n{summary}"

    def compute_hash(self, text: str) -> str:
        """Compute SHA256 hash of text for change detection.

        Args:
            text: Text to hash

        Returns:
            Hex digest (64 chars)
        """
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def embed_one(
        self,
        file_id: str,
        path: str,
        name: str,
        summary: str,
        existing_hash: Optional[str] = None,
    ) -> EmbeddingResult:
        """Generate embedding for a single file.

        Args:
            file_id: File identifier
            path: Full folder path
            name: Filename
            summary: LLM-generated summary
            existing_hash: Previous content hash (skip if unchanged)

        Returns:
            EmbeddingResult with embedding vector
        """
        if not summary or not summary.strip():
            return EmbeddingResult(
                file_id=file_id,
                embedding=[],
                content_hash="",
                success=False,
                error="Empty summary",
            )

        try:
            text = self.compose_text(path, name, summary)
            content_hash = self.compute_hash(text)

            # Skip if hash unchanged (unless force)
            if existing_hash and existing_hash == content_hash:
                return EmbeddingResult(
                    file_id=file_id,
                    embedding=[],
                    content_hash=content_hash,
                    success=False,
                    error="Content unchanged (hash match)",
                )

            embedding = self.model.encode(
                text,
                convert_to_numpy=True,
            ).tolist()

            return EmbeddingResult(
                file_id=file_id,
                embedding=embedding,
                content_hash=content_hash,
                success=True,
            )
        except Exception as e:
            return EmbeddingResult(
                file_id=file_id,
                embedding=[],
                content_hash="",
                success=False,
                error=str(e),
            )

    def embed_batch(
        self,
        items: list[tuple[str, str, str, str, Optional[str]]],
    ) -> list[EmbeddingResult]:
        """Generate embeddings for multiple files.

        Args:
            items: List of (file_id, path, name, summary, existing_hash) tuples

        Returns:
            List of EmbeddingResult objects
        """
        results: list[EmbeddingResult] = []
        texts: list[str] = []
        valid_items: list[tuple[str, str]] = []  # (file_id, content_hash)

        # Prepare batch - filter invalid and unchanged
        for file_id, path, name, summary, existing_hash in items:
            if not summary or not summary.strip():
                results.append(
                    EmbeddingResult(
                        file_id=file_id,
                        embedding=[],
                        content_hash="",
                        success=False,
                        error="Empty summary",
                    )
                )
                continue

            text = self.compose_text(path, name, summary)
            content_hash = self.compute_hash(text)

            # Skip unchanged
            if existing_hash and existing_hash == content_hash:
                results.append(
                    EmbeddingResult(
                        file_id=file_id,
                        embedding=[],
                        content_hash=content_hash,
                        success=False,
                        error="Content unchanged (hash match)",
                    )
                )
                continue

            texts.append(text)
            valid_items.append((file_id, content_hash))

        if not texts:
            return results

        try:
            # Batch encode
            embeddings = self.model.encode(
                texts,
                batch_size=self._config.batch_size,
                show_progress_bar=len(texts) > 10,
                convert_to_numpy=True,
            )

            # Build results
            for i, (file_id, content_hash) in enumerate(valid_items):
                results.append(
                    EmbeddingResult(
                        file_id=file_id,
                        embedding=embeddings[i].tolist(),
                        content_hash=content_hash,
                        success=True,
                    )
                )

        except Exception as e:
            # If batch fails, return error for all valid items
            for file_id, content_hash in valid_items:
                results.append(
                    EmbeddingResult(
                        file_id=file_id,
                        embedding=[],
                        content_hash="",
                        success=False,
                        error=str(e),
                    )
                )

        return results
