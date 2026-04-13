"""In-memory BM25 index built from stored extracted text.

Rebuilt on demand from SQLite — no persistence required.
Used by Searcher for keyword and hybrid search modes.
"""

import re
from typing import Optional

from rank_bm25 import BM25Okapi


def _tokenize(text: str) -> list[str]:
    """Lowercase word tokenizer.

    Extracts alphanumeric tokens (including Unicode word chars) and lowercases
    them.  Simple split-on-whitespace would miss punctuation boundaries; this
    regex is fast enough for the in-memory corpus sizes we expect.

    Args:
        text: Raw document or query text.

    Returns:
        List of lowercase token strings.
    """
    return re.findall(r"\w+", text.lower())


class BM25Index:
    """In-memory BM25 index over the gsift document corpus.

    Build once from (file_id, text) pairs, then query repeatedly.  The index
    is intentionally stateless — callers rebuild it whenever the corpus changes
    (e.g. after a new embed run).

    Attributes:
        _bm25: Underlying BM25Okapi model, None until build() is called.
        _file_ids: Parallel list of file IDs matching the corpus position.
    """

    def __init__(self) -> None:
        self._bm25: Optional[BM25Okapi] = None
        self._file_ids: list[str] = []

    # ------------------------------------------------------------------
    # Building
    # ------------------------------------------------------------------

    def build(self, corpus: list[tuple[str, str]]) -> None:
        """Build the BM25 index from (file_id, document_text) pairs.

        Calling build() again replaces the previous index.  An empty corpus
        leaves the index in an un-built state so that search() returns [].

        Args:
            corpus: List of (file_id, text) tuples.  Text is typically
                extracted_text + summary concatenated by the metadata store.
        """
        if not corpus:
            self._bm25 = None
            self._file_ids = []
            return

        self._file_ids = [fid for fid, _ in corpus]
        tokenized = [_tokenize(text) for _, text in corpus]
        self._bm25 = BM25Okapi(tokenized)

    # ------------------------------------------------------------------
    # Querying
    # ------------------------------------------------------------------

    @property
    def is_built(self) -> bool:
        """True when the index has been built with at least one document."""
        return self._bm25 is not None and len(self._file_ids) > 0

    def search(self, query: str, n_results: int) -> list[dict]:
        """Return the top-n documents by BM25 score.

        Results are sorted descending by BM25 score.  Documents with a score
        of zero (no term overlap with the query) are excluded.

        Args:
            query: Raw query string — tokenized with the same function used
                during indexing.
            n_results: Maximum number of results to return.

        Returns:
            List of dicts with keys 'file_id' and 'bm25_score'.  Empty list
            when the index is not built or query has no tokens.
        """
        if not self.is_built:
            return []
        tokens = _tokenize(query)
        if not tokens:
            return []

        assert self._bm25 is not None  # guarded by is_built check above
        scores = self._bm25.get_scores(tokens)

        # Sort corpus indices by score descending; slice to n_results
        sorted_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        results: list[dict] = []
        for idx in sorted_indices[:n_results]:
            if scores[idx] <= 0.0:
                break  # All remaining have zero overlap — stop early
            results.append({"file_id": self._file_ids[idx], "bm25_score": float(scores[idx])})
        return results
