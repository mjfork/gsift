"""Search orchestration with semantic matching and permission filtering."""

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

from gsift.embedding import EmbeddingService
from gsift.search.bm25_index import BM25Index
from gsift.search.permission_filter import (
    can_access_file,
    extract_user_domain,
)

from gsift.search.query_parser import (
    extract_date_filters,
    extract_negated_terms,
    extract_owner_filters,
    parse_query,
)
from gsift.storage.metadata import SQLiteMetadataStore
from gsift.storage.vectors import ChromaVectorStore

logger = logging.getLogger(__name__)

# RRF constant from the original paper (Cormack et al., 2009)
_RRF_K = 60

# How many extra candidates to fetch from each sub-index before permission
# filtering, to ensure we have enough valid results after filtering.
_FETCH_MULTIPLIER = 3


@dataclass
class SearchResult:
    """Single search result with metadata and score.

    Attributes:
        file_id: Google Drive file ID
        name: File name
        path: Full folder path
        mime_type: MIME type
        web_view_link: URL to view file in Drive
        summary: LLM-generated summary (if requested)
        score: Relevance score 0.0-1.0 (higher = more relevant)
        created_time: When file was created in Drive (UTC)
        modified_time: When file was last modified (UTC)
        size_bytes: File size in bytes (None for Google Docs types)
    """
    file_id: str
    name: str
    path: str
    mime_type: str
    web_view_link: Optional[str]
    summary: Optional[str]
    score: float
    created_time: Optional[datetime] = None
    modified_time: Optional[datetime] = None
    size_bytes: Optional[int] = None


def distance_to_score(distance: float) -> float:
    """Convert ChromaDB cosine distance to similarity score.

    ChromaDB with cosine space returns distance (0 = identical, 2 = opposite).
    Convert to score (1.0 = most similar, 0.0 = least similar).

    Args:
        distance: ChromaDB distance value

    Returns:
        Score in range 0.0-1.0
    """
    # Clamp to valid range for edge cases
    return max(0.0, min(1.0, 1.0 - distance))


# MIME type shortcuts for filter expansion
_MIME_TYPE_SHORTCUTS = {
    "doc": "application/vnd.google-apps.document",
    "sheet": "application/vnd.google-apps.spreadsheet",
    "slide": "application/vnd.google-apps.presentation",
    "pdf": "application/pdf",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}


class Searcher:
    """Semantic, keyword, and hybrid search with permission filtering.

    Supports three search modes selected via the ``search_mode`` parameter:

    ``vector`` (default)
        Pure vector (cosine) search via ChromaDB.  Scores are
        ``1 - cosine_distance`` in the range [0, 1].  Backward-compatible
        default — behaviour unchanged from previous versions.

    ``keyword``
        Pure keyword search via an in-memory BM25 index built from
        ``extracted_text`` and ``summary`` stored in the metadata database.
        Scores are BM25 values normalised to [0, 1] relative to the highest
        scoring document in the result set.

    ``hybrid``
        Combines vector and BM25 rankings with Reciprocal Rank Fusion (RRF):
        ``score = Σ 1 / (k + rank_i)`` where k=60 (standard constant).  RRF
        scores are normalised to [0, 1] relative to the top-ranked document
        across both sub-indices.  Permission filtering runs **after** RRF
        merging so that rank skew from early filtering is avoided.

    The BM25 index is built lazily on first use and cached for the lifetime of
    the ``Searcher`` instance.  It is rebuilt from the metadata store each time
    ``rebuild_bm25_index()`` is called explicitly.

    Orchestrates:
    1. Query parsing (extract inline filters)
    2. Query embedding (same model as documents)
    3. Vector similarity search (ChromaDB)
    4. BM25 keyword search (in-memory, lazy-built)
    5. RRF score fusion (hybrid mode)
    6. Permission filtering (always after ranking)
    7. Result enrichment from metadata
    """

    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_store: ChromaVectorStore,
        metadata_store: SQLiteMetadataStore,
    ):
        """Initialize searcher.

        Args:
            embedding_service: For embedding query text
            vector_store: ChromaDB for vector search
            metadata_store: SQLite for file metadata and permissions
        """
        self.embedding_service = embedding_service
        self.vector_store = vector_store
        self.metadata_store = metadata_store
        self._bm25_index: Optional[BM25Index] = None

    # ------------------------------------------------------------------
    # BM25 index management
    # ------------------------------------------------------------------

    def rebuild_bm25_index(self) -> BM25Index:
        """Build (or rebuild) the BM25 index from the metadata store.

        Reads all files with extracted text or summaries and builds an
        in-memory BM25Okapi index.  Call this after a new embed/process run to
        pick up newly indexed documents.

        Returns:
            The freshly built BM25Index instance.
        """
        idx = BM25Index()
        corpus = self.metadata_store.get_corpus_texts()
        idx.build(corpus)
        self._bm25_index = idx
        return idx

    def _get_bm25_index(self) -> BM25Index:
        """Return the cached BM25 index, building it on first access."""
        if self._bm25_index is None:
            self.rebuild_bm25_index()
        assert self._bm25_index is not None
        return self._bm25_index

    # ------------------------------------------------------------------
    # Public search entry point
    # ------------------------------------------------------------------

    def search(
        self,
        query: str,
        user_email: str,
        limit: int = 25,
        offset: int = 0,
        folder: Optional[str] = None,
        include_summary: bool = False,
        filters: Optional[dict[str, str]] = None,
        search_mode: str = "vector",
    ) -> list[SearchResult]:
        """Execute search with permission filtering.

        Args:
            query: Natural language search query (may include inline filters)
            user_email: Authenticated user's email for permission filtering
            limit: Maximum results to return (default 25)
            offset: Number of results to skip (default 0 for first page)
            folder: Optional folder path prefix for scoped search
            include_summary: Include summary in results
            filters: Additional metadata filters (type, owner, etc.)
            search_mode: One of ``"vector"`` (default), ``"keyword"``, or
                ``"hybrid"``.  ``"vector"`` is backward-compatible with
                previous behaviour.

        Returns:
            List of SearchResult objects, sorted by relevance (highest first)
        """
        # Parse inline filters from query (returns AST + backward-compat fields)
        parsed = parse_query(query)

        # Combine CLI filters with inline filters (inline takes precedence)
        combined_filters = {**(filters or {}), **parsed.filters}

        # Add folder filter if specified
        if folder:
            combined_filters["folder"] = folder

        # Extract AST-derived post-retrieval constraints
        negated_terms = extract_negated_terms(parsed.ast)
        date_filters = extract_date_filters(parsed.ast)
        owner_filter = extract_owner_filters(parsed.ast)

        # Handle filter-only search (empty semantic query)
        if not parsed.text.strip():
            return self._filter_only_search(
                user_email, limit, offset, combined_filters, include_summary,
                negated_terms=negated_terms,
                date_filters=date_filters,
                owner_filter=owner_filter,
            )

        if search_mode == "keyword":
            return self._keyword_search(
                parsed.text, user_email, limit, offset, include_summary,
                negated_terms=negated_terms,
                date_filters=date_filters,
                owner_filter=owner_filter,
                type_filter=combined_filters.get("type"),
            )

        if search_mode == "hybrid":
            return self._hybrid_search(
                parsed.text, user_email, limit, offset, combined_filters, include_summary,
                negated_terms=negated_terms,
                date_filters=date_filters,
                owner_filter=owner_filter,
            )

        # Default: pure vector search (search_mode == "vector")
        return self._vector_search(
            parsed.text, user_email, limit, offset, combined_filters, include_summary,
            negated_terms=negated_terms,
            date_filters=date_filters,
            owner_filter=owner_filter,
        )

    # ------------------------------------------------------------------
    # Search mode implementations
    # ------------------------------------------------------------------

    def _vector_search(
        self,
        text: str,
        user_email: str,
        limit: int,
        offset: int,
        combined_filters: dict[str, str],
        include_summary: bool,
        negated_terms: Optional[list[str]] = None,
        date_filters: Optional[dict[str, str]] = None,
        owner_filter: Optional[dict[str, str]] = None,
    ) -> list[SearchResult]:
        """Pure vector (cosine) search — original implementation."""
        query_embedding = self.embedding_service.model.encode(
            text,
            convert_to_numpy=True,
        ).tolist()

        filter_where = self._build_where_clause(combined_filters)
        perm_where = self._build_permission_where(user_email)
        where = self._and_where(filter_where, perm_where)

        vector_results = self.vector_store.query(
            embedding=query_embedding,
            n_results=(limit + offset) * _FETCH_MULTIPLIER,
            where=where,
        )

        return self._process_results(
            vector_results, user_email, limit, offset, include_summary,
            negated_terms=negated_terms,
            date_filters=date_filters,
            owner_filter=owner_filter,
            type_filter=combined_filters.get("type"),
        )

    def _keyword_search(
        self,
        text: str,
        user_email: str,
        limit: int,
        offset: int,
        include_summary: bool,
        negated_terms: Optional[list[str]] = None,
        date_filters: Optional[dict[str, str]] = None,
        owner_filter: Optional[dict[str, str]] = None,
        type_filter: Optional[str] = None,
    ) -> list[SearchResult]:
        """Pure BM25 keyword search.

        NOTE (M2.3): BM25 operates on an in-memory index with no ChromaDB
        interaction, so the permission where-clause pre-filter does NOT apply
        here.  Permission enforcement falls through to the SQLite post-check
        in ``_process_results()``.  This is a documented asymmetry — do not
        silently remove the post-check from this path.
        """
        idx = self._get_bm25_index()
        raw = idx.search(text, n_results=(limit + offset) * _FETCH_MULTIPLIER)

        # Normalise BM25 scores to [0, 1]
        scored = _normalise_scores(raw, score_key="bm25_score")

        return self._process_results(
            scored, user_email, limit, offset, include_summary,
            negated_terms=negated_terms,
            date_filters=date_filters,
            owner_filter=owner_filter,
            type_filter=type_filter,
        )

    def _hybrid_search(
        self,
        text: str,
        user_email: str,
        limit: int,
        offset: int,
        combined_filters: dict[str, str],
        include_summary: bool,
        negated_terms: Optional[list[str]] = None,
        date_filters: Optional[dict[str, str]] = None,
        owner_filter: Optional[dict[str, str]] = None,
    ) -> list[SearchResult]:
        """BM25 + vector search fused with RRF, permission filter applied after."""
        fetch_n = (limit + offset) * _FETCH_MULTIPLIER

        # --- Vector leg ---
        query_embedding = self.embedding_service.model.encode(
            text,
            convert_to_numpy=True,
        ).tolist()
        filter_where = self._build_where_clause(combined_filters)
        perm_where = self._build_permission_where(user_email)
        where = self._and_where(filter_where, perm_where)
        vector_results = self.vector_store.query(
            embedding=query_embedding,
            n_results=fetch_n,
            where=where,
        )

        # --- BM25 leg ---
        idx = self._get_bm25_index()
        bm25_results = idx.search(text, n_results=fetch_n)

        # --- RRF fusion ---
        merged = _rrf_merge(vector_results, bm25_results, k=_RRF_K)

        # Normalise RRF scores to [0, 1] so SearchResult.score stays in spec
        normalised = _normalise_scores(merged, score_key="score")

        # Permission filter runs on the merged list (not per-sub-index)
        return self._process_results(
            normalised, user_email, limit, offset, include_summary,
            negated_terms=negated_terms,
            date_filters=date_filters,
            owner_filter=owner_filter,
            type_filter=combined_filters.get("type"),
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _process_results(
        self,
        candidates: list[dict],
        user_email: str,
        limit: int,
        offset: int,
        include_summary: bool,
        negated_terms: Optional[list[str]] = None,
        date_filters: Optional[dict[str, str]] = None,
        owner_filter: Optional[dict[str, str]] = None,
        type_filter: Optional[str] = None,
    ) -> list[SearchResult]:
        """Apply permission filter, AST post-filters, offset, and metadata enrichment.

        Accepts candidates with either a pre-computed ``score`` key or a
        ``distance`` key (legacy vector path).  If ``score`` is present it is
        used directly; otherwise ``distance_to_score(distance)`` is used.

        Post-retrieval filters applied (in order after permission check):
            negated_terms:  exclude documents whose name/path/summary contain
                            any of the listed terms (case-insensitive).
            date_filters:   exclude documents outside created_after /
                            created_before / modified_after / modified_before
                            date bounds (ISO 8601 date strings).
            owner_filter:   include only documents where at least one
                            permission entry has an email_address matching the
                            owner/author filter value (substring match).
            type_filter:    include only documents whose mime_type matches one
                            of the comma-separated type values (shortcuts like
                            ``pdf``, ``doc`` are expanded via
                            ``_MIME_TYPE_SHORTCUTS``).
        """
        results: list[SearchResult] = []
        user_domain = extract_user_domain(user_email)
        skipped = 0  # Track skipped results for offset

        # Observability: count candidates that lack permission metadata.
        # These slipped past the ChromaDB pre-filter (edge case: partial
        # migration or documents embedded before M2.3).  The SQLite post-check
        # below remains authoritative regardless, but we emit a structured
        # warning so operators know to run `gsift embed --migrate-permissions`.
        unmigrated = sum(
            1 for c in candidates
            if "perm_metadata_version" not in (c.get("metadata") or {})
        )
        if unmigrated:
            logger.warning(
                "permission_prefilter_skipped",
                extra={"reason": "unmigrated_docs", "count": unmigrated},
            )

        for item in candidates:
            file_id = item["file_id"]

            # Score resolution: pre-computed score takes precedence over distance
            if "score" in item:
                score = float(item["score"])
            else:
                score = distance_to_score(item.get("distance", 0.0))

            # Get file data with permissions (now includes summary field)
            file_data = self.metadata_store.get_file_with_permissions(file_id)
            if not file_data:
                continue

            # Permission check
            permissions = file_data.get("permissions", [])
            if not can_access_file(user_email, user_domain, permissions):
                continue

            # --- Negation filter ---
            if negated_terms:
                name = (file_data.get("name") or "").lower()
                path = (file_data.get("path") or "").lower()
                summary = (file_data.get("summary") or "").lower()
                doc_text = f"{name} {path} {summary}"
                if any(t in doc_text for t in negated_terms):
                    continue

            # --- Date filter ---
            if date_filters:
                if not _passes_date_filter(file_data, date_filters):
                    continue

            # --- Owner/author filter ---
            if owner_filter:
                wanted = owner_filter.get("owner") or owner_filter.get("author")
                if wanted and not _has_permission_match(permissions, wanted):
                    continue

            # --- MIME type filter ---
            if type_filter:
                allowed_mimes = {
                    _MIME_TYPE_SHORTCUTS.get(t.strip().lower(), t.strip())
                    for t in type_filter.split(",")
                }
                if file_data.get("mime_type") not in allowed_mimes:
                    continue

            # Handle offset - skip first N valid results
            if skipped < offset:
                skipped += 1
                continue

            results.append(SearchResult(
                file_id=file_id,
                name=file_data.get("name", ""),
                path=file_data.get("path", ""),
                mime_type=file_data.get("mime_type", ""),
                web_view_link=file_data.get("web_view_link"),
                summary=file_data.get("summary") if include_summary else None,
                score=score,
                created_time=file_data.get("created_time"),
                modified_time=file_data.get("modified_time"),
                size_bytes=file_data.get("size_bytes"),
            ))

            if len(results) >= limit:
                break

        return results

    def _filter_only_search(
        self,
        user_email: str,
        limit: int,
        offset: int,
        filters: dict[str, str],
        include_summary: bool,
        negated_terms: Optional[list[str]] = None,
        date_filters: Optional[dict[str, str]] = None,
        owner_filter: Optional[dict[str, str]] = None,
    ) -> list[SearchResult]:
        """Handle search with only filters (no semantic query).

        When query text is empty after filter extraction, return all
        results matching filters without semantic ranking.
        """
        # For filter-only, query all vectors (no embedding needed)
        where = self._build_where_clause(filters)

        # Get all matching vectors (use a larger limit since no semantic ranking)
        vector_results = self.vector_store.query(
            embedding=[0.0] * self.embedding_service.dimensions,  # Dummy embedding
            n_results=(limit + offset) * 5,
            where=where,
        )

        # Process with permission and AST post-filtering
        results = self._process_results(
            vector_results, user_email, limit, offset, include_summary,
            negated_terms=negated_terms,
            date_filters=date_filters,
            owner_filter=owner_filter,
            type_filter=filters.get("type"),
        )

        # For filter-only, set score to 1.0 (all equally relevant)
        for r in results:
            r.score = 1.0

        return results

    def _build_where_clause(self, filters: dict[str, str]) -> Optional[dict]:
        """Build ChromaDB where clause from filters."""
        if not filters:
            return None

        conditions = []

        for key, value in filters.items():
            if key == "type":
                # Expand type shortcuts
                mime_type = _MIME_TYPE_SHORTCUTS.get(value.lower(), value)
                # Note: ChromaDB metadata uses what we stored during embedding
                # We need to query file metadata separately for this
                # For now, skip type filter in vector query (filter post-retrieval)
                continue

            if key == "folder":
                # Folder filter: match path prefix
                # ChromaDB where supports $contains for substring
                conditions.append({"path": {"$contains": value}})

            # Add more filter mappings as needed

        if not conditions:
            return None

        if len(conditions) == 1:
            return conditions[0]

        return {"$and": conditions}

    def _build_permission_where(self, user_email: str) -> dict:
        """Build a ChromaDB ``$or`` clause for permission pre-filtering.

        Only migrated documents (those with ``perm_metadata_version`` set at
        embed time) are reliably matched.  Un-migrated docs lack
        ``allowed_everyone`` / ``allowed_domains`` / ``allowed_users`` and are
        excluded by ChromaDB (fail-closed / secure).

        The caller MUST retain the SQLite ``can_access_file()`` post-check as
        defence-in-depth until all docs have been migrated with
        ``gsift embed --migrate-permissions``.

        Args:
            user_email: Authenticated user's lower-cased email address.

        Returns:
            ChromaDB ``$or`` clause dict.
        """
        user_email_lower = user_email.lower()
        user_domain = extract_user_domain(user_email)

        conditions: list[dict] = [
            {"allowed_everyone": {"$eq": True}},
            {"allowed_users": {"$contains": f",{user_email_lower},"}},
        ]
        if user_domain:
            conditions.append(
                {"allowed_domains": {"$contains": f",{user_domain.lower()},"}}
            )

        return {"$or": conditions}

    @staticmethod
    def _and_where(
        a: Optional[dict], b: Optional[dict]
    ) -> Optional[dict]:
        """Combine two ChromaDB where clauses with ``$and``.

        Returns ``None`` when both inputs are ``None``; returns the non-None
        clause when only one is provided; otherwise wraps both in ``$and``.
        """
        if a is None:
            return b
        if b is None:
            return a
        return {"$and": [a, b]}


# ------------------------------------------------------------------
# Module-level helpers (pure functions — easy to test in isolation)
# ------------------------------------------------------------------

def _parse_iso_date(date_str: str) -> Optional[datetime]:
    """Parse an ISO 8601 date string to a timezone-aware datetime.

    Accepts both date-only (``2025-01-01``) and full datetime strings.
    Returns None on parse failure (graceful degradation).
    """
    try:
        dt = datetime.fromisoformat(date_str)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except ValueError:
        logger.warning("searcher: could not parse date filter value %r; skipping", date_str)
        return None


def _passes_date_filter(file_data: dict, date_filters: dict[str, str]) -> bool:
    """Return True if the file satisfies all date filter constraints.

    Supported keys: created_after, created_before, modified_after, modified_before.
    An unparseable date value is ignored (treated as no constraint).
    A missing file timestamp is treated as passing the filter (no data = no exclusion).
    """
    created: Optional[datetime] = file_data.get("created_time")
    modified: Optional[datetime] = file_data.get("modified_time")

    # Ensure timestamps are timezone-aware for comparison
    if created is not None and created.tzinfo is None:
        created = created.replace(tzinfo=timezone.utc)
    if modified is not None and modified.tzinfo is None:
        modified = modified.replace(tzinfo=timezone.utc)

    for field, value in date_filters.items():
        threshold = _parse_iso_date(value)
        if threshold is None:
            continue  # Bad value — skip constraint

        if field == "created_after":
            if created is not None and created < threshold:
                return False
        elif field == "created_before":
            if created is not None and created > threshold:
                return False
        elif field == "modified_after":
            if modified is not None and modified < threshold:
                return False
        elif field == "modified_before":
            if modified is not None and modified > threshold:
                return False

    return True


def _has_permission_match(permissions: list[dict], wanted: str) -> bool:
    """Return True if any permission entry's email_address contains ``wanted``.

    Case-insensitive substring match so ``owner:alice`` matches
    ``alice@example.com``.
    """
    wanted_lower = wanted.lower()
    for perm in permissions:
        email = (perm.get("email_address") or "").lower()
        if email and wanted_lower in email:
            return True
    return False


def _rrf_merge(
    vector_results: list[dict],
    bm25_results: list[dict],
    k: int = _RRF_K,
) -> list[dict]:
    """Merge two ranked lists using Reciprocal Rank Fusion.

    ``score = Σ 1 / (k + rank_i)`` where rank is 1-indexed and k=60 is the
    standard constant from Cormack, Clarke & Buettcher (2009).

    A file_id that appears in only one list still receives a contribution from
    that list alone; files in both lists are boosted by both contributions.

    Permission filtering is intentionally NOT applied here — it must run on
    the merged list to avoid skewing ranks by filtering per sub-index.

    Args:
        vector_results: Ranked vector search results (sorted best-first).
            Each entry must have a ``file_id`` key.
        bm25_results: Ranked BM25 results (sorted best-first).
            Each entry must have a ``file_id`` key.
        k: RRF constant (default 60).

    Returns:
        List of ``{file_id, score}`` dicts sorted by RRF score (highest first).
    """
    rrf_scores: dict[str, float] = {}

    for rank, vr in enumerate(vector_results, start=1):
        fid = vr["file_id"]
        rrf_scores[fid] = rrf_scores.get(fid, 0.0) + 1.0 / (k + rank)

    for rank, br in enumerate(bm25_results, start=1):
        fid = br["file_id"]
        rrf_scores[fid] = rrf_scores.get(fid, 0.0) + 1.0 / (k + rank)

    merged = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
    return [{"file_id": fid, "score": score} for fid, score in merged]


def _normalise_scores(candidates: list[dict], score_key: str) -> list[dict]:
    """Normalise scores to [0, 1] relative to the highest score.

    When the maximum score is zero (e.g. no BM25 hits) all scores become 0.0.

    Args:
        candidates: List of dicts, each containing ``score_key``.
        score_key: The dict key holding the score value.

    Returns:
        New list of dicts with ``score`` set to the normalised value.
        The original ``score_key`` is preserved alongside ``score``.
    """
    if not candidates:
        return []
    max_score = max(item[score_key] for item in candidates)
    if max_score == 0.0:
        return [{**item, "file_id": item["file_id"], "score": 0.0} for item in candidates]
    return [
        {**item, "file_id": item["file_id"], "score": item[score_key] / max_score}
        for item in candidates
    ]
