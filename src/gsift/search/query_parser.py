"""Extended query parser with AST for Boolean operators, phrases, and structured filters.

Supports:
- Boolean operators: AND, OR (uppercase explicit); implicit AND between terms
- Negation: -term or NOT term (excludes documents containing that term)
- Phrase search: "exact phrase" (treated as atomic BM25 phrase query)
- Date filters: created_after:2025-01-01, created_before:2026-01-01 (ISO 8601)
- Owner/author filter: owner:alice, author:alice
- Legacy inline filters: type:doc, folder:Finance, field:"quoted value"

The parser produces an AST consumed by the search pipeline:
- Positive terms/phrases → BM25 / vector embedding text
- Negated terms/phrases → post-retrieval exclusion filter
- Date/owner FilterNodes → post-retrieval metadata filter
- type/folder FilterNodes → ChromaDB where clause (legacy path)

Backward compatible: parse_query() still returns ParsedQuery with .text and
.filters populated so existing callers need no changes.
"""

import logging
import re
import warnings
from dataclasses import dataclass, field as dc_field
from typing import Optional, Union

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# AST node types
# ---------------------------------------------------------------------------

@dataclass
class TermNode:
    """Single search term, optionally negated."""
    term: str
    negated: bool = False


@dataclass
class PhraseNode:
    """Exact phrase match, optionally negated."""
    phrase: str
    negated: bool = False


@dataclass
class FilterNode:
    """Structured filter: field:value (e.g. type:pdf, owner:alice, created_after:2025-01-01)."""
    field: str
    value: str


@dataclass
class AndNode:
    """Conjunction (implicit or explicit AND) of child nodes."""
    operands: list  # list[ASTNode]


@dataclass
class OrNode:
    """Disjunction (explicit OR) of child nodes."""
    operands: list  # list[ASTNode]


# Union type alias for documentation purposes
ASTNode = Union[TermNode, PhraseNode, FilterNode, AndNode, OrNode]

# Filter fields treated as date predicates (applied to SQLite metadata)
_DATE_FIELDS = frozenset({"created_after", "created_before", "modified_after", "modified_before"})

# Filter fields treated as owner/author predicates (applied to permissions metadata)
_OWNER_FIELDS = frozenset({"owner", "author"})


# ---------------------------------------------------------------------------
# ParsedQuery — extended with AST; backward compatible
# ---------------------------------------------------------------------------

@dataclass
class ParsedQuery:
    """Parsed search query.

    Backward-compatible fields (always populated):
        text: Positive terms and phrases joined for semantic/BM25 search
        filters: Flat dict of all filter field→value pairs

    Extended field (populated by the AST parser):
        ast: Full parse tree; None for empty or trivially simple queries

    Examples:
        >>> parse_query("budget report type:doc")
        ParsedQuery(text="budget report", filters={"type": "doc"}, ast=...)

        >>> parse_query('folder:"Q4 Reports" revenue')
        ParsedQuery(text="revenue", filters={"folder": "Q4 Reports"}, ast=...)

        >>> parse_query("budget AND forecast OR revenue")
        ParsedQuery(text="budget forecast revenue", filters={}, ast=OrNode(...))
    """

    text: str
    filters: dict[str, str]
    ast: Optional[ASTNode] = None


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------

# Token type constants
_T_AND = "AND"
_T_OR = "OR"
_T_NOT = "NOT"
_T_NEG = "NEG"      # negation prefix '-' before next token
_T_PHRASE = "PHRASE"
_T_FILTER = "FILTER"
_T_TERM = "TERM"

# Tokenizer regex — alternatives are tried left to right; order matters.
#
# Group 1: filter with quoted value   field:"value with spaces"
# Group 2: filter field (for group 1)
# Group 3: filter quoted value (for group 1)
# Group 4: filter with unquoted value   field:value
# Group 5: filter field (for group 4)
# Group 6: filter unquoted value (for group 4)
# Group 7: bare quoted phrase   "exact phrase"
# Group 8: boolean keyword (AND | OR | NOT) — only at word boundary
# (no group): negation prefix '-' followed immediately by non-whitespace
# Group 9: generic term (any non-whitespace)
_TOKEN_PATTERN = re.compile(
    r'(\w+):"([^"]*)"'          # group 1+2: filter with quoted value
    r'|(\w+):(\S+)'             # group 3+4: filter with unquoted value
    r'|"([^"]*)"'               # group 5: bare quoted phrase
    r'|(AND|OR|NOT)(?=\s|$)'   # group 6: boolean keyword at word boundary
    r'|-(?=\S)'                 # no group: negation prefix
    r'|(\S+)'                   # group 7: generic term
)


def _tokenize(query: str) -> list[tuple[str, str]]:
    """Tokenize a query string into (type, value) pairs.

    Unrecognised patterns degrade to TERM tokens with a logged warning so that
    malformed input never raises an exception.
    """
    tokens: list[tuple[str, str]] = []

    for m in _TOKEN_PATTERN.finditer(query):
        g1 = m.group(1)  # filter field (quoted value)
        g2 = m.group(2)  # filter quoted value
        g3 = m.group(3)  # filter field (unquoted value)
        g4 = m.group(4)  # filter unquoted value
        g5 = m.group(5)  # bare quoted phrase
        g6 = m.group(6)  # boolean keyword
        g7 = m.group(7)  # generic term

        if g1 is not None:
            tokens.append((_T_FILTER, f"{g1}:{g2}"))
        elif g3 is not None:
            tokens.append((_T_FILTER, f"{g3}:{g4}"))
        elif g5 is not None:
            tokens.append((_T_PHRASE, g5))
        elif g6 is not None:
            tokens.append((g6, g6))  # AND / OR / NOT
        elif g7 is None:
            # No capture group matched → must be the negation prefix '-'
            tokens.append((_T_NEG, "-"))
        else:
            tokens.append((_T_TERM, g7))

    return tokens


# ---------------------------------------------------------------------------
# Recursive descent parser
# ---------------------------------------------------------------------------

class _Parser:
    """Simple recursive descent parser.

    Grammar (simplified, no parentheses):
        query     := or_expr
        or_expr   := and_expr (OR and_expr)*
        and_expr  := atom (AND? atom)*
        atom      := NOT atom
                   | NEG (PHRASE | TERM | FILTER)
                   | FILTER | PHRASE | TERM
    """

    def __init__(self, tokens: list[tuple[str, str]]) -> None:
        self._tokens = tokens
        self._pos = 0

    def _peek(self) -> Optional[tuple[str, str]]:
        if self._pos < len(self._tokens):
            return self._tokens[self._pos]
        return None

    def _consume(self) -> tuple[str, str]:
        tok = self._tokens[self._pos]
        self._pos += 1
        return tok

    def parse(self) -> Optional[ASTNode]:
        """Parse the full token stream; returns None for empty input."""
        if not self._tokens:
            return None
        return self._parse_or()

    def _parse_or(self) -> ASTNode:
        left = self._parse_and()
        operands = [left]
        while self._peek() and self._peek()[0] == _T_OR:
            self._consume()
            operands.append(self._parse_and())
        if len(operands) == 1:
            return operands[0]
        return OrNode(operands=operands)

    def _parse_and(self) -> ASTNode:
        operands = [self._parse_atom()]
        while True:
            peek = self._peek()
            if peek is None:
                break
            tok_type = peek[0]
            if tok_type == _T_OR:
                break  # OR is handled by the caller
            if tok_type == _T_AND:
                self._consume()  # consume explicit AND keyword
                operands.append(self._parse_atom())
            elif tok_type in (_T_TERM, _T_PHRASE, _T_FILTER, _T_NOT, _T_NEG):
                # Implicit AND
                operands.append(self._parse_atom())
            else:
                break
        if len(operands) == 1:
            return operands[0]
        return AndNode(operands=operands)

    def _parse_atom(self) -> ASTNode:
        peek = self._peek()
        if peek is None:
            # Should not happen; return empty term as sentinel
            logger.warning("query_parser: unexpected end of token stream")
            return TermNode(term="")

        tok_type, tok_val = peek

        if tok_type == _T_NOT:
            self._consume()
            inner = self._parse_atom()
            return _negate_node(inner)

        if tok_type == _T_NEG:
            self._consume()
            next_tok = self._peek()
            if next_tok is None:
                return TermNode(term="-")
            next_type, next_val = next_tok
            if next_type == _T_PHRASE:
                self._consume()
                return PhraseNode(phrase=next_val, negated=True)
            if next_type == _T_TERM:
                self._consume()
                return TermNode(term=next_val, negated=True)
            if next_type == _T_FILTER:
                self._consume()
                field, _, value = next_val.partition(":")
                logger.warning(
                    "query_parser: negated filter -%s is not supported; ignoring negation",
                    next_val,
                )
                return FilterNode(field=field, value=value)
            # '-' followed by AND/OR/NOT/NEG — treat the dash as a literal term
            return TermNode(term="-")

        if tok_type == _T_FILTER:
            self._consume()
            field, _, value = tok_val.partition(":")
            return FilterNode(field=field, value=value)

        if tok_type == _T_PHRASE:
            self._consume()
            return PhraseNode(phrase=tok_val)

        if tok_type == _T_TERM:
            self._consume()
            return TermNode(term=tok_val)

        # AND/OR appearing without a preceding left operand (malformed input):
        # consume and return a term-shaped node so parsing continues.
        logger.warning("query_parser: unexpected token %r at atom position; skipping", tok_val)
        self._consume()
        return TermNode(term=tok_val)


def _negate_node(node: ASTNode) -> ASTNode:
    """Apply negation to the outermost node of an AST subtree.

    Only TermNode and PhraseNode carry a ``negated`` flag.  Negating a
    FilterNode or composite (AND/OR) node is not supported — the node is
    returned unchanged and a warning is emitted.
    """
    if isinstance(node, TermNode):
        return TermNode(term=node.term, negated=not node.negated)
    if isinstance(node, PhraseNode):
        return PhraseNode(phrase=node.phrase, negated=not node.negated)
    logger.warning(
        "query_parser: NOT applied to unsupported node type %s; ignoring",
        type(node).__name__,
    )
    return node


# ---------------------------------------------------------------------------
# AST traversal helpers
# ---------------------------------------------------------------------------

def extract_text_for_search(ast: Optional[ASTNode]) -> str:
    """Return positive terms and phrases joined for BM25/vector embedding.

    Filter nodes and negated nodes are excluded — they contribute to
    metadata filtering, not the text similarity query.
    """
    if ast is None:
        return ""
    parts: list[str] = []
    _collect_positive_text(ast, parts)
    return " ".join(parts)


def _collect_positive_text(node: ASTNode, parts: list[str]) -> None:
    if isinstance(node, TermNode):
        if not node.negated and node.term:
            parts.append(node.term)
    elif isinstance(node, PhraseNode):
        if not node.negated and node.phrase:
            parts.append(node.phrase)
    elif isinstance(node, FilterNode):
        pass  # filters do not contribute to text search
    elif isinstance(node, (AndNode, OrNode)):
        for child in node.operands:
            _collect_positive_text(child, parts)


def extract_negated_terms(ast: Optional[ASTNode]) -> list[str]:
    """Return lowercase negated terms and phrases for post-retrieval exclusion."""
    if ast is None:
        return []
    terms: list[str] = []
    _collect_negated(ast, terms)
    return terms


def _collect_negated(node: ASTNode, terms: list[str]) -> None:
    if isinstance(node, TermNode):
        if node.negated and node.term:
            terms.append(node.term.lower())
    elif isinstance(node, PhraseNode):
        if node.negated and node.phrase:
            terms.append(node.phrase.lower())
    elif isinstance(node, FilterNode):
        pass
    elif isinstance(node, (AndNode, OrNode)):
        for child in node.operands:
            _collect_negated(child, terms)


def extract_date_filters(ast: Optional[ASTNode]) -> dict[str, str]:
    """Return date filter values keyed by field name.

    Recognised fields: created_after, created_before, modified_after,
    modified_before.  Values are ISO 8601 date strings (validated at
    application time, not here).
    """
    if ast is None:
        return {}
    result: dict[str, str] = {}
    _collect_filters_by_names(ast, result, _DATE_FIELDS)
    return result


def extract_owner_filters(ast: Optional[ASTNode]) -> dict[str, str]:
    """Return owner/author filter values keyed by field name.

    Recognised fields: owner, author.
    """
    if ast is None:
        return {}
    result: dict[str, str] = {}
    _collect_filters_by_names(ast, result, _OWNER_FIELDS)
    return result


def _collect_filters_by_names(
    node: ASTNode, result: dict[str, str], fields: frozenset[str]
) -> None:
    if isinstance(node, FilterNode):
        if node.field in fields:
            result[node.field] = node.value
    elif isinstance(node, (AndNode, OrNode)):
        for child in node.operands:
            _collect_filters_by_names(child, result, fields)


def extract_all_filters(ast: Optional[ASTNode]) -> dict[str, str]:
    """Return all FilterNode values as a flat field→value dict.

    Used to populate the backward-compatible ``ParsedQuery.filters``.
    When the same field appears multiple times the last occurrence wins
    (consistent with the previous simple regex behaviour).
    """
    if ast is None:
        return {}
    result: dict[str, str] = {}
    _collect_all_filters(ast, result)
    return result


def _collect_all_filters(node: ASTNode, result: dict[str, str]) -> None:
    if isinstance(node, FilterNode):
        result[node.field] = node.value
    elif isinstance(node, (AndNode, OrNode)):
        for child in node.operands:
            _collect_all_filters(child, result)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def parse_query(query: str) -> ParsedQuery:
    """Parse a query string, returning a ParsedQuery with backward-compatible
    ``text`` / ``filters`` fields plus an ``ast`` for extended features.

    Supported syntax:
        - Plain terms:           budget report
        - Inline filters:        type:doc   folder:Finance   owner:alice
        - Quoted filter values:  folder:"Q4 Reports"
        - Exact phrases:         "annual revenue report"
        - Negation:              -confidential   NOT draft
        - Explicit AND:          budget AND forecast
        - Explicit OR:           revenue OR income
        - Implicit AND:          budget forecast  (same as  budget AND forecast)
        - Date filters:          created_after:2025-01-01  created_before:2026-01-01
        - Owner filters:         owner:alice   author:bob@example.com

    Malformed tokens are stripped and logged as warnings; the parser never
    raises an exception on bad input (graceful degradation).

    Args:
        query: Raw query string with optional operators and filters.

    Returns:
        ParsedQuery with:
            text: Positive search terms for semantic / BM25 matching
            filters: All filter field→value pairs (backward compat)
            ast: Full parse tree (None for empty queries)

    Examples:
        >>> parse_query("budget report type:doc")
        ParsedQuery(text='budget report', filters={'type': 'doc'}, ast=...)

        >>> parse_query('folder:"Q4 Reports" revenue')
        ParsedQuery(text='revenue', filters={'folder': 'Q4 Reports'}, ast=...)

        >>> parse_query('NOT draft budget AND forecast')
        ParsedQuery(text='budget forecast', filters={}, ast=AndNode(...))

        >>> parse_query('created_after:2025-01-01 owner:alice report')
        ParsedQuery(text='report',
                    filters={'created_after': '2025-01-01', 'owner': 'alice'},
                    ast=...)
    """
    if not query or not query.strip():
        return ParsedQuery(text="", filters={}, ast=None)

    tokens = _tokenize(query)
    if not tokens:
        return ParsedQuery(text="", filters={}, ast=None)

    try:
        ast = _Parser(tokens).parse()
    except Exception as exc:
        logger.warning("query_parser: parse error for query %r: %s; falling back to plain text", query, exc)
        ast = None

    if ast is None:
        return ParsedQuery(text="", filters={}, ast=None)

    text = extract_text_for_search(ast)
    filters = extract_all_filters(ast)

    return ParsedQuery(text=text, filters=filters, ast=ast)
