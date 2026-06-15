"""Content extraction module.

Provides extractors for different file types:
- WorkspaceExtractor: Google Docs, Sheets, Slides
- BinaryExtractor: PDF, DOCX, XLSX, PPTX, CSV, HTML, Markdown, plain text
- Summarizer: LLM-based summarization via LiteLLM

Alt-text handling:
- Google Docs: Included inline by Drive Export API
- Google Slides: Extracted from image description fields
- PDF/DOCX: Included in Docling markdown export when available
"""

from gsift.extraction.base import ExtractionResult, Extractor, SummaryResult
from gsift.extraction.workspace import (
    WorkspaceExtractor,
    GOOGLE_DOCS_MIME,
    GOOGLE_SLIDES_MIME,
    GOOGLE_SHEETS_MIME,
)
from gsift.extraction.binary import (
    BinaryExtractor,
    PDF_MIME,
    DOCX_MIME,
    XLSX_MIME,
    PPTX_MIME,
    CSV_MIME,
    HTML_MIME,
    MARKDOWN_MIME,
    PLAIN_TEXT_MIME,
)
from gsift.extraction.summarizer import Summarizer
from gsift.extraction.media import (
    MediaExtractor,
    IMAGE_MIME_TYPES,
    VIDEO_MIME_TYPES,
)
from gsift.extraction.local import LocalExtractor

# All supported MIME types (documents + media)
SUPPORTED_MIME_TYPES = frozenset([
    GOOGLE_DOCS_MIME,
    GOOGLE_SLIDES_MIME,
    GOOGLE_SHEETS_MIME,
    PDF_MIME,
    DOCX_MIME,
    XLSX_MIME,
    PPTX_MIME,
    CSV_MIME,
    HTML_MIME,
    MARKDOWN_MIME,
    PLAIN_TEXT_MIME,
    *IMAGE_MIME_TYPES,
    *VIDEO_MIME_TYPES,
])

__all__ = [
    "ExtractionResult",
    "SummaryResult",
    "Extractor",
    "WorkspaceExtractor",
    "BinaryExtractor",
    "Summarizer",
    "MediaExtractor",
    "SUPPORTED_MIME_TYPES",
    "GOOGLE_DOCS_MIME",
    "GOOGLE_SLIDES_MIME",
    "GOOGLE_SHEETS_MIME",
    "PDF_MIME",
    "DOCX_MIME",
    "XLSX_MIME",
    "PPTX_MIME",
    "CSV_MIME",
    "HTML_MIME",
    "MARKDOWN_MIME",
    "PLAIN_TEXT_MIME",
    "IMAGE_MIME_TYPES",
    "VIDEO_MIME_TYPES",
    "LocalExtractor",
]
