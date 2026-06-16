"""Local file extraction for uploaded files.

Reads files from disk instead of Google Drive, then uses Docling for
document conversion. Supports the same binary formats as BinaryExtractor.
"""

import logging
import tempfile
from pathlib import Path

from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions

from gsift.extraction.base import ExtractionResult
from gsift.extraction.binary import (
    MIME_TO_FORMAT,
    MIME_TO_EXTENSION,
    PLAIN_TEXT_MIME,
    VISION_THRESHOLD,
)

logger = logging.getLogger(__name__)


class LocalExtractor:
    """Extract content from local files via Docling.

    Same format support as BinaryExtractor but reads from disk paths
    instead of downloading from Google Drive.
    """

    def __init__(self, enable_ocr: bool = True):
        self._enable_ocr = enable_ocr
        self._converter = self._create_converter()

    def _create_converter(self) -> DocumentConverter:
        pipeline_options = PdfPipelineOptions(
            do_ocr=self._enable_ocr,
            generate_picture_images=True,
        )
        return DocumentConverter(
            allowed_formats=list(MIME_TO_FORMAT.values()),
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options),
            },
        )

    def can_extract(self, mime_type: str) -> bool:
        return mime_type in MIME_TO_FORMAT or mime_type == PLAIN_TEXT_MIME

    def extract(self, file_id: str, mime_type: str, file_path: Path) -> ExtractionResult:
        """Extract content from a local file.

        Args:
            file_id: Unique identifier for this file.
            mime_type: MIME type of the file.
            file_path: Path to the file on disk.
        """
        try:
            if mime_type == PLAIN_TEXT_MIME:
                try:
                    content = file_path.read_text(encoding="utf-8")
                except UnicodeDecodeError:
                    content = file_path.read_text(encoding="latin-1")
                return ExtractionResult(
                    file_id=file_id,
                    content=content,
                    success=True,
                    mime_type=mime_type,
                )

            content_bytes = file_path.read_bytes()

            if mime_type == "application/pdf" and b"/Encrypt" in content_bytes[:4096]:
                return ExtractionResult(
                    file_id=file_id,
                    content="",
                    success=False,
                    error="extraction_failed: password protected",
                    mime_type=mime_type,
                )

            result = self._converter.convert(file_path)
            markdown_content = result.document.export_to_markdown()

            return ExtractionResult(
                file_id=file_id,
                content=markdown_content,
                success=True,
                mime_type=mime_type,
            )

        except Exception as e:
            return ExtractionResult(
                file_id=file_id,
                content="",
                success=False,
                error=str(e),
                mime_type=mime_type,
            )
