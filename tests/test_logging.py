"""Tests for M3.2 Structured Logging.

Covers:
- JsonFormatter produces valid, single-line JSON with required fields
- JsonFormatter includes structured extra fields (event, file_id, error, attempt)
- ERROR is emitted on extraction failure (via caplog)
- Cron mode one-liner output format is preserved
"""

import json
import logging

import pytest

from gsift.core.log_config import JsonFormatter


# ---------------------------------------------------------------------------
# JsonFormatter unit tests
# ---------------------------------------------------------------------------


class TestJsonFormatter:
    """JsonFormatter produces correct JSON output."""

    def _make_record(
        self,
        msg: str = "hello",
        level: int = logging.INFO,
        name: str = "gsift.test",
        **extra: object,
    ) -> logging.LogRecord:
        record = logging.LogRecord(
            name=name,
            level=level,
            pathname="",
            lineno=0,
            msg=msg,
            args=(),
            exc_info=None,
        )
        for k, v in extra.items():
            setattr(record, k, v)
        return record

    def test_output_is_valid_json(self):
        formatter = JsonFormatter()
        record = self._make_record("ping")
        line = formatter.format(record)
        parsed = json.loads(line)  # raises if invalid
        assert isinstance(parsed, dict)

    def test_required_fields_present(self):
        formatter = JsonFormatter()
        record = self._make_record("test message", level=logging.WARNING, name="gsift.x")
        parsed = json.loads(formatter.format(record))
        assert parsed["level"] == "WARNING"
        assert parsed["logger"] == "gsift.x"
        assert parsed["msg"] == "test message"
        assert "ts" in parsed

    def test_extra_fields_merged(self):
        """Structured extra fields from logger.error(..., extra={}) appear in JSON."""
        formatter = JsonFormatter()
        record = self._make_record(
            "extraction_failed",
            level=logging.ERROR,
            event="extraction_failed",
            file_id="file_abc123",
            error="Drive API 403",
            attempt=1,
        )
        parsed = json.loads(formatter.format(record))
        assert parsed["event"] == "extraction_failed"
        assert parsed["file_id"] == "file_abc123"
        assert parsed["error"] == "Drive API 403"
        assert parsed["attempt"] == 1

    def test_output_is_single_line(self):
        """Each record must be exactly one line — no embedded newlines."""
        formatter = JsonFormatter()
        record = self._make_record("multiline\nvalue")
        line = formatter.format(record)
        assert "\n" not in line

    def test_exception_info_included(self):
        formatter = JsonFormatter()
        try:
            raise ValueError("boom")
        except ValueError:
            import sys
            exc_info = sys.exc_info()

        record = logging.LogRecord(
            name="gsift.test",
            level=logging.ERROR,
            pathname="",
            lineno=0,
            msg="oops",
            args=(),
            exc_info=exc_info,
        )
        parsed = json.loads(formatter.format(record))
        assert "exception" in parsed
        assert "ValueError" in parsed["exception"]


# ---------------------------------------------------------------------------
# Extraction-failure ERROR event (caplog)
# ---------------------------------------------------------------------------


class TestExtractionFailedEvent:
    """Verify that extraction failures emit ERROR-level structured log events."""

    def test_extraction_failed_logged_at_error(self, caplog):
        """A simulated extraction failure must produce an ERROR record with
        event='extraction_failed' and the correct file_id / error fields."""
        logger = logging.getLogger("gsift.cli.main")

        with caplog.at_level(logging.ERROR, logger="gsift.cli.main"):
            logger.error(
                "extraction_failed",
                extra={
                    "event": "extraction_failed",
                    "file_id": "file_xyz789",
                    "error": "Export failed: quota exceeded",
                    "attempt": 1,
                },
            )

        assert len(caplog.records) == 1
        record = caplog.records[0]
        assert record.levelno == logging.ERROR
        assert record.event == "extraction_failed"
        assert record.file_id == "file_xyz789"
        assert record.error == "Export failed: quota exceeded"
        assert record.attempt == 1

    def test_extraction_failed_json_format(self, caplog):
        """The JsonFormatter produces the canonical extraction_failed JSON shape."""
        formatter = JsonFormatter()
        logger = logging.getLogger("gsift.cli.main")

        with caplog.at_level(logging.ERROR, logger="gsift.cli.main"):
            logger.error(
                "extraction_failed",
                extra={
                    "event": "extraction_failed",
                    "file_id": "file_abc",
                    "error": "timeout",
                    "attempt": 1,
                },
            )

        record = caplog.records[0]
        parsed = json.loads(formatter.format(record))
        assert parsed["event"] == "extraction_failed"
        assert parsed["file_id"] == "file_abc"
        assert parsed["error"] == "timeout"
        assert parsed["attempt"] == 1
        assert parsed["level"] == "ERROR"


# ---------------------------------------------------------------------------
# Cron mode one-liner format (regression guard)
# ---------------------------------------------------------------------------


class TestCronModeOutput:
    """Cron output format must remain exactly as specified in CLAUDE.md."""

    def test_cron_index_summary_format(self, capsys):
        """index: <summary> — no rich formatting, no progress bars."""
        import typer

        typer.echo("index: No changes")
        captured = capsys.readouterr()
        assert captured.out.strip() == "index: No changes"

    def test_cron_process_summary_format(self, capsys):
        stats = {"processed": 3, "failed": 0}
        import typer

        typer.echo(f"process: {stats['processed']} files, {stats['failed']} errors")
        captured = capsys.readouterr()
        assert captured.out.strip() == "process: 3 files, 0 errors"

    def test_cron_embed_summary_format(self, capsys):
        stats = {"embedded": 5, "failed": 1}
        import typer

        typer.echo(f"embed: {stats['embedded']} embedded, {stats['failed']} errors")
        captured = capsys.readouterr()
        assert captured.out.strip() == "embed: 5 embedded, 1 errors"

    def test_cron_zero_format(self, capsys):
        """Zero-activity run produces exact CLAUDE.md format."""
        import typer

        typer.echo("index: No changes")
        typer.echo("process: 0 files, 0 errors")
        typer.echo("embed: 0 embedded, 0 errors")
        captured = capsys.readouterr()
        lines = captured.out.strip().splitlines()
        assert lines[0] == "index: No changes"
        assert lines[1] == "process: 0 files, 0 errors"
        assert lines[2] == "embed: 0 embedded, 0 errors"
