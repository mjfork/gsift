"""Tests for gsift.search.query_parser."""

import pytest

from gsift.search.query_parser import ParsedQuery, parse_query


class TestParseQuery:
    def test_plain_text_no_filters(self):
        result = parse_query("budget report Q4")
        assert result.text == "budget report Q4"
        assert result.filters == {}

    def test_type_pdf_filter(self):
        result = parse_query("budget report type:pdf")
        assert result.text == "budget report"
        assert result.filters == {"type": "pdf"}

    def test_type_doc_filter(self):
        result = parse_query("meeting notes type:doc")
        assert result.text == "meeting notes"
        assert result.filters == {"type": "doc"}

    def test_folder_filter(self):
        result = parse_query("revenue notes folder:Finance")
        assert result.text == "revenue notes"
        assert result.filters == {"folder": "Finance"}

    def test_after_date_filter(self):
        result = parse_query("report after:2024-01-01")
        assert result.text == "report"
        assert result.filters == {"after": "2024-01-01"}

    def test_quoted_value_with_spaces(self):
        result = parse_query('revenue folder:"Q4 Reports"')
        assert result.text == "revenue"
        assert result.filters == {"folder": "Q4 Reports"}

    def test_quoted_value_with_multiple_words(self):
        result = parse_query('type:pdf folder:"Annual Finance Reports"')
        assert result.text == ""
        assert result.filters["folder"] == "Annual Finance Reports"
        assert result.filters["type"] == "pdf"

    def test_multiple_filters_extracted(self):
        result = parse_query("notes type:doc folder:Finance")
        assert result.text == "notes"
        assert result.filters == {"type": "doc", "folder": "Finance"}

    def test_filter_only_query_leaves_empty_text(self):
        result = parse_query("type:pdf")
        assert result.text == ""
        assert result.filters == {"type": "pdf"}

    def test_email_as_filter_value(self):
        result = parse_query("docs owner:alice@example.com")
        assert result.text == "docs"
        assert result.filters["owner"] == "alice@example.com"

    def test_empty_query(self):
        result = parse_query("")
        assert result.text == ""
        assert result.filters == {}

    def test_surrounding_text_preserved(self):
        """Text before and after a filter should all remain."""
        result = parse_query("quarterly type:doc budget report")
        assert "quarterly" in result.text
        assert "budget" in result.text
        assert "report" in result.text
        assert result.filters == {"type": "doc"}

    def test_multiple_spaces_collapsed(self):
        """After filter removal, multiple spaces should collapse to single."""
        result = parse_query("type:doc  budget  report")
        assert "  " not in result.text

    def test_returns_parsed_query_dataclass(self):
        result = parse_query("test query")
        assert isinstance(result, ParsedQuery)
        assert hasattr(result, "text")
        assert hasattr(result, "filters")

    def test_filters_dict_is_string_to_string(self):
        result = parse_query("type:pdf")
        assert isinstance(result.filters, dict)
        for k, v in result.filters.items():
            assert isinstance(k, str)
            assert isinstance(v, str)
