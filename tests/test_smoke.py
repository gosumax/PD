"""Smoke tests for Frame Parser."""

import pytest
from pathlib import Path
import sys

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.parsers.frame_parser import FrameParser
from app.models.frame_record import FrameResult, SeatInfo
from app.roi.roi_registry import load_roi_template, ROITemplate
from app.ocr.ocr_engine import OCREngine, parse_number, parse_int
from app.debug.debug_writer import ensure_debug_dirs, DebugWriter


class TestFrameParser:
    """Tests for FrameParser class."""

    def test_parser_initialization(self):
        """Test parser can be initialized."""
        parser = FrameParser(
            roi_template_path="roi-template.json",
            use_ocr_stub=True
        )
        assert parser is not None

    def test_parser_with_stub_ocr(self):
        """Test parser works with stub OCR."""
        parser = FrameParser(
            roi_template_path="roi-template.json",
            use_ocr_stub=True,
            debug_mode=False
        )
        # Parser should initialize even without real image
        assert parser.ocr_engine is not None
        assert parser.ocr_engine.use_stub == True


class TestROITemplate:
    """Tests for ROI template loading."""

    def test_load_roi_template(self):
        """Test ROI template loads correctly."""
        template = load_roi_template("roi-template.json")
        assert template.room == "PokerDom"
        assert template.layout_code == "default_single_table"

    def test_get_global_zones(self):
        """Test getting global ROI zones."""
        template = load_roi_template("roi-template.json")
        zones = template.get_all_global_zones()
        assert "players_left" in zones
        assert "paid_places" in zones
        assert "stage_color_banner" in zones

    def test_stage_color_mapping(self):
        """Test stage color to code mapping."""
        template = load_roi_template("roi-template.json")
        assert template.get_stage_by_color("orange") == "late_reg"
        assert template.get_stage_by_color("dark") == "post_late_reg"
        assert template.get_stage_by_color("red") == "bubble"
        assert template.get_stage_by_color("green") == "itm"
        assert template.get_stage_by_color("unknown") == "unknown"


class TestOCREngine:
    """Tests for OCR engine."""

    def test_stub_ocr_returns_empty(self):
        """Test stub OCR returns empty result."""
        ocr = OCREngine(use_stub=True)
        import numpy as np
        result = ocr.read_text(np.zeros((100, 100, 3), dtype=np.uint8))
        assert result.text == ""
        assert result.confidence == 0.0

    def test_parse_number(self):
        """Test number parsing."""
        assert parse_number("123")[0] == 123.0
        assert parse_number("45.5")[0] == 45.5
        assert parse_number("abc") == (None, 0.0)
        assert parse_number("")[0] is None

    def test_parse_int(self):
        """Test integer parsing."""
        assert parse_int("142")[0] == 142
        assert parse_int("18")[0] == 18
        assert parse_int("abc") == (None, 0.0)


class TestModels:
    """Tests for data models."""

    def test_frame_result_defaults(self):
        """Test FrameResult has proper defaults."""
        result = FrameResult()
        assert result.parser_meta.parser_version == "0.1.0"
        assert result.table_context.room == "PokerDom"
        assert result.stage.stage_code == "unknown"
        assert result.seats == []
        assert result.confidence.overall == 0.0

    def test_seat_info(self):
        """Test SeatInfo model."""
        seat = SeatInfo(seat_no=1)
        assert seat.seat_no == 1
        assert seat.seat_active == False
        assert seat.nick is None
        assert seat.stack_bb is None

    def test_add_low_field(self):
        """Test adding low confidence fields."""
        result = FrameResult()
        result.add_low_field("seats.1.nick")
        assert "seats.1.nick" in result.confidence.low_fields

    def test_recalculate_confidence(self):
        """Test confidence recalculation."""
        result = FrameResult()
        result.seats = [
            SeatInfo(seat_no=1, confidence_score=0.8),
            SeatInfo(seat_no=2, confidence_score=0.6),
        ]
        result.recalculate_overall_confidence()
        assert result.confidence.overall == 0.7


class TestDebugWriter:
    """Tests for debug writer."""

    def test_ensure_debug_dirs(self, tmp_path):
        """Test debug directory creation."""
        debug_dir = ensure_debug_dirs(str(tmp_path / "debug"))
        assert debug_dir.exists()

    def test_debug_writer_session(self, tmp_path):
        """Test debug writer session initialization."""
        writer = DebugWriter(str(tmp_path / "debug"))
        writer.init_session("test_hash")
        assert writer.image_hash == "test_hash"
        assert writer.crops_dir is not None
        assert writer.ocr_dir is not None


# Legacy compatibility test
def test_frame_parser_smoke():
    """Legacy smoke test for compatibility."""
    parser = FrameParser(
        roi_template_path="roi-template.json",
        use_ocr_stub=True
    )
    # Smoke test - parser should exist
    assert parser is not None
