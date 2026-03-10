#!/usr/bin/env python
"""Validation runner for Frame Parser on Golden Dataset.

Compares parser output against manually labeled ground truth.
Generates accuracy report for baseline quality assessment.
"""

import json
import sys
import os
import argparse
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
from dataclasses import dataclass, field


@dataclass
class FieldComparison:
    field_name: str
    expected: Any
    actual: Any
    match: bool
    notes: str = ""


@dataclass
class FrameValidation:
    frame_name: str
    matched_fields: List[str] = field(default_factory=list)
    mismatched_fields: List[FieldComparison] = field(default_factory=list)
    missing_fields: List[str] = field(default_factory=list)
    parser_error: Optional[str] = None
    accuracy: float = 0.0


INVALID_BENCHMARK_CATEGORIES = {
    "unreadable_in_frame",
    "field_absent_in_frame",
    "expected_label_mismatch",
}


def normalize_validation_mode(mode: str) -> str:
    m = (mode or "").strip().lower()
    if m in {"classic_only", "vision_only"}:
        return m
    if m in {"hybrid", "vision_first_then_classic"}:
        return "vision_first_then_classic"
    if m == "classic_first_then_vision":
        return m
    return "classic_only"


def load_invalid_case_map(path: str = "validation_sanitary_audit.json") -> Dict[Tuple[str, str], str]:
    """Load per-field-case invalid benchmark categories from sanitary audit."""
    p = Path(path)
    if not p.exists():
        return {}
    try:
        payload = json.load(open(p, "r", encoding="utf-8"))
    except Exception:
        return {}
    invalid_map: Dict[Tuple[str, str], str] = {}
    for rec in payload.get("all_problem_cases", []):
        frame_id = rec.get("frame_id")
        field_name = rec.get("field_name")
        category = rec.get("category")
        if not frame_id or not field_name or not category:
            continue
        invalid_map[(str(frame_id), str(field_name))] = str(category)
    return invalid_map


def classify_crop_record(rec: Dict[str, Any]) -> str:
    """Classify crop quality for ROI evidence summary."""
    raw = rec.get("raw_metrics", {}) or {}
    remap = rec.get("remap_metrics", {}) or {}
    mean = float(raw.get("mean", 0.0))
    std = float(raw.get("std", 0.0))
    edge = float(raw.get("edge_density", 0.0))
    ocr_text = (rec.get("ocr_text") or "").strip()
    remap_shape = remap.get("shape", [0, 0])
    remap_h = int(remap_shape[0]) if len(remap_shape) > 0 else 0
    remap_w = int(remap_shape[1]) if len(remap_shape) > 1 else 0

    if mean < 6 and std < 6:
        return "empty_or_near_black"
    if not ocr_text and edge < 0.012:
        return "partial_miss_or_background"
    if not ocr_text and (remap_h < 16 or remap_w < 55):
        return "contains_text_too_small"
    if not ocr_text and std >= 12 and edge >= 0.02:
        return "looks_ok_but_ocr_fail"
    return "contains_readable_text"


def build_roi_evidence(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate ROI debug evidence for problematic fields."""
    group_map = {
        "players_left": "players_left",
        "seat_name": "seats[*].nick",
        "seat_stack": "seats[*].stack_bb",
    }

    summary = {v: {} for v in group_map.values()}
    seat_breakdown = {"seats[*].nick": {}, "seats[*].stack_bb": {}}

    for rec in records:
        group = rec.get("group")
        target = group_map.get(group)
        if not target:
            continue
        category = classify_crop_record(rec)
        summary[target][category] = summary[target].get(category, 0) + 1

        if target in seat_breakdown:
            seat_no = rec.get("seat_no")
            if seat_no is None:
                continue
            key = str(seat_no)
            slot = seat_breakdown[target].setdefault(key, {"total": 0, "problematic": 0, "categories": {}})
            slot["total"] += 1
            if category != "contains_readable_text":
                slot["problematic"] += 1
            slot["categories"][category] = slot["categories"].get(category, 0) + 1

    return {"summary_by_target": summary, "seat_breakdown": seat_breakdown}


def compare_values(expected: Any, actual: Any, tolerance: float = 0.1) -> bool:
    """Compare two values with tolerance for floats."""
    if expected is None and actual is None:
        return True
    if expected is None or actual is None:
        return False
    if isinstance(expected, float) and isinstance(actual, (int, float)):
        if expected == 0:
            return actual == 0
        return abs(expected - float(actual)) / abs(expected) <= tolerance
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        if expected == 0:
            return actual == 0
        return abs(float(expected) - float(actual)) / max(abs(float(expected)), 1) <= tolerance
    if isinstance(expected, str) and isinstance(actual, str):
        # Normalize strings for comparison
        exp_norm = expected.strip().lower().replace(" ", "")
        act_norm = actual.strip().lower().replace(" ", "")
        return exp_norm == act_norm or exp_norm in act_norm or act_norm in exp_norm
    return expected == actual


def compare_seats(expected_seats: List[Dict], actual_seats: List[Dict]) -> Tuple[List[FieldComparison], List[str], List[str]]:
    """Compare seat arrays."""
    comparisons = []
    missing = []
    matched = []
    
    # Build lookup by seat_no
    actual_by_seat = {s.get("seat_no"): s for s in actual_seats if s.get("seat_no")}
    
    for exp_seat in expected_seats:
        seat_no = exp_seat.get("seat_no")
        if seat_no is None:
            continue
            
        act_seat = actual_by_seat.get(seat_no)
        if act_seat is None:
            missing.append(f"seats[{seat_no}]")
            continue
        
        # Compare each field
        for field in ["nick", "stack_bb", "stack_chips", "has_dealer_button", 
                      "action_label_raw", "parsed_action_type", "cards_visible"]:
            exp_val = exp_seat.get(field)
            act_val = act_seat.get(field)
            
            field_path = f"seats[{seat_no}].{field}"
            
            if field == "nick":
                # Nick comparison with normalization
                if exp_val and act_val:
                    exp_nick = str(exp_val).strip().lower()
                    act_nick = str(act_val).strip().lower()
                    match = exp_nick == act_nick or exp_nick in act_nick or act_nick in exp_nick
                else:
                    match = (exp_val is None or exp_val == "") and (act_val is None or act_val == "")
                comparisons.append(FieldComparison(field_path, exp_val, act_val, match))
                if match:
                    matched.append(field_path)
            elif field == "stack_bb":
                if exp_val is not None:
                    match = compare_values(exp_val, act_val, tolerance=0.15)
                    comparisons.append(FieldComparison(field_path, exp_val, act_val, match))
                    if match:
                        matched.append(field_path)
            elif field == "stack_chips":
                if exp_val is not None:
                    match = compare_values(exp_val, act_val, tolerance=0.1)
                    comparisons.append(FieldComparison(field_path, exp_val, act_val, match))
                    if match:
                        matched.append(field_path)
            elif field == "has_dealer_button":
                if exp_val is True:  # Only check if expected True
                    match = act_val is True
                    comparisons.append(FieldComparison(field_path, exp_val, act_val, match))
                    if match:
                        matched.append(field_path)
    
    return comparisons, missing, matched


def validate_frame(
    frame_path: Path,
    label_path: Path,
    parser_instance
) -> FrameValidation:
    """Validate a single frame against its label."""
    result = FrameValidation(frame_name=frame_path.name)
    
    # Load expected label
    try:
        with open(label_path, "r", encoding="utf-8") as f:
            expected = json.load(f)
    except Exception as e:
        result.parser_error = f"Failed to load label: {e}"
        return result
    
    # Run parser
    try:
        parsed = parser_instance.parse(str(frame_path))
        actual = parsed.model_dump()
    except Exception as e:
        result.parser_error = f"Parser error: {e}"
        return result
    
    # Compare fields
    all_fields = []
    
    # table_size_max
    exp_val = expected.get("table_size_max")
    act_val = actual.get("table_context", {}).get("table_size_max")
    match = compare_values(exp_val, act_val)
    all_fields.append(FieldComparison("table_size_max", exp_val, act_val, match))
    if match:
        result.matched_fields.append("table_size_max")
    else:
        result.mismatched_fields.append(all_fields[-1])
    
    # players_left
    exp_val = expected.get("players_left")
    act_val = actual.get("tournament_context", {}).get("players_left")
    match = compare_values(exp_val, act_val)
    all_fields.append(FieldComparison("players_left", exp_val, act_val, match))
    if match:
        result.matched_fields.append("players_left")
    else:
        result.mismatched_fields.append(all_fields[-1])
    
    # paid_places
    exp_val = expected.get("paid_places")
    act_val = actual.get("tournament_context", {}).get("paid_places")
    match = compare_values(exp_val, act_val)
    all_fields.append(FieldComparison("paid_places", exp_val, act_val, match))
    if match:
        result.matched_fields.append("paid_places")
    else:
        result.mismatched_fields.append(all_fields[-1])
    
    # stage_code
    exp_val = expected.get("stage_code")
    act_val = actual.get("stage", {}).get("stage_code")
    match = compare_values(exp_val, act_val)
    all_fields.append(FieldComparison("stage_code", exp_val, act_val, match))
    if match:
        result.matched_fields.append("stage_code")
    else:
        result.mismatched_fields.append(all_fields[-1])
    
    # stage_color_code
    exp_val = expected.get("stage_color_code")
    act_val = actual.get("stage", {}).get("stage_color_raw")
    match = compare_values(exp_val, act_val)
    all_fields.append(FieldComparison("stage_color_code", exp_val, act_val, match))
    if match:
        result.matched_fields.append("stage_color_code")
    else:
        result.mismatched_fields.append(all_fields[-1])
    
    # pot_bb or pot_chips
    exp_pot_bb = expected.get("pot_bb")
    exp_pot_chips = expected.get("pot_chips_raw")
    act_pot_bb = actual.get("table_context", {}).get("pot_bb")
    act_pot_chips = actual.get("table_context", {}).get("pot_chips")
    
    if exp_pot_bb is not None:
        match = compare_values(exp_pot_bb, act_pot_bb, tolerance=0.2)
        all_fields.append(FieldComparison("pot_bb", exp_pot_bb, act_pot_bb, match))
        if match:
            result.matched_fields.append("pot_bb")
        else:
            result.mismatched_fields.append(all_fields[-1])
    elif exp_pot_chips is not None:
        match = compare_values(exp_pot_chips, act_pot_chips, tolerance=0.1)
        all_fields.append(FieldComparison("pot_chips", exp_pot_chips, act_pot_chips, match))
        if match:
            result.matched_fields.append("pot_chips")
        else:
            result.mismatched_fields.append(all_fields[-1])
    
    # seats comparison
    exp_seats = expected.get("seats", [])
    act_seats = actual.get("seats", [])
    seat_comparisons, seat_missing, seat_matched = compare_seats(exp_seats, act_seats)
    result.mismatched_fields.extend(seat_comparisons)
    result.matched_fields.extend(seat_matched)
    result.missing_fields.extend(seat_missing)
    
    # shown_cards
    exp_cards = expected.get("shown_cards", [])
    act_cards = actual.get("shown_cards", [])
    match = len(exp_cards) == len(act_cards)
    all_fields.append(FieldComparison("shown_cards_count", len(exp_cards), len(act_cards), match))
    if match:
        result.matched_fields.append("shown_cards_count")
    else:
        result.mismatched_fields.append(all_fields[-1])

    # chat_raw (optional in labels)
    if "chat_raw" in expected:
        exp_val = expected.get("chat_raw")
        act_val = actual.get("table_context", {}).get("chat_raw")
        match = compare_values(exp_val, act_val)
        all_fields.append(FieldComparison("chat_raw", exp_val, act_val, match))
        if match:
            result.matched_fields.append("chat_raw")
        else:
            result.mismatched_fields.append(all_fields[-1])
    
    # Calculate accuracy
    total_checks = len(all_fields) + len(seat_comparisons)
    if total_checks > 0:
        result.accuracy = len(result.matched_fields) / total_checks
    
    return result


def run_validation(
    dataset_dir: str = "dataset/golden",
    output_path: str = "validation_report.json",
    vision_mode: str = "classic_only",
    roi_template_path: str = "roi-template-v2.json",
    layout_scope: str = "8max",
) -> Dict:
    """Run validation on entire golden dataset."""
    dataset_path = Path(dataset_dir)
    frames_dir = dataset_path / "frames"
    labels_dir = dataset_path / "labels"
    manifest_path = dataset_path / "dataset_manifest.json"
    
    # Layout-aware discovery (supports frames/{6max,8max} and labels/{6max,8max}).
    frame_png_paths = sorted(frames_dir.rglob("*.png"))
    has_layout_subdirs = any(p.parent != frames_dir for p in frame_png_paths)
    scope = (layout_scope or "auto").strip().lower()
    if scope not in {"auto", "all", "8max", "6max"}:
        scope = "auto"

    # In auto mode with separated layouts, default to 8max-only benchmark.
    active_scope = "8max" if (scope == "auto" and has_layout_subdirs) else scope
    frame_list: List[Dict[str, Any]] = []
    layout_counts_discovered: Dict[str, int] = {}
    layout_counts_selected: Dict[str, int] = {}
    excluded_layout_separated = 0

    for fp in frame_png_paths:
        rel = fp.relative_to(frames_dir)
        parts = rel.parts
        layout = parts[0] if len(parts) > 1 else "root"
        layout_counts_discovered[layout] = layout_counts_discovered.get(layout, 0) + 1

        if active_scope in {"8max", "6max"} and layout != active_scope:
            excluded_layout_separated += 1
            continue

        label_rel = rel.with_suffix(".json")
        label_primary = labels_dir / label_rel
        label_by_layout = labels_dir / layout / fp.with_suffix(".json").name
        label_root = labels_dir / fp.with_suffix(".json").name
        if label_primary.exists():
            label_use = str(label_rel).replace("\\", "/")
        elif label_by_layout.exists():
            label_use = str(Path(layout) / fp.with_suffix(".json").name).replace("\\", "/")
        elif label_root.exists():
            label_use = fp.with_suffix(".json").name
        else:
            label_use = str(label_rel).replace("\\", "/")

        frame_list.append(
            {
                "file": str(rel).replace("\\", "/"),
                "label": label_use,
                "layout": layout,
            }
        )
        layout_counts_selected[layout] = layout_counts_selected.get(layout, 0) + 1

    # Import parser
    sys.path.insert(0, str(Path(__file__).parent))
    from app.parsers.frame_parser import FrameParser
    from app.config.settings import load_vision_settings

    # Create parser instance
    resolved_mode = normalize_validation_mode(vision_mode)
    base_settings = load_vision_settings()
    base_settings.mode = resolved_mode  # type: ignore[assignment]
    if resolved_mode != "classic_only":
        # In validation vision modes always enable target vision zones.
        # Otherwise ENABLE_VISION_FOR_*='false' in environment silently disables all API calls.
        base_settings.enabled_nicks = True
        base_settings.enabled_stacks = True
        base_settings.enabled_players_left = True
        base_settings.enabled_pot = True
        base_settings.enabled_chat = True

    parser = FrameParser(
        roi_template_path=roi_template_path,
        debug_mode=False,
        use_ocr_stub=False,
        vision_settings=base_settings,
    )
    
    # Check if OCR is available
    ocr_available = parser.ocr_engine.is_available()
    print(f"OCR available: {ocr_available}")
    if not ocr_available:
        print("WARNING: OCR not available, results will be limited to non-OCR fields")
    
    # Validate each frame
    results = []
    field_stats = {}  # field -> {matched: 0, mismatched: 0, missing: 0}
    invalid_case_map = load_invalid_case_map()
    debug_dir = Path("debug") / "validation_roi_debug"
    debug_dir.mkdir(parents=True, exist_ok=True)
    roi_records: List[Dict[str, Any]] = []
    
    for frame_info in frame_list:
        frame_file = frame_info.get("file")
        label_file = frame_info.get("label", frame_file.replace(".png", ".json"))
        
        frame_path = frames_dir / frame_file
        label_path = labels_dir / label_file
        
        if not frame_path.exists():
            print(f"Frame not found: {frame_path}")
            continue
        if not label_path.exists():
            print(f"Label not found: {label_path}")
            continue
        
        print(f"Validating: {frame_file}...")
        validation = validate_frame(frame_path, label_path, parser)
        results.append(validation)
        try:
            roi_records.extend(
                parser.export_problem_roi_artifacts(
                    image_path=str(frame_path),
                    frame_name=frame_file,
                    output_dir=str(debug_dir)
                )
            )
        except Exception as e:
            print(f"ROI debug export failed for {frame_file}: {e}")
        
        # Update field stats
        for f in validation.matched_fields:
            if f not in field_stats:
                field_stats[f] = {"matched": 0, "mismatched": 0, "missing": 0}
            field_stats[f]["matched"] += 1
        
        for fc in validation.mismatched_fields:
            fname = fc.field_name if isinstance(fc, FieldComparison) else str(fc)
            if fname not in field_stats:
                field_stats[fname] = {"matched": 0, "mismatched": 0, "missing": 0}
            field_stats[fname]["mismatched"] += 1
        
        for f in validation.missing_fields:
            if f not in field_stats:
                field_stats[f] = {"matched": 0, "mismatched": 0, "missing": 0}
            field_stats[f]["missing"] += 1
    
    # Calculate summary
    total_frames = len(results)
    full_match = sum(1 for r in results if r.accuracy >= 0.95 and not r.parser_error)
    partial_match = sum(1 for r in results if 0.5 <= r.accuracy < 0.95 and not r.parser_error)
    failed = sum(1 for r in results if r.accuracy < 0.5 or r.parser_error)
    
    # Field accuracy
    field_accuracy = {}
    for fname, stats in field_stats.items():
        total = stats["matched"] + stats["mismatched"] + stats["missing"]
        if total > 0:
            field_accuracy[fname] = {
                "accuracy": round(stats["matched"] / total * 100, 1),
                "matched": stats["matched"],
                "mismatched": stats["mismatched"],
                "missing": stats["missing"],
                "total": total
            }

    grouped_totals: Dict[str, Dict[str, int]] = {
        k: {"matched": 0, "mismatched": 0, "missing": 0}
        for k in ("players_left", "seats[*].nick", "seats[*].stack_chips", "seats[*].stack_bb", "pot_bb", "pot_chips", "chat_raw")
    }
    for fname, stats in field_stats.items():
        if fname == "players_left":
            tgt = "players_left"
        elif fname.startswith("seats[") and fname.endswith(".nick"):
            tgt = "seats[*].nick"
        elif fname.startswith("seats[") and fname.endswith(".stack_chips"):
            tgt = "seats[*].stack_chips"
        elif fname.startswith("seats[") and fname.endswith(".stack_bb"):
            tgt = "seats[*].stack_bb"
        elif fname == "pot_bb":
            tgt = "pot_bb"
        elif fname == "pot_chips":
            tgt = "pot_chips"
        elif fname == "chat_raw":
            tgt = "chat_raw"
        else:
            continue
        grouped_totals[tgt]["matched"] += stats["matched"]
        grouped_totals[tgt]["mismatched"] += stats["mismatched"]
        grouped_totals[tgt]["missing"] += stats["missing"]

    field_group_accuracy = {}
    for gname, stats in grouped_totals.items():
        total = stats["matched"] + stats["mismatched"] + stats["missing"]
        if total == 0:
            continue
        field_group_accuracy[gname] = {
            "accuracy": round(stats["matched"] / total * 100, 1),
            "matched": stats["matched"],
            "mismatched": stats["mismatched"],
            "missing": stats["missing"],
            "total": total,
        }
    
    roi_evidence = build_roi_evidence(roi_records)
    evidence_path = Path("validation_roi_evidence.json")
    with open(evidence_path, "w", encoding="utf-8") as f:
        json.dump({
            "artifacts_root": str(debug_dir),
            "artifact_types": [
                "raw_crops.players_left",
                "raw_crops.seat_name",
                "raw_crops.seat_stack",
                "remap_crops.players_left",
                "remap_crops.seat_name",
                "remap_crops.seat_stack",
                "overlay_problem_rois"
            ],
            "records_count": len(roi_records),
            "evidence": roi_evidence
        }, f, indent=2, ensure_ascii=False)

    vision_stats = parser.get_vision_stats() if hasattr(parser, "get_vision_stats") else {}
    parser_errors = sum(1 for r in results if r.parser_error)
    mismatches_total = sum(len(r.mismatched_fields) for r in results)
    missing_total = sum(len(r.missing_fields) for r in results)
    matched_checks_total = sum(len(r.matched_fields) for r in results)
    total_checks = matched_checks_total + mismatches_total

    invalid_case_breakdown: Dict[str, int] = {}
    excluded_invalid_cases = 0
    for r in results:
        for fc in r.mismatched_fields:
            if not isinstance(fc, FieldComparison):
                continue
            cat = invalid_case_map.get((r.frame_name, fc.field_name))
            if cat in INVALID_BENCHMARK_CATEGORIES:
                excluded_invalid_cases += 1
                invalid_case_breakdown[cat] = invalid_case_breakdown.get(cat, 0) + 1

    valid_checks_total = max(0, total_checks - excluded_invalid_cases)
    accuracy_full = round((matched_checks_total / total_checks) * 100, 2) if total_checks > 0 else 0.0
    accuracy_benchmark_valid = round((matched_checks_total / valid_checks_total) * 100, 2) if valid_checks_total > 0 else 0.0

    # Build report
    report = {
        "summary": {
            "total_frames": total_frames,
            "parser_errors": parser_errors,
            "missing_fields_total": missing_total,
            "mismatches_total": mismatches_total,
            "full_match_95pct": full_match,
            "partial_match_50_95pct": partial_match,
            "failed_under_50pct": failed,
            "overall_accuracy": round(sum(r.accuracy for r in results) / total_frames * 100, 1) if total_frames > 0 else 0,
            "accuracy_full": accuracy_full,
            "accuracy_benchmark_valid": accuracy_benchmark_valid,
            "excluded_invalid_cases": excluded_invalid_cases,
            "invalid_case_breakdown": invalid_case_breakdown,
            "layout_scope_requested": scope,
            "layout_scope_effective": active_scope,
            "dataset_layout_separated": has_layout_subdirs,
            "frames_by_layout_discovered": layout_counts_discovered,
            "frames_by_layout_selected": layout_counts_selected,
            "excluded_layout_separated": excluded_layout_separated,
        },
        "accuracy_full": accuracy_full,
        "accuracy_benchmark_valid": accuracy_benchmark_valid,
        "excluded_invalid_cases": excluded_invalid_cases,
        "invalid_case_breakdown": invalid_case_breakdown,
        "validation_mode": resolved_mode,
        "vision": vision_stats,
        "field_group_accuracy": field_group_accuracy,
        "field_accuracy": dict(sorted(field_accuracy.items(), key=lambda x: x[1]["accuracy"], reverse=True)),
        "roi_debug_evidence_path": str(evidence_path),
        "frame_results": [
            {
                "frame": r.frame_name,
                "accuracy": round(r.accuracy * 100, 1),
                "matched_count": len(r.matched_fields),
                "mismatched_count": len(r.mismatched_fields),
                "missing_count": len(r.missing_fields),
                "parser_error": r.parser_error,
                "mismatched_details": [
                    {
                        "field": fc.field_name,
                        "expected": fc.expected,
                        "actual": fc.actual,
                        "benchmark_valid": invalid_case_map.get((r.frame_name, fc.field_name)) not in INVALID_BENCHMARK_CATEGORIES,
                        "category": invalid_case_map.get((r.frame_name, fc.field_name)),
                    }
                    for fc in r.mismatched_fields if isinstance(fc, FieldComparison)
                ][:10]  # Limit details
            }
            for r in results
        ]
    }
    
    # Save report
    output_file = Path(output_path)
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    
    return report


def main():
    parser = argparse.ArgumentParser(description="Validate frame parser on golden dataset.")
    parser.add_argument("--dataset-dir", default="dataset/golden")
    parser.add_argument("--output", default="validation_report.json")
    parser.add_argument(
        "--vision-mode",
        default=os.getenv("VISION_MODE", "classic_only"),
        choices=["classic_only", "vision_only", "hybrid", "vision_first_then_classic", "classic_first_then_vision"],
    )
    parser.add_argument("--roi-template", default="roi-template-v2.json")
    parser.add_argument(
        "--layout-scope",
        default="8max",
        choices=["auto", "all", "8max", "6max"],
        help="Dataset layout subset. Default is 8max for active benchmark mode.",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("FRAME PARSER VALIDATION ON GOLDEN DATASET")
    print("=" * 60)
    print()
    
    report = run_validation(
        dataset_dir=args.dataset_dir,
        output_path=args.output,
        vision_mode=args.vision_mode,
        roi_template_path=args.roi_template,
        layout_scope=args.layout_scope,
    )
    
    print()
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Total frames: {report['summary']['total_frames']}")
    print(f"Parser errors: {report['summary']['parser_errors']}")
    print(f"Missing fields total: {report['summary']['missing_fields_total']}")
    print(f"Mismatches total: {report['summary']['mismatches_total']}")
    print(f"Validation mode: {report.get('validation_mode')}")
    print(f"Full match (>=95%): {report['summary']['full_match_95pct']}")
    print(f"Partial match (50-95%): {report['summary']['partial_match_50_95pct']}")
    print(f"Failed (<50%): {report['summary']['failed_under_50pct']}")
    print(f"Overall accuracy: {report['summary']['overall_accuracy']}%")
    print(f"Accuracy full: {report['summary'].get('accuracy_full', 0)}%")
    print(f"Accuracy benchmark-valid: {report['summary'].get('accuracy_benchmark_valid', 0)}%")
    print(f"Excluded invalid cases: {report['summary'].get('excluded_invalid_cases', 0)}")
    print(f"Invalid case breakdown: {report['summary'].get('invalid_case_breakdown', {})}")
    print(f"Layout scope requested: {report['summary'].get('layout_scope_requested')}")
    print(f"Layout scope effective: {report['summary'].get('layout_scope_effective')}")
    print(f"Frames by layout discovered: {report['summary'].get('frames_by_layout_discovered', {})}")
    print(f"Frames by layout selected: {report['summary'].get('frames_by_layout_selected', {})}")
    print(f"Excluded layout-separated: {report['summary'].get('excluded_layout_separated', 0)}")
    print()
    print("TOP FIELDS BY ACCURACY:")
    for fname, stats in list(report['field_accuracy'].items())[:10]:
        print(f"  {fname}: {stats['accuracy']}% ({stats['matched']}/{stats['total']})")
    print()
    print("BOTTOM FIELDS BY ACCURACY:")
    for fname, stats in list(report['field_accuracy'].items())[-5:]:
        print(f"  {fname}: {stats['accuracy']}% ({stats['matched']}/{stats['total']})")
    print()
    print(f"Report saved to: {args.output}")
    if "roi_debug_evidence_path" in report:
        print(f"ROI evidence saved to: {report['roi_debug_evidence_path']}")

    print()
    print("KEY FIELD ACCURACY:")
    for key in ["players_left", "seats[*].nick", "seats[*].stack_chips", "seats[*].stack_bb", "pot_bb", "pot_chips", "chat_raw"]:
        stats = report.get("field_group_accuracy", {}).get(key)
        if stats:
            print(f"  {key}: {stats['accuracy']}% ({stats['matched']}/{stats['total']})")

    vision = report.get("vision", {}) or {}
    if vision:
        print()
        print("VISION COST SUMMARY:")
        print(f"  total API calls: {vision.get('total_calls', 0)}")
        print(f"  calls by zone: {vision.get('calls_by_zone', {})}")
        print(f"  cache hits: {vision.get('cache_hits', 0)}")
        print(f"  skipped by diff: {vision.get('skipped_by_diff', 0)}")
        print(f"  skipped by interval: {vision.get('skipped_by_interval', 0)}")
        print(f"  estimated cost: ${vision.get('estimated_cost_total', 0.0)}")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
