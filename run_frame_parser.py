#!/usr/bin/env python
"""Frame Parser CLI entry point.

Chat-first architecture:
- Parse chat region for actions (primary source)
- Parse table region for seat mapping and stacks (support)
- Multi-frame aggregation for stability

Usage:
    python run_frame_parser.py --input "samples/frames/example.png" --roi "roi-template-v2.json"
    python run_frame_parser.py --input "samples/frames/example.png" --debug
    python run_frame_parser.py --input "samples/frames/*.png" --multi
"""

import argparse
import json
import sys
import glob
from pathlib import Path

from app.parsers.frame_parser import FrameParser
from app.pipeline.hand_pipeline import HandPipeline
from app.debug.debug_writer import ensure_debug_dirs


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Parse PokerDom screenshot(s) with chat-first architecture."
    )
    parser.add_argument(
        "--input", "-i",
        required=True,
        help="Path to input screenshot (PNG/JPG) or glob pattern for multiple frames"
    )
    parser.add_argument(
        "--roi", "-r",
        default="roi-template-v2.json",
        help="Path to ROI template JSON (default: roi-template-v2.json)"
    )
    parser.add_argument(
        "--output", "-o",
        default=None,
        help="Output JSON path (default: debug/<hash>_result.json)"
    )
    parser.add_argument(
        "--debug", "-d",
        action="store_true",
        help="Enable debug mode (save crops, debug image, raw OCR)"
    )
    parser.add_argument(
        "--debug-dir",
        default="debug",
        help="Debug output directory (default: debug)"
    )
    parser.add_argument(
        "--stub-ocr",
        action="store_true",
        help="Use stub OCR (for testing without tesseract)"
    )
    parser.add_argument(
        "--quiet", "-q",
        action="store_true",
        help="Suppress non-error output"
    )
    parser.add_argument(
        "--multi", "-m",
        action="store_true",
        help="Enable multi-frame aggregation mode"
    )
    parser.add_argument(
        "--legacy",
        action="store_true",
        help="Use legacy ROI template (roi-template.json)"
    )

    args = parser.parse_args()

    # Determine ROI template
    roi_path = Path(args.roi if not args.legacy else "roi-template.json")
    if not roi_path.exists():
        print(f"Error: ROI template not found: {roi_path}", file=sys.stderr)
        return 1

    # Expand glob pattern for input paths
    input_pattern = args.input
    if "*" in input_pattern or "?" in input_pattern:
        input_paths = sorted(glob.glob(input_pattern))
    else:
        input_paths = [input_pattern]
    
    if not input_paths:
        print(f"Error: No input files found: {args.input}", file=sys.stderr)
        return 1
    
    # Validate all inputs exist
    for p in input_paths:
        if not Path(p).exists():
            print(f"Error: Input file not found: {p}", file=sys.stderr)
            return 1

    # Ensure debug dir if needed
    if args.debug:
        ensure_debug_dirs(args.debug_dir)

    # Multi-frame mode or single frame
    if args.multi or len(input_paths) > 1:
        return run_multi_frame(input_paths, args)
    else:
        return run_single_frame(input_paths[0], args)


def run_single_frame(input_path: str, args) -> int:
    """Run parser on a single frame."""
    if not args.quiet:
        print(f"Parsing: {input_path}")
        if args.debug:
            print(f"Debug mode: ON")
            print(f"Debug dir: {args.debug_dir}")

    # Use pipeline for chat-first parsing
    pipeline = HandPipeline(
        roi_template_path=str(args.roi) if not args.legacy else "roi-template.json",
        debug_mode=args.debug,
        debug_output_dir=args.debug_dir,
        use_ocr_stub=args.stub_ocr
    )
    
    result = pipeline.parse_single_frame(input_path)
    
    # Output
    if result.hand:
        output_data = result.model_dump()
        output_data["hand"] = result.hand.model_dump()
    else:
        output_data = result.model_dump()

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        if not args.quiet:
            print(f"Result saved: {output_path}")
    else:
        # Print to stdout
        print(json.dumps(output_data, indent=2, ensure_ascii=False))

    if not args.quiet:
        print_summary(result)

    return 0 if result.success else 1


def run_multi_frame(input_paths: list, args) -> int:
    """Run parser on multiple frames with aggregation."""
    if not args.quiet:
        print(f"Parsing {len(input_paths)} frames...")
        if args.debug:
            print(f"Debug mode: ON")
            print(f"Debug dir: {args.debug_dir}")

    pipeline = HandPipeline(
        roi_template_path=str(args.roi) if not args.legacy else "roi-template.json",
        debug_mode=args.debug,
        debug_output_dir=args.debug_dir,
        use_ocr_stub=args.stub_ocr
    )
    
    result = pipeline.parse_hand(input_paths)
    
    # Output
    output_data = result.model_dump()
    if result.hand:
        output_data["hand"] = result.hand.model_dump()

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        if not args.quiet:
            print(f"Result saved: {output_path}")
    else:
        print(json.dumps(output_data, indent=2, ensure_ascii=False))

    if not args.quiet:
        print_summary(result)

    return 0 if result.success else 1


def print_summary(result) -> None:
    """Print parsing summary."""
    print(f"\nSummary:")
    print(f"  Success: {result.success}")
    print(f"  Frames processed: {result.frames_processed}")
    print(f"  Chat lines found: {result.chat_lines_found}")
    print(f"  Events extracted: {result.events_extracted}")
    
    if result.hand:
        hand = result.hand
        print(f"\nHand:")
        if hand.hand_id:
            print(f"  Hand ID: {hand.hand_id}")
        print(f"  Players: {len(hand.players)}")
        print(f"  Actions: {len(hand.actions)}")
        if hand.winners:
            print(f"  Winners: {len(hand.winners)}")
        if hand.confidence_summary:
            print(f"  Overall confidence: {hand.overall_confidence}")
    
    if result.warnings:
        print(f"\nWarnings:")
        for w in result.warnings:
            print(f"  - {w}")
    
    if result.errors:
        print(f"\nErrors:")
        for e in result.errors:
            print(f"  - {e}")


if __name__ == "__main__":
    sys.exit(main())
