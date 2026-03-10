#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Simple test that writes to file."""

import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

def main():
    output_lines = []
    
    def log(msg):
        output_lines.append(str(msg))
    
    log("=" * 60)
    log("TEST: Single Frame Parsing with Manual ROI")
    log("=" * 60)
    
    # Check input
    sample_path = Path("samples/frames/Screenshot_1.png")
    if not sample_path.exists():
        log(f"ERROR: Sample not found: {sample_path}")
        write_output(output_lines)
        return
    
    try:
        from app.parsers.frame_parser import FrameParser
        from app.pipeline.hand_pipeline import HandPipeline
        from app.roi.roi_registry import load_roi_template
        
        # Load ROI template
        log("\n1. Loading ROI template...")
        template = load_roi_template("roi-template-v2.json")
        log(f"   Resolution: {template.resolution}")
        log(f"   Layout code: {template.layout_code}")
        log(f"   Chat regions: {list(template.chat_regions.keys())}")
        log(f"   Table regions: {list(template.table_regions.keys())}")
        log(f"   Seats defined: {len(template.seats)}")
        
        # Parse frame
        log("\n2. Parsing frame...")
        parser = FrameParser(
            roi_template_path="roi-template-v2.json",
            debug_mode=True,
            debug_output_dir="debug",
            use_ocr_stub=False
        )
        
        result = parser.parse(str(sample_path))
        
        # Check seat blocks
        log("\n3. Checking seat blocks...")
        active_seats = [s for s in result.seats if s.seat_active]
        log(f"   Active seats: {len(active_seats)}/8")
        
        for seat in result.seats:
            status = "ACTIVE" if seat.seat_active else "INACTIVE"
            nick = seat.nick or "(no nick)"
            stack = seat.stack_chips if seat.stack_chips else "(no stack)"
            log(f"   Seat {seat.seat_no} ({seat.position_name or '?'}): {status} | nick={nick} | stack={stack}")
        
        # Check chat parsing
        log("\n4. Checking chat parsing...")
        log(f"   Chat raw length: {len(result.table_context.chat_raw or '')}")
        log(f"   Chat events: {len(result.table_context.chat_events)}")
        
        if result.table_context.chat_events:
            log("   First 5 events:")
            for event in result.table_context.chat_events[:5]:
                event_type = event.get("event_type", "?")
                player = event.get("player_name", "N/A")
                amount = event.get("amount", "")
                log(f"     - {event_type}: {player} {amount}")
        
        # Check seat map
        log("\n5. Seat map from table:")
        log(f"   {result.table_context.seat_map}")
        
        # Check players from chat
        log("\n6. Players from chat:")
        log(f"   {result.table_context.players_from_chat}")
        
        # Check hand ID
        log("\n7. Hand ID:")
        log(f"   {result.table_context.hand_id}")
        
        # Summary
        log("\n" + "=" * 60)
        log("SUMMARY")
        log("=" * 60)
        log(f"Parse time: {result.parser_meta.parse_duration_ms}ms")
        log(f"Confidence: {result.confidence.overall}")
        log(f"Active seats: {len(active_seats)}/8")
        log(f"Chat events: {len(result.table_context.chat_events)}")
        
        # Save result JSON
        output_path = Path("debug/test_result.json")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        output_data = result.model_dump()
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        log(f"\nSaved result to: {output_path}")
        
        # Test hand pipeline
        log("\n" + "=" * 60)
        log("HAND PIPELINE TEST")
        log("=" * 60)
        
        pipeline = HandPipeline(
            roi_template_path="roi-template-v2.json",
            debug_mode=True,
            debug_output_dir="debug"
        )
        
        hand_result = pipeline.parse_single_frame(str(sample_path))
        
        log(f"Success: {hand_result.success}")
        log(f"Frames processed: {hand_result.frames_processed}")
        log(f"Chat lines found: {hand_result.chat_lines_found}")
        log(f"Events extracted: {hand_result.events_extracted}")
        
        if hand_result.hand:
            hand = hand_result.hand
            log(f"\nHand ID: {hand.hand_id}")
            log(f"Players: {hand.players}")
            log(f"Seat map: {hand.seat_map}")
            log(f"Starting stacks: {hand.starting_stacks}")
            log(f"Actions count: {len(hand.actions)}")
            log(f"Winners count: {len(hand.winners)}")
            
            # Save hand JSON
            hand_output_path = Path("debug/test_hand_result.json")
            output_data = hand_result.model_dump()
            output_data["hand"] = hand.model_dump()
            
            with open(hand_output_path, "w", encoding="utf-8") as f:
                json.dump(output_data, f, indent=2, ensure_ascii=False)
            log(f"\nSaved hand result to: {hand_output_path}")
        
        # Errors
        if hand_result.errors:
            log(f"\nErrors: {hand_result.errors}")
        if hand_result.warnings:
            log(f"Warnings: {hand_result.warnings}")
        
    except Exception as e:
        import traceback
        log(f"ERROR: {e}")
        log(traceback.format_exc())
    
    write_output(output_lines)


def write_output(lines):
    output_path = Path("debug/test_output.txt")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Output written to: {output_path}")


if __name__ == "__main__":
    main()
