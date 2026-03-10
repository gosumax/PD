# Frame Parser Contract

## Purpose
Определить точный контракт input/output для первого детерминированного parser layer.

## Scope
- PokerDom only
- single layout only
- preflop-focused MVP
- offline parsing
- no HUD
- no realtime overlay

## Input
The frame parser receives:
- image path or frame buffer
- roi template id
- optional frame index
- optional import job id

## Mandatory output object
```json
{
  "frame_index": 0,
  "room": "PokerDom",
  "layout_code": "default_single_table",
  "table_size_max": 8,
  "players_left": 0,
  "paid_places": 0,
  "stage_code": "unknown",
  "stage_color_code": "unknown",
  "pot_bb": null,
  "hero_cards": [],
  "seats": [],
  "confidence": {
    "overall": 0.0,
    "low_fields": []
  },
  "debug": {
    "roi_crops": [],
    "debug_image_path": ""
  }
}
```

## Seat object
Each seat item must support:
- seat_no
- nick
- stack_bb
- action_label_raw
- parsed_action_type
- sizing_bb
- shown_cards
- has_dealer_button
- seat_active
- confidence_score
- confidence_low_fields

## Parsing rules
1. Parser reads only configured ROI zones.
2. Parser never invents missing values.
3. Any weak read must be marked with confidence_low.
4. Output must preserve raw text where useful.
5. Parser must remain deterministic for the same frame.

## Non-goals
- no sequence reconstruction here
- no postflop interpretation
- no player profiling here
- no aggregation here

## Error handling
If a field is unreadable:
- set parsed value to null when appropriate
- include raw text if available
- add field name into confidence.low_fields
- do not fail entire frame unless file itself is unreadable

## Success criteria for v1
- nick read is stable on test dataset
- stack_bb read is stable on test dataset
- stage banner color is stable on test dataset
- shown cards are extracted when clearly visible
- action label and sizing are extracted when clearly visible
