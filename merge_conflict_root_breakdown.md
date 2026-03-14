# Merge Conflict Root Breakdown

```json
{
  "version": "merge_conflict_root_breakdown_v1",
  "run_dir": "debug\\stage9_full_run_eval\\2026-03-12 11-34-52_0.000-196.350_2026-03-14_20-53-28",
  "summary": {
    "hands_considered": 3,
    "hands_with_bridge_conflicts": 3,
    "hands_with_reconstruction_damage": 3,
    "roots": [
      {
        "root": "seat_mapping",
        "total": 3,
        "reconstruction_killer": 3,
        "noise_only": 0,
        "killer_ratio": 1.0
      },
      {
        "root": "forced_anchors",
        "total": 3,
        "reconstruction_killer": 3,
        "noise_only": 0,
        "killer_ratio": 1.0
      },
      {
        "root": "active_seats",
        "total": 3,
        "reconstruction_killer": 3,
        "noise_only": 0,
        "killer_ratio": 1.0
      },
      {
        "root": "action_order",
        "total": 3,
        "reconstruction_killer": 3,
        "noise_only": 0,
        "killer_ratio": 1.0
      },
      {
        "root": "duplicates_or_contradictions",
        "total": 3,
        "reconstruction_killer": 3,
        "noise_only": 0,
        "killer_ratio": 1.0
      }
    ]
  },
  "hand_level": [
    {
      "hand_id": "implicit_0",
      "conflict_reason_codes": [
        "conflicting_action_highlight_anchors",
        "conflicting_active_seat_anchor_sets_reduced_to_intersection",
        "conflicting_anchor_snapshot:frame520",
        "conflicting_derived_forced_anchor_downgraded_by_seat_player_basis",
        "conflicting_derived_forced_anchor_unreliable_seat:seat1",
        "conflicting_derived_forced_anchor_unreliable_seat:seat2",
        "conflicting_derived_forced_anchor_unreliable_seat:seat3",
        "conflicting_derived_forced_anchor_unreliable_seat:seat4",
        "conflicting_derived_forced_anchor_unreliable_seat:seat5",
        "conflicting_derived_forced_anchor_unreliable_seat:seat8",
        "conflicting_preflop_next_actor_anchor",
        "conflicting_preflop_next_actor_anchor:majority_selected",
        "conflicting_seat_to_player_anchor:seat1",
        "conflicting_seat_to_player_anchor:seat3",
        "conflicting_seat_to_player_anchor:seat6"
      ],
      "roots_present": [
        "seat_mapping",
        "forced_anchors",
        "active_seats",
        "action_order",
        "duplicates_or_contradictions"
      ],
      "damage_signals": {
        "preflop_actor_seat_missing": true,
        "unresolved_actor_count": 2,
        "postflop_unresolved_after": 0,
        "structural_violations_count": 4
      },
      "reconstruction_damage": true
    },
    {
      "hand_id": "implicit_46",
      "conflict_reason_codes": [
        "conflicting_action_highlight_anchors",
        "conflicting_active_seat_anchor_sets_reduced_to_intersection",
        "conflicting_derived_forced_anchor_downgraded_by_seat_player_basis",
        "conflicting_derived_forced_anchor_unreliable_seat:seat2",
        "conflicting_derived_forced_anchor_unreliable_seat:seat3",
        "conflicting_preflop_next_actor_anchor",
        "conflicting_seat_to_player_anchor:seat1",
        "conflicting_seat_to_player_anchor:seat3",
        "conflicting_seat_to_player_anchor:seat4",
        "conflicting_seat_to_player_anchor:seat6",
        "conflicting_seat_to_player_anchor:seat7"
      ],
      "roots_present": [
        "seat_mapping",
        "forced_anchors",
        "active_seats",
        "action_order",
        "duplicates_or_contradictions"
      ],
      "damage_signals": {
        "preflop_actor_seat_missing": false,
        "unresolved_actor_count": 3,
        "postflop_unresolved_after": 0,
        "structural_violations_count": 0
      },
      "reconstruction_damage": true
    },
    {
      "hand_id": "implicit_58",
      "conflict_reason_codes": [
        "conflicting_action_highlight_anchors",
        "conflicting_active_seat_anchor_sets_reduced_to_intersection",
        "conflicting_derived_forced_anchor_downgraded_by_seat_player_basis",
        "conflicting_derived_forced_anchor_unreliable_seat:seat1",
        "conflicting_derived_forced_anchor_unreliable_seat:seat2",
        "conflicting_derived_forced_anchor_unreliable_seat:seat3",
        "conflicting_preflop_next_actor_anchor",
        "conflicting_preflop_next_actor_anchor:majority_selected",
        "conflicting_seat_to_player_anchor:seat1",
        "conflicting_seat_to_player_anchor:seat1:majority_selected",
        "conflicting_seat_to_player_anchor:seat3",
        "conflicting_seat_to_player_anchor:seat3:majority_selected",
        "conflicting_seat_to_player_anchor:seat4",
        "conflicting_seat_to_player_anchor:seat4:majority_selected",
        "conflicting_seat_to_player_anchor:seat6",
        "conflicting_seat_to_player_anchor:seat6:majority_selected",
        "conflicting_seat_to_player_anchor:seat7",
        "conflicting_seat_to_player_anchor:seat7:majority_selected"
      ],
      "roots_present": [
        "seat_mapping",
        "forced_anchors",
        "active_seats",
        "action_order",
        "duplicates_or_contradictions"
      ],
      "damage_signals": {
        "preflop_actor_seat_missing": true,
        "unresolved_actor_count": 5,
        "postflop_unresolved_after": 2,
        "structural_violations_count": 3
      },
      "reconstruction_damage": true
    }
  ]
}
```
