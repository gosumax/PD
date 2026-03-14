# Postflop Fullrun Failure Breakdown

```json
{
  "version": "postflop_fullrun_failure_breakdown_v1",
  "full_run_dir": "debug\\stage9_full_run_eval\\2026-03-12 11-34-52_0.000-196.350_2026-03-14_20-53-28",
  "targeted_run_dir": "debug\\stage8_order_state_remediation_targeted\\2026-03-12 11-34-52_40.000-80.000_2026-03-14_20-30-59",
  "summary": {
    "full": {
      "unresolved_before_total": 2,
      "recovered_total": 0,
      "unresolved_after_total": 2,
      "hands_with_recovery_help_count": 0
    },
    "targeted": {
      "unresolved_before_total": 2,
      "recovered_total": 2,
      "unresolved_after_total": 0,
      "hands_with_recovery_help_count": 1
    },
    "delta_full_minus_targeted": {
      "recovered_total": -2.0,
      "unresolved_after_total": 2.0
    }
  },
  "where_it_breaks": {
    "actor_recovery": {
      "bridge_conflict_contamination": 2,
      "no_viable_order_basis": 2,
      "multiple_candidates": 0
    },
    "street_order": {
      "missing_next_actor_pointer": 2,
      "insufficient_street_local_active_seats": 2,
      "order_state_denied_by_conflict_control": 2
    },
    "street_transition": {
      "street_transition_state_lost": 0,
      "cycle_state_not_initialized": 0,
      "order_state_lost_during_merge": 0
    },
    "candidate_narrowing": {
      "multiple_remaining_candidates": 0,
      "no_remaining_candidates": 2,
      "relaxed_pool_exceeds_guardrail": 2
    },
    "merge_conflict_influence": {
      "order_state_poisoned_by_conflicting_anchors": 2,
      "bridge_conflict_denied_global_basis": 2,
      "order_state_present_but_marked_unusable_too_aggressively": 2
    }
  },
  "fullrun_hands_with_postflop_pressure": [
    {
      "hand_id": "implicit_58",
      "before": 2,
      "after": 2,
      "recovered": 0,
      "global_basis_tier": "weak_order_basis",
      "global_basis_allow_postflop_recovery_usage": false,
      "local_pointer_support_events": 0,
      "minimal_safe_basis_used_events": 0,
      "failure_reason_counts": {
        "postflop_failure_bridge_conflict_contamination": 2,
        "postflop_failure_no_viable_order_basis": 2
      },
      "order_basis_failure_reason_counts": {
        "bridge_conflict_denied_global_basis": 2,
        "insufficient_street_local_active_seats": 2,
        "missing_next_actor_pointer": 2,
        "order_state_denied_by_conflict_control": 2,
        "order_state_poisoned_by_conflicting_anchors": 2,
        "order_state_present_but_marked_unusable_too_aggressively": 2
      },
      "preflop_disabled_reasons": [
        "preflop_unresolved_actor_lines",
        "preflop_actor_seat_missing"
      ]
    }
  ],
  "interpretation": [
    "Targeted ranges partially recover when local actor-order basis is coherent enough for bounded narrowing.",
    "Full run fails when merge conflicts contaminate order-state basis and postflop pointer/candidate narrowing collapses.",
    "Bounded recovery should stay conservative: recover only with explicit local order support, otherwise keep ambiguous."
  ]
}
```
