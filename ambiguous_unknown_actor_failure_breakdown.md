# Ambiguous Unknown Actor Failure Breakdown

```json
{
  "version": "ambiguous_unknown_actor_failure_breakdown_v1",
  "scope": "unit_test_regression_root_cause",
  "target_test_file": "tests/test_structural_validation_and_exclusion.py",
  "target_failures": [
    "test_ambiguous_unknown_actor_stays_unresolved",
    "test_gq_confusion_bonus_guard_low_margin_keeps_unresolved",
    "test_non_gq_token_does_not_get_bonus_resolution"
  ],
  "exact_root_cause": {
    "failure_class": "preflop_actor_derivation_breakdown_via_order_fill_overreach",
    "technical_cause": "_fill_missing_preflop_actor_seats_from_order was resolving actor and seat for events that were explicitly unresolved_ambiguous/unresolved_no_candidate, by forcing actor_resolution_mode=filled_by_actor_order and unresolved_actor=False.",
    "why_3_failures_happened": "unresolved_items lost unresolved_actor_ambiguous rows, so regression tests expecting ambiguity preservation failed."
  },
  "secondary_alignment_gaps": [
    "unknown/ambiguous signals were not severity-bounded before structural escalation",
    "reason-code alignment between unresolved_items, structural layer, and reporting was incomplete"
  ],
  "observable_evidence_before_fix": [
    "deduced_by_exclusion_events=[] but unresolved_items=[] for ambiguous unknown actor cases",
    "preflop event had actor_exclusion_status=unresolved_ambiguous yet actor_resolution_mode=filled_by_actor_order"
  ],
  "implemented_general_remediation": [
    "order-fill guardrail blocks unresolved actor statuses from forced actor/seat assignment",
    "unknown actor metadata normalized into resolution_class + reason_code",
    "severity-aware unknown actor diagnostics (low/medium/high) with structural escalation only under high-severity context",
    "reporting and quality layers consume aligned unknown actor severity/reason codes"
  ],
  "post_fix_expectation": [
    "ambiguous actor remains unresolved without safe basis",
    "single low-severity ambiguous signal does not auto-collapse structural validity",
    "repeated ambiguous + broken basis/invalid action context still invalidates hand"
  ]
}
```
