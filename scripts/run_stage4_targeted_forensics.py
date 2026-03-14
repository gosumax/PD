#!/usr/bin/env python
"""Stage 4 targeted forensic diagnostics for targeted-vs-full remediation."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import run_parallel_chunk_live_eval as parallel_eval

ORDER_BASIS_LEVEL_CONFIRMED = "confirmed_order_basis"
ORDER_BASIS_LEVEL_USABLE_DERIVED = "usable_derived_order_basis"
ORDER_BASIS_LEVEL_WEAK = "weak_order_basis"
ORDER_BASIS_LEVEL_UNUSABLE = "unusable_order_basis"


def _safe_int(value: Any) -> Optional[int]:
    try:
        if value is None:
            return None
        return int(value)
    except Exception:
        return None


def _safe_float(value: Any) -> Optional[float]:
    try:
        if value is None:
            return None
        return float(value)
    except Exception:
        return None


def _json_load(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return payload if isinstance(payload, dict) else {}


def _json_dump(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(payload), ensure_ascii=False, indent=2), encoding="utf-8")


def _load_live_eval(run_dir: Path) -> Dict[str, Any]:
    merged = _json_load(run_dir / "merged_live_eval_report.json")
    if merged:
        return merged
    return _json_load(run_dir / "live_eval_report.json")


def _load_canonical_events(run_dir: Path) -> List[Dict[str, Any]]:
    merged = _json_load(run_dir / "merged_canonical.json")
    if not merged:
        merged = _json_load(run_dir / "canonical.json")
    return [dict(row) for row in list(merged.get("canonical_events") or []) if isinstance(row, dict)]


def _load_chunk_bridge_rows(run_dir: Path) -> List[Dict[str, Any]]:
    manifest = _json_load(run_dir / "chunk_manifest.json")
    rows: List[Dict[str, Any]] = []
    for item in list(manifest.get("chunk_manifests") or []):
        if not isinstance(item, dict):
            continue
        chunk = dict(item.get("chunk") or {})
        canonical_path = Path(str((item.get("artifacts") or {}).get("canonical_json") or ""))
        payload = _json_load(canonical_path)
        rows.extend(parallel_eval._normalize_chunk_bridge_rows(payload, fallback_chunk=chunk))
    return rows


def _aggregate_counts(values: Iterable[str]) -> Dict[str, int]:
    counter: Counter[str] = Counter(str(v) for v in values if str(v).strip())
    return {str(k): int(v) for k, v in sorted(counter.items())}


def _aggregate_hand_quality_reasons(per_hand: Sequence[Mapping[str, Any]]) -> Dict[str, int]:
    values: List[str] = []
    for row in per_hand:
        for reason in list(row.get("hand_quality_reasons") or []):
            text = str(reason or "").strip()
            if text:
                values.append(text)
    return _aggregate_counts(values)


def _aggregate_preflop_disabled_reasons(per_hand: Sequence[Mapping[str, Any]]) -> Dict[str, int]:
    values: List[str] = []
    for row in per_hand:
        for reason in list(row.get("preflop_inference_disabled_reasons") or []):
            text = str(reason or "").strip()
            if text:
                values.append(text)
    return _aggregate_counts(values)


def _aggregate_postflop_reason_counts(per_hand: Sequence[Mapping[str, Any]], key: str) -> Dict[str, int]:
    counter: Counter[str] = Counter()
    for row in per_hand:
        for code, count in dict(row.get(key) or {}).items():
            code_text = str(code or "").strip()
            if not code_text:
                continue
            try:
                counter[code_text] += int(count or 0)
            except Exception:
                continue
    return {str(k): int(v) for k, v in sorted(counter.items())}


def _aggregate_postflop_order_basis_failure_counts(per_hand: Sequence[Mapping[str, Any]]) -> Dict[str, int]:
    return _aggregate_postflop_reason_counts(per_hand, "postflop_actor_recovery_order_basis_failure_reason_counts")


def _is_usable_basis_tier(value: Any) -> bool:
    tier = str(value or "").strip()
    return tier in {ORDER_BASIS_LEVEL_CONFIRMED, ORDER_BASIS_LEVEL_USABLE_DERIVED, ORDER_BASIS_LEVEL_WEAK}


def _build_general_failure_taxonomy() -> Dict[str, Any]:
    classes: List[Dict[str, Any]] = [
        {
            "failure_class": "bridge_anchor_conflict_contamination",
            "general_definition": "Conflicting merge-level bridge anchors leak into downstream seat/order basis as if fully reliable.",
            "observable_symptoms": [
                "bridge_conflict_reason_codes present together with preflop/postflop basis degradation",
                "bridge_conflict_downgrade_actions missing despite conflict-heavy bridge payload",
            ],
            "upstream_causes": [
                "cross-chunk anchor collisions near overlap boundaries",
                "majority voting without component-level downgrade controls",
            ],
            "downstream_damage": [
                "preflop actor derivation disabled or ambiguous",
                "postflop recovery unresolved due contaminated global basis",
            ],
            "current_detection_signals": [
                "inference_bridge_conflict_reason_codes",
                "bridge_conflict_control.allow_* flags",
                "preflop_disabled_reason_counts / postflop_failure_reason_counts",
            ],
            "current_weak_spots_in_pipeline": [
                "bridge merge selection ranking still uses heuristic frame/sec thresholds",
                "older runs may miss component-level bridge contribution controls",
            ],
        },
        {
            "failure_class": "seat_to_player_mapping_instability",
            "general_definition": "Seat-to-player mapping drifts across chunks/frames and no stable seat identity can be trusted.",
            "observable_symptoms": [
                "conflicting_seat_to_player_anchor:* issues",
                "actor seat derivation oscillates between mapped and unresolved states",
            ],
            "upstream_causes": [
                "OCR alias drift in nicknames",
                "partial roster evidence at boundaries",
            ],
            "downstream_damage": [
                "forced anchors become unsafe",
                "preflop/postflop actor identity confidence collapses",
            ],
            "current_detection_signals": [
                "bridge_conflict_reason_codes containing seat_to_player",
                "unknown_actor_unresolved_* counters",
            ],
            "current_weak_spots_in_pipeline": [
                "seat identity stability depends on noisy alias reconciliation",
                "conflict control previously did not always gate forced-anchor usage",
            ],
        },
        {
            "failure_class": "forced_block_coherence_loss",
            "general_definition": "Forced-bet block cannot be trusted as coherent SB/BB/ante basis.",
            "observable_symptoms": [
                "forced_block:missing_or_incoherent quality reason",
                "derived forced anchors blocked or downgraded",
            ],
            "upstream_causes": [
                "late/replayed forced events",
                "seat/player conflicts around forced anchors",
            ],
            "downstream_damage": [
                "preflop order basis weakens",
                "hand quality score drops despite otherwise stable action flow",
            ],
            "current_detection_signals": [
                "inference_derived_forced_events_count",
                "bridge_conflict_control.allow_forced_anchor_usage",
                "structural_violation_codes including forced-order errors",
            ],
            "current_weak_spots_in_pipeline": [
                "forced anchor trust now guarded, but historical outputs may still carry unguarded injections",
            ],
        },
        {
            "failure_class": "preflop_order_basis_not_usable",
            "general_definition": "Preflop order basis exists in payload form but is not usable for safe derivation.",
            "observable_symptoms": [
                "seat_order_basis:not_usable quality reason",
                "preflop_order_basis_failure_reasons populated",
            ],
            "upstream_causes": [
                "active seat basis denied by bridge conflict control",
                "missing BB/preflop anchor continuity",
            ],
            "downstream_damage": [
                "preflop actor seat derivation remains ambiguous",
                "preflop_actor_seat_missing disabled reason persists",
            ],
            "current_detection_signals": [
                "preflop_order_basis_usable == false",
                "preflop_inference_disabled_reasons",
            ],
            "current_weak_spots_in_pipeline": [
                "order basis remains sensitive to anchor sparsity in short/noisy windows",
            ],
        },
        {
            "failure_class": "preflop_actor_derivation_breakdown",
            "general_definition": "Unknown preflop actor seats cannot be derived safely under current order/seat basis.",
            "observable_symptoms": [
                "preflop_actor_seat_missing disabled reason",
                "ambiguous preflop actor derivation counters increase",
            ],
            "upstream_causes": [
                "order basis unusable",
                "actor identity ambiguity and seat-map drift",
            ],
            "downstream_damage": [
                "action-order continuity degrades into postflop",
                "quality shifts toward ambiguous/reject tiers",
            ],
            "current_detection_signals": [
                "preflop_derived_actor_seat_from_order_count",
                "preflop_ambiguous_actor_seat_derivation_count",
                "preflop_disabled_preflop_actor_seat_missing_count",
            ],
            "current_weak_spots_in_pipeline": [
                "derivation is intentionally conservative and will leave unresolved states in borderline evidence",
            ],
        },
        {
            "failure_class": "postflop_order_basis_breakdown",
            "general_definition": "Postflop order-state basis cannot produce safe next-actor inference.",
            "observable_symptoms": [
                "postflop_failure_no_viable_order_basis",
                "order_basis_failure_reason_counts spike",
            ],
            "upstream_causes": [
                "missing pointer and transition context",
                "bridge conflict denying global basis",
            ],
            "downstream_damage": [
                "postflop unresolved actors remain after recovery",
                "quality and readiness verdict degrade",
            ],
            "current_detection_signals": [
                "postflop_actor_recovery_order_basis_failure_reason_counts",
                "postflop_actor_recovery_unresolved_after_total",
            ],
            "current_weak_spots_in_pipeline": [
                "street-local recovery still depends on enough locally coherent cycle evidence",
            ],
        },
        {
            "failure_class": "postflop_candidate_pool_collapse",
            "general_definition": "Candidate actor pool either explodes (ambiguous) or collapses to zero under weak local context.",
            "observable_symptoms": [
                "postflop_multiple_remaining_candidates",
                "postflop_no_remaining_candidates",
                "postflop_relaxed_candidate_pool_exceeds_guardrail",
            ],
            "upstream_causes": [
                "fold/action progression missing or inconsistent",
                "local pointer unavailable",
            ],
            "downstream_damage": [
                "recovery remains ambiguous by design",
                "postflop failure counters increase",
            ],
            "current_detection_signals": [
                "postflop_actor_recovery_failure_reason_counts",
                "order_basis_diagnostics.street_local_basis.*candidate* counters",
            ],
            "current_weak_spots_in_pipeline": [
                "minimal-safe local recovery uses bounded heuristic candidate-pool threshold",
            ],
        },
        {
            "failure_class": "merge_level_structural_invalidity",
            "general_definition": "Merged hand violates structural action constraints independent of local parser success.",
            "observable_symptoms": [
                "invalid_action_order structural code",
                "invalid_hand_structure structural code",
            ],
            "upstream_causes": [
                "cross-boundary event contamination",
                "unresolved actor/action order breaks",
            ],
            "downstream_damage": [
                "reject-tier quality classes",
                "readiness gate and forensic verdict regressions",
            ],
            "current_detection_signals": [
                "structural_violation_codes",
                "hands_with_structural_violations_count",
            ],
            "current_weak_spots_in_pipeline": [
                "boundary suppression must avoid masking real attached structural errors",
            ],
        },
        {
            "failure_class": "boundary_fragment_misclassification",
            "general_definition": "Boundary/trailing fragment signal dominates quality class even when primary basis is strong.",
            "observable_symptoms": [
                "boundary/trailing class with no structural/unresolved damage",
                "quality collapse driven mainly by boundary markers",
            ],
            "upstream_causes": [
                "hard priority of boundary flags over strong primary basis",
                "fragment heuristics leaking into merge-level quality",
            ],
            "downstream_damage": [
                "false reject/low-tier inflation",
                "misleading readiness/forensic narratives",
            ],
            "current_detection_signals": [
                "hand_quality_class plus range_edge flags",
                "hand_quality_reasons including boundary-marker penalties",
            ],
            "current_weak_spots_in_pipeline": [
                "edge cases still depend on limited per-hand context when range metadata is sparse",
            ],
        },
        {
            "failure_class": "ocr_actor_identity_weakness",
            "general_definition": "OCR nickname drift prevents stable actor identity confirmation.",
            "observable_symptoms": [
                "unknown_actor_unresolved_ambiguous",
                "unresolved_actor_no_candidate counters",
            ],
            "upstream_causes": [
                "glyph confusion and alias drift",
                "noisy raw actor tokens",
            ],
            "downstream_damage": [
                "preflop/postflop derivation ambiguity",
                "structural checks can no longer assert actor continuity confidently",
            ],
            "current_detection_signals": [
                "unknown_unresolved_* metrics",
                "postflop_actor_recovery_ambiguous_total",
            ],
            "current_weak_spots_in_pipeline": [
                "alias normalization remains probabilistic and conservative by design",
            ],
        },
    ]
    return {
        "version": "general_failure_taxonomy_v1",
        "failure_classes": classes,
    }


def _build_bridge_hand_diagnostics(
    *,
    per_hand: Sequence[Mapping[str, Any]],
    canonical_events: Sequence[Mapping[str, Any]],
    chunk_bridge_rows: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for hand_index, row in enumerate(per_hand):
        start_event = dict(row.get("hand_start_event") or {})
        end_event = dict(row.get("hand_end_event") or {})
        open_idx = _safe_int(start_event.get("event_index"))
        close_idx = _safe_int(end_event.get("event_index"))
        close_reason = str(row.get("close_reason") or "").strip()
        pseudo_hand = {
            "hand_id": row.get("hand_id"),
            "lifecycle": {
                "open_event_index": open_idx,
                "close_event_index": close_idx,
                "closed_by": close_reason,
            },
        }
        selected_rows = parallel_eval._select_bridge_rows_for_hand(
            hand=pseudo_hand,
            canonical_events=canonical_events,
            bridge_rows=chunk_bridge_rows,
        )
        merged_bridge = parallel_eval._merge_bridge_rows_for_hand(selected_rows)
        conflict_control = dict(merged_bridge.get("bridge_conflict_control") or {})

        out.append(
            {
                "hand_index": int(hand_index),
                "hand_id": str(row.get("hand_id") or ""),
                "close_reason": close_reason,
                "open_event_index": open_idx,
                "close_event_index": close_idx,
                "selected_bridge_rows_count": int(len(selected_rows)),
                "selected_source_chunk_ids": sorted(
                    {
                        str(r.get("chunk_id") or "").strip()
                        for r in selected_rows
                        if str(r.get("chunk_id") or "").strip()
                    }
                ),
                "bridge_conflict_reason_codes": [
                    str(v)
                    for v in list(merged_bridge.get("conflict_reason_codes") or [])
                    if str(v).strip()
                ],
                "bridge_issues": [str(v) for v in list(merged_bridge.get("issues") or []) if str(v).strip()],
                "bridge_active_seats": [int(v) for v in list(merged_bridge.get("active_seats") or []) if _safe_int(v) is not None],
                "bridge_reliable_active_seats": [
                    int(v)
                    for v in list(conflict_control.get("reliable_active_seats") or [])
                    if _safe_int(v) is not None
                ],
                "bridge_confidence_tier": str(conflict_control.get("confidence_tier") or ""),
                "bridge_confidence_score": _safe_float(conflict_control.get("confidence_score")),
                "bridge_allow_active_seat_usage": bool(conflict_control.get("allow_active_seat_usage", True)),
                "bridge_allow_preflop_order_usage": bool(conflict_control.get("allow_preflop_order_usage", True)),
                "bridge_allow_postflop_recovery_usage": bool(conflict_control.get("allow_postflop_recovery_usage", True)),
                "bridge_allow_forced_anchor_usage": bool(conflict_control.get("allow_forced_anchor_usage", True)),
                "bridge_forced_anchor_candidates_count": int(_safe_int(conflict_control.get("forced_anchor_candidates_count")) or 0),
                "bridge_forced_anchor_usable_count": int(_safe_int(conflict_control.get("forced_anchor_usable_count")) or 0),
                "bridge_conflict_control_version": str(conflict_control.get("version") or ""),
                "bridge_contribution_controls": dict(conflict_control.get("contribution_controls") or {}),
                "bridge_order_basis_levels": dict(conflict_control.get("order_basis_levels") or {}),
                "bridge_order_state_basis_level": str(merged_bridge.get("order_state_basis_level") or ""),
                "bridge_order_state_component_levels": dict(merged_bridge.get("order_state_component_levels") or {}),
                "bridge_downgrade_actions": [
                    str(v)
                    for v in list(conflict_control.get("downgrade_actions") or [])
                    if str(v).strip()
                ],
                "preflop_order_basis_tier": str(row.get("preflop_order_basis_tier") or ""),
                "preflop_order_state_missing": bool(row.get("preflop_order_state_missing")),
                "preflop_order_state_weak": bool(row.get("preflop_order_state_weak")),
                "preflop_disabled_reasons": [
                    str(v)
                    for v in list(row.get("preflop_inference_disabled_reasons") or [])
                    if str(v).strip()
                ],
                "postflop_global_basis_tier": str(row.get("postflop_actor_recovery_global_basis_tier") or ""),
                "postflop_recovery_before": int(_safe_int(row.get("postflop_actor_recovery_supported_unresolved_before_count")) or 0),
                "postflop_recovery_after": int(_safe_int(row.get("postflop_actor_recovery_supported_unresolved_after_count")) or 0),
                "postflop_recovery_recovered": int(_safe_int(row.get("postflop_actor_recovery_recovered_count")) or 0),
                "postflop_recovery_failure_reason_counts": dict(row.get("postflop_actor_recovery_failure_reason_counts") or {}),
            }
        )
    return out


def _bridge_conflict_category_counts(hand_rows: Sequence[Mapping[str, Any]]) -> Dict[str, int]:
    counters: Counter[str] = Counter()
    for row in hand_rows:
        for issue in list(row.get("bridge_conflict_reason_codes") or []):
            issue_text = str(issue or "").strip()
            if not issue_text:
                continue
            if "seat_to_player" in issue_text:
                counters["seat_to_player_conflicts"] += 1
            if "derived_forced" in issue_text:
                counters["forced_anchor_conflicts"] += 1
            if "active_seat" in issue_text:
                counters["active_seat_conflicts"] += 1
            if "anchor_snapshot" in issue_text:
                counters["anchor_snapshot_conflicts"] += 1
            if "preflop_next_actor" in issue_text or "preflop_first_actor" in issue_text:
                counters["preflop_order_conflicts"] += 1
    return {str(k): int(v) for k, v in sorted(counters.items())}


def _delta_table(
    *,
    full: Mapping[str, Any],
    targeted: Mapping[str, Any],
    keys: Sequence[str],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for key in keys:
        full_value = _safe_float(full.get(key))
        targeted_value = _safe_float(targeted.get(key))
        delta = None
        if full_value is not None and targeted_value is not None:
            delta = float(full_value - targeted_value)
        rows.append(
            {
                "key": str(key),
                "full": full.get(key),
                "targeted": targeted.get(key),
                "delta_full_minus_targeted": delta,
            }
        )
    return rows


def _build_run_snapshot(
    *,
    run_dir: Path,
) -> Dict[str, Any]:
    live = _load_live_eval(run_dir)
    per_hand = [dict(row) for row in list(live.get("per_hand_report") or []) if isinstance(row, dict)]
    summary = dict(live.get("summary_metrics") or {})
    merge = dict(live.get("merge_metadata") or {})
    canonical_events = _load_canonical_events(run_dir)
    chunk_bridge_rows = _load_chunk_bridge_rows(run_dir)
    bridge_hand_diag = _build_bridge_hand_diagnostics(
        per_hand=per_hand,
        canonical_events=canonical_events,
        chunk_bridge_rows=chunk_bridge_rows,
    )
    return {
        "run_dir": str(run_dir),
        "summary_metrics": summary,
        "merge_metadata": merge,
        "per_hand_report": per_hand,
        "bridge_hand_diagnostics": bridge_hand_diag,
        "hand_quality_reason_counts": _aggregate_hand_quality_reasons(per_hand),
        "preflop_disabled_reason_counts": _aggregate_preflop_disabled_reasons(per_hand),
        "postflop_reason_code_counts": _aggregate_postflop_reason_counts(per_hand, "postflop_actor_recovery_reason_code_counts"),
        "postflop_failure_reason_counts": _aggregate_postflop_reason_counts(per_hand, "postflop_actor_recovery_failure_reason_counts"),
        "postflop_order_basis_failure_reason_counts": _aggregate_postflop_order_basis_failure_counts(per_hand),
    }


def _top_problem_hands(per_hand: Sequence[Mapping[str, Any]], *, top_n: int = 3) -> List[Dict[str, Any]]:
    scored: List[Tuple[int, Dict[str, Any]]] = []
    for row in per_hand:
        score = int(_safe_int(row.get("structural_violations_count")) or 0) * 8
        score += int(_safe_int(row.get("unresolved_actor_count")) or 0) * 6
        score += int(_safe_int(row.get("postflop_actor_recovery_supported_unresolved_after_count")) or 0) * 5
        score += int(_safe_int(row.get("inference_table_anchor_conflict_events_count")) or 0) * 3
        scored.append((score, dict(row)))
    scored.sort(key=lambda item: item[0], reverse=True)
    out: List[Dict[str, Any]] = []
    for score, row in scored[: max(1, int(top_n))]:
        out.append(
            {
                "hand_id": str(row.get("hand_id") or ""),
                "score": int(score),
                "close_reason": str(row.get("close_reason") or ""),
                "hand_quality_tier": str(row.get("hand_quality_tier") or ""),
                "hand_quality_class": str(row.get("hand_quality_class") or ""),
                "preflop_disabled_reasons": [
                    str(v) for v in list(row.get("preflop_inference_disabled_reasons") or []) if str(v).strip()
                ],
                "structural_violations_count": int(_safe_int(row.get("structural_violations_count")) or 0),
                "unresolved_actor_count": int(_safe_int(row.get("unresolved_actor_count")) or 0),
                "postflop_recovery_before": int(_safe_int(row.get("postflop_actor_recovery_supported_unresolved_before_count")) or 0),
                "postflop_recovery_after": int(_safe_int(row.get("postflop_actor_recovery_supported_unresolved_after_count")) or 0),
                "postflop_recovery_recovered": int(_safe_int(row.get("postflop_actor_recovery_recovered_count")) or 0),
                "inference_table_anchor_conflict_events_count": int(_safe_int(row.get("inference_table_anchor_conflict_events_count")) or 0),
            }
        )
    return out


def _build_forensic_diff(
    *,
    full_snapshot: Mapping[str, Any],
    targeted_snapshot: Mapping[str, Any],
) -> Dict[str, Any]:
    full_summary = dict(full_snapshot.get("summary_metrics") or {})
    targeted_summary = dict(targeted_snapshot.get("summary_metrics") or {})
    full_merge = dict(full_snapshot.get("merge_metadata") or {})
    targeted_merge = dict(targeted_snapshot.get("merge_metadata") or {})
    full_bridge_diag = [dict(row) for row in list(full_snapshot.get("bridge_hand_diagnostics") or []) if isinstance(row, dict)]
    targeted_bridge_diag = [dict(row) for row in list(targeted_snapshot.get("bridge_hand_diagnostics") or []) if isinstance(row, dict)]

    bridge_diag_full = {
        "hands_with_conflict_control_downgrade": int(
            sum(1 for row in full_bridge_diag if bool(list(row.get("bridge_downgrade_actions") or [])))
        ),
        "hands_with_active_seat_usage_blocked": int(sum(1 for row in full_bridge_diag if not bool(row.get("bridge_allow_active_seat_usage")))),
        "hands_with_preflop_order_usage_blocked": int(sum(1 for row in full_bridge_diag if not bool(row.get("bridge_allow_preflop_order_usage")))),
        "hands_with_postflop_usage_blocked": int(sum(1 for row in full_bridge_diag if not bool(row.get("bridge_allow_postflop_recovery_usage")))),
        "category_counts": _bridge_conflict_category_counts(full_bridge_diag),
    }
    bridge_diag_targeted = {
        "hands_with_conflict_control_downgrade": int(
            sum(1 for row in targeted_bridge_diag if bool(list(row.get("bridge_downgrade_actions") or [])))
        ),
        "hands_with_active_seat_usage_blocked": int(sum(1 for row in targeted_bridge_diag if not bool(row.get("bridge_allow_active_seat_usage")))),
        "hands_with_preflop_order_usage_blocked": int(sum(1 for row in targeted_bridge_diag if not bool(row.get("bridge_allow_preflop_order_usage")))),
        "hands_with_postflop_usage_blocked": int(sum(1 for row in targeted_bridge_diag if not bool(row.get("bridge_allow_postflop_recovery_usage")))),
        "category_counts": _bridge_conflict_category_counts(targeted_bridge_diag),
    }

    degradation_locus = {
        "chunk_level": bool(
            int(_safe_int(full_merge.get("chunk_inference_bridge_rows_total")) or 0)
            > int(_safe_int(targeted_merge.get("chunk_inference_bridge_rows_total")) or 0)
        ),
        "merge_level": bool(
            int(_safe_int(full_merge.get("merged_hands_with_bridge_conflicts")) or 0)
            > int(_safe_int(targeted_merge.get("merged_hands_with_bridge_conflicts")) or 0)
        ),
        "bridge_transfer": bool(int(_safe_int(full_summary.get("inference_table_anchor_conflict_events_total")) or 0) > 0),
        "preflop_actor_derivation": bool(
            int(_safe_int(full_summary.get("preflop_disabled_preflop_actor_seat_missing_count")) or 0)
            > int(_safe_int(targeted_summary.get("preflop_disabled_preflop_actor_seat_missing_count")) or 0)
        ),
        "postflop_recovery_gating": bool(
            int(_safe_int(full_summary.get("postflop_actor_recovery_unresolved_before_total")) or 0) > 0
            and int(_safe_int(full_summary.get("postflop_actor_recovery_recovered_total")) or 0) == 0
        ),
        "quality_scoring_only": bool(
            int(_safe_int(full_summary.get("hands_with_structural_violations_count")) or 0) == 0
            and int(_safe_int(full_summary.get("hands_with_unresolved_actor_count")) or 0) == 0
            and int(_safe_int(full_summary.get("hands_quality_reject_count")) or 0) > 0
        ),
    }

    return {
        "version": "stage4_forensic_diff_v1",
        "full_run_dir": full_snapshot.get("run_dir"),
        "targeted_run_dir": targeted_snapshot.get("run_dir"),
        "summary_metric_deltas": _delta_table(
            full=full_summary,
            targeted=targeted_summary,
            keys=[
                "raw_hands_count",
                "primary_hands_count",
                "hands_quality_reject_count",
                "hands_with_structural_violations_count",
                "hands_with_unresolved_actor_count",
                "inference_table_anchor_conflict_events_total",
                "preflop_disabled_insufficient_active_seats_count",
                "preflop_disabled_preflop_actor_seat_missing_count",
                "postflop_actor_recovery_unresolved_before_total",
                "postflop_actor_recovery_recovered_total",
                "postflop_actor_recovery_unresolved_after_total",
                "hands_with_postflop_actor_recovery_help_count",
            ],
        ),
        "merge_metric_deltas": _delta_table(
            full=full_merge,
            targeted=targeted_merge,
            keys=[
                "chunk_inference_bridge_rows_total",
                "merged_hands_with_bridge",
                "merged_hands_with_bridge_conflicts",
                "forced_anchors_injected",
                "postflop_recovered_actors_total",
                "postflop_ambiguous_unresolved_total",
            ],
        ),
        "reason_code_deltas": {
            "hand_quality_reasons": {
                "full": dict(full_snapshot.get("hand_quality_reason_counts") or {}),
                "targeted": dict(targeted_snapshot.get("hand_quality_reason_counts") or {}),
            },
            "preflop_disabled_reasons": {
                "full": dict(full_snapshot.get("preflop_disabled_reason_counts") or {}),
                "targeted": dict(targeted_snapshot.get("preflop_disabled_reason_counts") or {}),
            },
            "postflop_reason_codes": {
                "full": dict(full_snapshot.get("postflop_reason_code_counts") or {}),
                "targeted": dict(targeted_snapshot.get("postflop_reason_code_counts") or {}),
            },
            "postflop_failure_reasons": {
                "full": dict(full_snapshot.get("postflop_failure_reason_counts") or {}),
                "targeted": dict(targeted_snapshot.get("postflop_failure_reason_counts") or {}),
            },
        },
        "bridge_conflict_diagnostics_delta": {
            "full": bridge_diag_full,
            "targeted": bridge_diag_targeted,
        },
        "degradation_locus_assessment": degradation_locus,
        "hand_examples": {
            "full_top_problem_hands": _top_problem_hands(
                [dict(row) for row in list(full_snapshot.get("per_hand_report") or []) if isinstance(row, dict)],
                top_n=3,
            ),
            "targeted_top_problem_hands": _top_problem_hands(
                [dict(row) for row in list(targeted_snapshot.get("per_hand_report") or []) if isinstance(row, dict)],
                top_n=3,
            ),
            "full_bridge_hand_diagnostics": full_bridge_diag[:3],
            "targeted_bridge_hand_diagnostics": targeted_bridge_diag[:3],
        },
        "likely_root_cause_chain": [
            "bridge row selection at merge scope admits conflict-heavy payload from adjacent chunks/hands",
            "conflicting anchors reduce or contaminate active-seat basis and preflop order continuity",
            "preflop blockers (insufficient_active_seats / preflop_actor_seat_missing) increase on full merged path",
            "postflop recovery receives weaker order basis and falls back to ambiguous unresolved outcomes",
            "quality collapse reflects structural + unresolved actor failures, not threshold-only effects",
        ],
    }


def _build_preflop_breakdown(snapshot: Mapping[str, Any]) -> Dict[str, Any]:
    summary = dict(snapshot.get("summary_metrics") or {})
    hand_rows = [dict(row) for row in list(snapshot.get("per_hand_report") or []) if isinstance(row, dict)]
    bridge_diag = [dict(row) for row in list(snapshot.get("bridge_hand_diagnostics") or []) if isinstance(row, dict)]

    reason_to_hands: Dict[str, List[str]] = defaultdict(list)
    for row in hand_rows:
        hand_id = str(row.get("hand_id") or "")
        for reason in list(row.get("preflop_inference_disabled_reasons") or []):
            reason_text = str(reason or "").strip()
            if reason_text:
                reason_to_hands[reason_text].append(hand_id)

    bridge_map = {str(row.get("hand_id") or ""): row for row in bridge_diag}
    hand_level: List[Dict[str, Any]] = []
    for row in hand_rows:
        hand_id = str(row.get("hand_id") or "")
        bridge_row = dict(bridge_map.get(hand_id) or {})
        hand_level.append(
            {
                "hand_id": hand_id,
                "close_reason": str(row.get("close_reason") or ""),
                "preflop_disabled_reasons": [str(v) for v in list(row.get("preflop_inference_disabled_reasons") or []) if str(v).strip()],
                "bridge_reliable_active_seats": list(bridge_row.get("bridge_reliable_active_seats") or []),
                "bridge_allow_active_seat_usage": bool(bridge_row.get("bridge_allow_active_seat_usage", True)),
                "bridge_allow_preflop_order_usage": bool(bridge_row.get("bridge_allow_preflop_order_usage", True)),
                "bridge_conflict_reason_codes": [str(v) for v in list(bridge_row.get("bridge_conflict_reason_codes") or []) if str(v).strip()],
            }
        )

    return {
        "version": "stage4_preflop_state_breakdown_v1",
        "run_dir": snapshot.get("run_dir"),
        "summary": {
            "preflop_disabled_insufficient_active_seats_count": int(
                _safe_int(summary.get("preflop_disabled_insufficient_active_seats_count")) or 0
            ),
            "preflop_disabled_preflop_actor_seat_missing_count": int(
                _safe_int(summary.get("preflop_disabled_preflop_actor_seat_missing_count")) or 0
            ),
            "preflop_disabled_reason_counts": dict(snapshot.get("preflop_disabled_reason_counts") or {}),
        },
        "reason_to_hands": {k: sorted(set(v)) for k, v in sorted(reason_to_hands.items())},
        "hand_level": hand_level,
    }


def _build_postflop_failure_breakdown(snapshot: Mapping[str, Any]) -> Dict[str, Any]:
    summary = dict(snapshot.get("summary_metrics") or {})
    hand_rows = [dict(row) for row in list(snapshot.get("per_hand_report") or []) if isinstance(row, dict)]
    failing = [
        {
            "hand_id": str(row.get("hand_id") or ""),
            "close_reason": str(row.get("close_reason") or ""),
            "before": int(_safe_int(row.get("postflop_actor_recovery_supported_unresolved_before_count")) or 0),
            "after": int(_safe_int(row.get("postflop_actor_recovery_supported_unresolved_after_count")) or 0),
            "recovered": int(_safe_int(row.get("postflop_actor_recovery_recovered_count")) or 0),
            "reason_code_counts": dict(row.get("postflop_actor_recovery_reason_code_counts") or {}),
            "failure_reason_counts": dict(row.get("postflop_actor_recovery_failure_reason_counts") or {}),
            "order_basis_failure_reason_counts": dict(row.get("postflop_actor_recovery_order_basis_failure_reason_counts") or {}),
            "order_basis_diagnostics": dict(row.get("postflop_actor_recovery_order_basis_diagnostics") or {}),
            "preflop_disabled_reasons": [str(v) for v in list(row.get("preflop_inference_disabled_reasons") or []) if str(v).strip()],
        }
        for row in hand_rows
        if int(_safe_int(row.get("postflop_actor_recovery_supported_unresolved_before_count")) or 0) > 0
    ]
    return {
        "version": "stage4_postflop_recovery_failure_breakdown_v1",
        "run_dir": snapshot.get("run_dir"),
        "summary": {
            "attempted_total": int(_safe_int(summary.get("postflop_actor_recovery_attempted_total")) or 0),
            "recovered_total": int(_safe_int(summary.get("postflop_actor_recovery_recovered_total")) or 0),
            "unresolved_before_total": int(_safe_int(summary.get("postflop_actor_recovery_unresolved_before_total")) or 0),
            "unresolved_after_total": int(_safe_int(summary.get("postflop_actor_recovery_unresolved_after_total")) or 0),
            "failure_reason_counts": dict(snapshot.get("postflop_failure_reason_counts") or {}),
            "reason_code_counts": dict(snapshot.get("postflop_reason_code_counts") or {}),
            "order_basis_failure_reason_counts": dict(snapshot.get("postflop_order_basis_failure_reason_counts") or {}),
        },
        "hands_with_supported_unresolved_before": failing,
    }


def _build_postflop_order_basis_diagnostics(snapshot: Mapping[str, Any]) -> Dict[str, Any]:
    summary = dict(snapshot.get("summary_metrics") or {})
    hand_rows = [dict(row) for row in list(snapshot.get("per_hand_report") or []) if isinstance(row, dict)]
    hand_level: List[Dict[str, Any]] = []
    for row in hand_rows:
        before = int(_safe_int(row.get("postflop_actor_recovery_supported_unresolved_before_count")) or 0)
        after = int(_safe_int(row.get("postflop_actor_recovery_supported_unresolved_after_count")) or 0)
        recovered = int(_safe_int(row.get("postflop_actor_recovery_recovered_count")) or 0)
        if before <= 0 and recovered <= 0 and after <= 0:
            continue
        order_basis_diag = dict(row.get("postflop_actor_recovery_order_basis_diagnostics") or {})
        global_basis = dict(order_basis_diag.get("global_basis") or {})
        street_local_basis = dict(order_basis_diag.get("street_local_basis") or {})
        hand_level.append(
            {
                "hand_id": str(row.get("hand_id") or ""),
                "close_reason": str(row.get("close_reason") or ""),
                "postflop_recovery_before": before,
                "postflop_recovery_after": after,
                "postflop_recovery_recovered": recovered,
                "bridge_conflict_reason_codes": [
                    str(v) for v in list(row.get("inference_bridge_conflict_reason_codes") or []) if str(v).strip()
                ],
                "bridge_conflict_downgrade_actions": [
                    str(v) for v in list(row.get("inference_bridge_conflict_downgrade_actions") or []) if str(v).strip()
                ],
                "global_basis": {
                    "allow_postflop_recovery_usage": bool(global_basis.get("allow_postflop_recovery_usage", True)),
                    "active_cycle_size": int(_safe_int(global_basis.get("active_cycle_size")) or 0),
                    "postflop_first_actor_seat": _safe_int(global_basis.get("postflop_first_actor_seat")),
                    "usable": bool(global_basis.get("usable", False)),
                },
                "street_local_basis": street_local_basis,
                "minimal_safe_basis_for_recovery": dict(order_basis_diag.get("minimal_safe_basis_for_recovery") or {}),
                "failure_reason_counts": dict(row.get("postflop_actor_recovery_failure_reason_counts") or {}),
                "order_basis_failure_reason_counts": dict(
                    row.get("postflop_actor_recovery_order_basis_failure_reason_counts") or {}
                ),
            }
        )

    global_basis_denied_hands = int(
        sum(
            1
            for row in hand_level
            if not bool((dict(row.get("global_basis") or {})).get("allow_postflop_recovery_usage", True))
        )
    )
    street_local_minimal_safe_used_hands = int(
        sum(
            1
            for row in hand_level
            if int(_safe_int((dict(row.get("minimal_safe_basis_for_recovery") or {})).get("used_events_count")) or 0) > 0
        )
    )
    unresolved_after_hands = int(sum(1 for row in hand_level if int(_safe_int(row.get("postflop_recovery_after")) or 0) > 0))

    return {
        "version": "stage5_postflop_order_basis_diagnostics_v1",
        "run_dir": snapshot.get("run_dir"),
        "summary": {
            "attempted_total": int(_safe_int(summary.get("postflop_actor_recovery_attempted_total")) or 0),
            "recovered_total": int(_safe_int(summary.get("postflop_actor_recovery_recovered_total")) or 0),
            "unresolved_before_total": int(_safe_int(summary.get("postflop_actor_recovery_unresolved_before_total")) or 0),
            "unresolved_after_total": int(_safe_int(summary.get("postflop_actor_recovery_unresolved_after_total")) or 0),
            "failure_reason_counts": dict(snapshot.get("postflop_failure_reason_counts") or {}),
            "order_basis_failure_reason_counts": dict(snapshot.get("postflop_order_basis_failure_reason_counts") or {}),
            "hands_with_global_basis_denied": int(global_basis_denied_hands),
            "hands_with_minimal_safe_basis_usage": int(street_local_minimal_safe_used_hands),
            "hands_with_unresolved_after": int(unresolved_after_hands),
        },
        "hands": hand_level,
    }


def _build_bridge_conflict_diagnostics(
    *,
    full_snapshot: Mapping[str, Any],
    targeted_snapshot: Mapping[str, Any],
) -> Dict[str, Any]:
    full_rows = [dict(row) for row in list(full_snapshot.get("bridge_hand_diagnostics") or []) if isinstance(row, dict)]
    targeted_rows = [dict(row) for row in list(targeted_snapshot.get("bridge_hand_diagnostics") or []) if isinstance(row, dict)]
    return {
        "version": "stage4_bridge_conflict_diagnostics_v1",
        "full_run_dir": full_snapshot.get("run_dir"),
        "targeted_run_dir": targeted_snapshot.get("run_dir"),
        "full": {
            "hand_count": int(len(full_rows)),
            "category_counts": _bridge_conflict_category_counts(full_rows),
            "hands": full_rows,
        },
        "targeted": {
            "hand_count": int(len(targeted_rows)),
            "category_counts": _bridge_conflict_category_counts(targeted_rows),
            "hands": targeted_rows,
        },
    }


def _make_invariant_violation(
    *,
    invariant_id: str,
    hand_id: str,
    signal_confidence: str,
    evidence: Mapping[str, Any],
    remediation_status: str,
    remediation_path: Mapping[str, Any],
) -> Dict[str, Any]:
    confidence = str(signal_confidence or "low_confidence")
    issue_status = "confirmed_issue" if confidence == "confirmed" else "low_confidence_signal"
    return {
        "invariant_id": str(invariant_id),
        "hand_id": str(hand_id or ""),
        "signal_confidence": confidence,
        "issue_status": issue_status,
        "evidence": dict(evidence or {}),
        "remediation_path": {
            "status": str(remediation_status or "unknown"),
            **dict(remediation_path or {}),
        },
    }


def _build_bridge_invariant_violations(snapshot: Mapping[str, Any]) -> Dict[str, Any]:
    bridge_rows = [dict(row) for row in list(snapshot.get("bridge_hand_diagnostics") or []) if isinstance(row, dict)]
    violations: List[Dict[str, Any]] = []
    for row in bridge_rows:
        hand_id = str(row.get("hand_id") or "")
        conflict_codes = [str(v) for v in list(row.get("bridge_conflict_reason_codes") or []) if str(v).strip()]
        downgrade_actions = [str(v) for v in list(row.get("bridge_downgrade_actions") or []) if str(v).strip()]

        if conflict_codes and (
            not str(row.get("bridge_confidence_tier") or "").strip()
            or _safe_float(row.get("bridge_confidence_score")) is None
        ):
            violations.append(
                _make_invariant_violation(
                    invariant_id="bridge_contribution_has_confidence_downgrade_path",
                    hand_id=hand_id,
                    signal_confidence="confirmed",
                    evidence={
                        "bridge_conflict_reason_codes": conflict_codes,
                        "bridge_confidence_tier": row.get("bridge_confidence_tier"),
                        "bridge_confidence_score": row.get("bridge_confidence_score"),
                    },
                    remediation_status="failed",
                    remediation_path={
                        "downgrade_actions": downgrade_actions,
                        "reason": "conflict_without_confidence_path",
                    },
                )
            )

        if any("seat_to_player" in code for code in conflict_codes):
            forced_candidates = int(_safe_int(row.get("bridge_forced_anchor_candidates_count")) or 0)
            forced_allowed = bool(row.get("bridge_allow_forced_anchor_usage", True))
            if forced_candidates > 0 and forced_allowed:
                violations.append(
                    _make_invariant_violation(
                        invariant_id="forced_anchors_downgraded_under_seat_player_conflicts",
                        hand_id=hand_id,
                        signal_confidence="confirmed",
                        evidence={
                            "bridge_conflict_reason_codes": conflict_codes,
                            "bridge_forced_anchor_candidates_count": forced_candidates,
                            "bridge_allow_forced_anchor_usage": forced_allowed,
                        },
                        remediation_status="failed",
                        remediation_path={
                            "downgrade_actions": downgrade_actions,
                            "reason": "forced_anchor_still_allowed_under_seat_player_conflict",
                        },
                    )
                )
        if (
            conflict_codes
            and not bool(row.get("bridge_allow_active_seat_usage", True))
            and "disable_active_seat_basis_from_conflicted_bridge" not in set(downgrade_actions)
        ):
            violations.append(
                _make_invariant_violation(
                    invariant_id="bridge_conflict_does_not_poison_active_seat_basis",
                    hand_id=hand_id,
                    signal_confidence="low_confidence",
                    evidence={
                        "bridge_conflict_reason_codes": conflict_codes,
                        "bridge_allow_active_seat_usage": bool(row.get("bridge_allow_active_seat_usage", True)),
                    },
                    remediation_status="failed",
                    remediation_path={
                        "downgrade_actions": downgrade_actions,
                        "reason": "active_seat_basis_blocked_without_explicit_guard_action",
                    },
                )
            )

    return {
        "version": "bridge_invariant_violations_v1",
        "run_dir": snapshot.get("run_dir"),
        "violations_count": int(len(violations)),
        "violations": violations,
    }


def _build_preflop_invariant_violations(snapshot: Mapping[str, Any]) -> Dict[str, Any]:
    hand_rows = [dict(row) for row in list(snapshot.get("per_hand_report") or []) if isinstance(row, dict)]
    bridge_rows = {
        str(row.get("hand_id") or ""): dict(row)
        for row in list(snapshot.get("bridge_hand_diagnostics") or [])
        if isinstance(row, dict)
    }
    violations: List[Dict[str, Any]] = []
    for row in hand_rows:
        hand_id = str(row.get("hand_id") or "")
        bridge = dict(bridge_rows.get(hand_id) or {})
        disabled_reasons = {str(v) for v in list(row.get("preflop_inference_disabled_reasons") or []) if str(v).strip()}
        bridge_conflicts = [str(v) for v in list(bridge.get("bridge_conflict_reason_codes") or []) if str(v).strip()]
        order_basis_usable = row.get("preflop_order_basis_usable")
        next_pointer_usable = row.get("preflop_next_actor_pointer_usable")
        derived_from_order = int(_safe_int(row.get("preflop_derived_actor_seat_from_order_count")) or 0)

        if bool(derived_from_order > 0 and order_basis_usable is False):
            violations.append(
                _make_invariant_violation(
                    invariant_id="preflop_derivation_requires_usable_order_basis",
                    hand_id=hand_id,
                    signal_confidence="confirmed",
                    evidence={
                        "preflop_derived_actor_seat_from_order_count": derived_from_order,
                        "preflop_order_basis_usable": order_basis_usable,
                        "preflop_order_basis_failure_reasons": list(row.get("preflop_order_basis_failure_reasons") or []),
                    },
                    remediation_status="failed",
                    remediation_path={"reason": "order_derivation_applied_while_basis_not_usable"},
                )
            )

        if (
            "insufficient_active_seats" in disabled_reasons
            and bridge_conflicts
            and not bool(bridge.get("bridge_allow_active_seat_usage", True))
        ):
            violations.append(
                _make_invariant_violation(
                    invariant_id="insufficient_active_seats_not_from_contaminated_bridge_state",
                    hand_id=hand_id,
                    signal_confidence="confirmed",
                    evidence={
                        "preflop_disabled_reasons": sorted(disabled_reasons),
                        "bridge_conflict_reason_codes": bridge_conflicts,
                        "bridge_allow_active_seat_usage": bool(bridge.get("bridge_allow_active_seat_usage", True)),
                    },
                    remediation_status="failed",
                    remediation_path={
                        "downgrade_actions": list(bridge.get("bridge_downgrade_actions") or []),
                        "reason": "active_seat_basis_denied_and_preflop_active_seat_shortage_remains",
                    },
                )
            )

        if (
            "preflop_actor_seat_missing" in disabled_reasons
            and order_basis_usable is True
            and next_pointer_usable is False
            and int(derived_from_order) == 0
        ):
            violations.append(
                _make_invariant_violation(
                    invariant_id="preflop_pointer_and_order_basis_are_separate_conditions",
                    hand_id=hand_id,
                    signal_confidence="low_confidence",
                    evidence={
                        "preflop_order_basis_usable": order_basis_usable,
                        "preflop_next_actor_pointer_usable": next_pointer_usable,
                        "preflop_derived_actor_seat_from_order_count": derived_from_order,
                        "preflop_disabled_reasons": sorted(disabled_reasons),
                    },
                    remediation_status="failed",
                    remediation_path={"reason": "usable_order_basis_did_not_produce_any_derivation"},
                )
            )

    return {
        "version": "preflop_invariant_violations_v1",
        "run_dir": snapshot.get("run_dir"),
        "violations_count": int(len(violations)),
        "violations": violations,
    }


def _build_postflop_invariant_violations(snapshot: Mapping[str, Any]) -> Dict[str, Any]:
    hand_rows = [dict(row) for row in list(snapshot.get("per_hand_report") or []) if isinstance(row, dict)]
    violations: List[Dict[str, Any]] = []
    for row in hand_rows:
        hand_id = str(row.get("hand_id") or "")
        before = int(_safe_int(row.get("postflop_actor_recovery_supported_unresolved_before_count")) or 0)
        after = int(_safe_int(row.get("postflop_actor_recovery_supported_unresolved_after_count")) or 0)
        recovered = int(_safe_int(row.get("postflop_actor_recovery_recovered_count")) or 0)
        order_diag = dict(row.get("postflop_actor_recovery_order_basis_diagnostics") or {})
        global_basis = dict(order_diag.get("global_basis") or {})
        local_basis = dict(order_diag.get("street_local_basis") or {})
        minimal_safe = dict(order_diag.get("minimal_safe_basis_for_recovery") or {})
        failure_counts = dict(row.get("postflop_actor_recovery_failure_reason_counts") or {})

        local_pointer_support = int(
            sum(int(_safe_int((dict(stats) or {}).get("events_with_pointer_candidate")) or 0) for stats in local_basis.values())
        )
        minimal_safe_used = int(_safe_int(minimal_safe.get("used_events_count")) or 0)
        global_denied = not bool(global_basis.get("allow_postflop_recovery_usage", True))

        if before > 0 and global_denied and local_pointer_support > 0 and recovered == 0 and minimal_safe_used == 0:
            violations.append(
                _make_invariant_violation(
                    invariant_id="local_minimal_postflop_basis_allows_bounded_recovery",
                    hand_id=hand_id,
                    signal_confidence="confirmed",
                    evidence={
                        "postflop_recovery_before": before,
                        "postflop_recovery_after": after,
                        "postflop_recovery_recovered": recovered,
                        "global_basis_allow_postflop_recovery_usage": bool(global_basis.get("allow_postflop_recovery_usage", True)),
                        "local_pointer_support_events": local_pointer_support,
                        "minimal_safe_basis_used_events": minimal_safe_used,
                    },
                    remediation_status="failed",
                    remediation_path={
                        "reason": "local_basis_available_but_no_bounded_recovery_applied",
                        "failure_reason_counts": failure_counts,
                    },
                )
            )

        if int(_safe_int(failure_counts.get("postflop_failure_multiple_candidates")) or 0) > 0 and recovered > 0:
            violations.append(
                _make_invariant_violation(
                    invariant_id="ambiguous_multi_candidate_path_remains_unresolved",
                    hand_id=hand_id,
                    signal_confidence="confirmed",
                    evidence={
                        "postflop_failure_multiple_candidates": int(
                            _safe_int(failure_counts.get("postflop_failure_multiple_candidates")) or 0
                        ),
                        "postflop_recovery_recovered": recovered,
                    },
                    remediation_status="failed",
                    remediation_path={"reason": "multi_candidate_path_recovered_when_it_should_stay_ambiguous"},
                )
            )

    return {
        "version": "postflop_invariant_violations_v1",
        "run_dir": snapshot.get("run_dir"),
        "violations_count": int(len(violations)),
        "violations": violations,
    }


def _build_structural_invariant_violations(snapshot: Mapping[str, Any]) -> Dict[str, Any]:
    hand_rows = [dict(row) for row in list(snapshot.get("per_hand_report") or []) if isinstance(row, dict)]
    violations: List[Dict[str, Any]] = []
    for row in hand_rows:
        hand_id = str(row.get("hand_id") or "")
        structural_codes = {str(v) for v in list(row.get("structural_violation_codes") or []) if str(v).strip()}
        quality_class = str(row.get("hand_quality_class") or "")
        range_edge_class = str(row.get("range_edge_class") or "")
        excluded = bool(row.get("excluded_from_primary_count"))
        unresolved = int(_safe_int(row.get("unresolved_actor_count")) or 0)
        structural_count = int(_safe_int(row.get("structural_violations_count")) or 0)

        if (
            quality_class in {"boundary_fragment", "trailing_partial_fragment"}
            and not excluded
            and unresolved == 0
            and structural_count == 0
        ):
            violations.append(
                _make_invariant_violation(
                    invariant_id="boundary_fragment_logic_does_not_collapse_strong_primary_quality",
                    hand_id=hand_id,
                    signal_confidence="confirmed",
                    evidence={
                        "hand_quality_class": quality_class,
                        "range_edge_class": range_edge_class,
                        "excluded_from_primary_count": excluded,
                        "unresolved_actor_count": unresolved,
                        "structural_violations_count": structural_count,
                    },
                    remediation_status="failed",
                    remediation_path={"reason": "boundary_signal_dominates_without_primary_damage"},
                )
            )

        if (
            bool(row.get("range_edge_leading_partial") or row.get("range_edge_trailing_partial"))
            and "invalid_action_order" not in structural_codes
            and structural_count > 0
        ):
            violations.append(
                _make_invariant_violation(
                    invariant_id="invalid_action_order_caught_independently_of_boundary",
                    hand_id=hand_id,
                    signal_confidence="low_confidence",
                    evidence={
                        "range_edge_class": range_edge_class,
                        "structural_violation_codes": sorted(structural_codes),
                        "structural_violations_count": structural_count,
                    },
                    remediation_status="unknown",
                    remediation_path={"reason": "boundary hand has structural issues without invalid_action_order signal"},
                )
            )

    return {
        "version": "structural_invariant_violations_v1",
        "run_dir": snapshot.get("run_dir"),
        "violations_count": int(len(violations)),
        "violations": violations,
    }


def _build_slice_evidence(snapshot: Mapping[str, Any]) -> Dict[str, Any]:
    rows = [dict(row) for row in list(snapshot.get("per_hand_report") or []) if isinstance(row, dict)]

    def _slice_rows(name: str, selected: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        sample = [str(row.get("hand_id") or "") for row in list(selected)[:5] if str(row.get("hand_id") or "").strip()]
        return {
            "slice_name": name,
            "hands_count": int(len(selected)),
            "sample_hand_ids": sample,
        }

    known_good = [
        row
        for row in rows
        if int(_safe_int(row.get("structural_violations_count")) or 0) == 0
        and int(_safe_int(row.get("unresolved_actor_count")) or 0) == 0
    ]
    conflict_heavy = [
        row
        for row in rows
        if int(_safe_int(row.get("inference_bridge_conflict_count")) or 0) > 0
        or int(_safe_int(row.get("inference_table_anchor_conflict_events_count")) or 0) > 0
    ]
    quality_failure = [
        row
        for row in rows
        if str(row.get("hand_quality_tier") or "") == "reject"
        or int(_safe_int(row.get("structural_violations_count")) or 0) > 0
    ]
    boundary_sensitive = [
        row
        for row in rows
        if bool(row.get("range_edge_leading_partial") or row.get("range_edge_trailing_partial"))
    ]

    return {
        "known_goodish_range": _slice_rows("known_goodish_range", known_good),
        "conflict_heavy_range": _slice_rows("conflict_heavy_range", conflict_heavy),
        "quality_failure_range": _slice_rows("quality_failure_range", quality_failure),
        "boundary_sensitive_range": _slice_rows("boundary_sensitive_range", boundary_sensitive),
    }


def _build_general_invariant_breakdown(
    *,
    snapshot: Mapping[str, Any],
    bridge_violations: Mapping[str, Any],
    preflop_violations: Mapping[str, Any],
    postflop_violations: Mapping[str, Any],
    structural_violations: Mapping[str, Any],
) -> Dict[str, Any]:
    return {
        "version": "general_invariant_breakdown_v1",
        "run_dir": snapshot.get("run_dir"),
        "summary": {
            "bridge_violations_count": int(_safe_int(bridge_violations.get("violations_count")) or 0),
            "preflop_violations_count": int(_safe_int(preflop_violations.get("violations_count")) or 0),
            "postflop_violations_count": int(_safe_int(postflop_violations.get("violations_count")) or 0),
            "structural_violations_count": int(_safe_int(structural_violations.get("violations_count")) or 0),
        },
        "slice_evidence": _build_slice_evidence(snapshot),
        "invariant_groups": {
            "bridge": dict(bridge_violations),
            "preflop": dict(preflop_violations),
            "postflop": dict(postflop_violations),
            "structural": dict(structural_violations),
        },
    }


def _build_ambiguous_unknown_actor_failure_breakdown(snapshot: Mapping[str, Any]) -> Dict[str, Any]:
    rows = [dict(row) for row in list(snapshot.get("per_hand_report") or []) if isinstance(row, dict)]
    relevant = [
        row
        for row in rows
        if int(_safe_int(row.get("unresolved_actor_count")) or 0) > 0
        or int(_safe_int(row.get("unresolved_actor_ambiguous_count")) or 0) > 0
        or int(_safe_int(row.get("unresolved_actor_no_candidate_count")) or 0) > 0
        or int(_safe_int(row.get("unknown_actor_signals_total")) or 0) > 0
    ]

    incidents: List[Dict[str, Any]] = []
    low_medium_auto_collapse = 0
    reporting_structural_desync = 0
    unresolved_reason_missing = 0
    no_candidate_paths = 0
    multi_candidate_paths = 0
    contaminated_basis_paths = 0
    missing_order_state_paths = 0
    ocr_weak_identity_paths = 0

    for row in relevant:
        hand_id = str(row.get("hand_id") or "")
        structural_codes = {str(v) for v in list(row.get("structural_violation_codes") or []) if str(v).strip()}
        unknown_reason_counts = {
            str(k): int(_safe_int(v) or 0)
            for k, v in dict(row.get("unknown_actor_reason_code_counts") or {}).items()
            if str(k).strip()
        }
        unknown_severity = str(row.get("unknown_actor_severity") or "none").strip().lower()
        unresolved_ambiguous = int(_safe_int(row.get("unresolved_actor_ambiguous_count")) or 0)
        unresolved_no_candidate = int(_safe_int(row.get("unresolved_actor_no_candidate_count")) or 0)
        unresolved_total = int(_safe_int(row.get("unresolved_actor_count")) or 0)
        unknown_signals_total = int(_safe_int(row.get("unknown_actor_signals_total")) or 0)
        structural_invalid = bool("invalid_hand_structure" in structural_codes)
        invalid_action_order = bool("invalid_action_order" in structural_codes)
        hand_quality_tier = str(row.get("hand_quality_tier") or "").strip().lower()

        no_candidate_paths += int(unknown_reason_counts.get("unknown_unresolved_no_candidate") or 0)
        multi_candidate_paths += int(unknown_reason_counts.get("unknown_unresolved_multiple_candidates") or 0)
        contaminated_basis_paths += int(unknown_reason_counts.get("unknown_unresolved_contaminated_basis") or 0)
        missing_order_state_paths += int(unknown_reason_counts.get("unknown_unresolved_missing_order_state") or 0)
        ocr_weak_identity_paths += int(unknown_reason_counts.get("unknown_unresolved_ocr_weak_identity_only") or 0)

        if unresolved_total > 0 and not unknown_reason_counts:
            unresolved_reason_missing += 1

        auto_collapse = bool(
            structural_invalid
            and unknown_severity in {"low", "medium"}
            and unresolved_ambiguous > 0
            and not invalid_action_order
        )
        if auto_collapse:
            low_medium_auto_collapse += 1

        report_desync = bool(
            structural_invalid
            and hand_quality_tier in {"high", "medium"}
        )
        if report_desync:
            reporting_structural_desync += 1

        incidents.append(
            {
                "hand_id": hand_id,
                "unknown_actor_severity": unknown_severity,
                "unresolved_actor_count": unresolved_total,
                "unresolved_actor_ambiguous_count": unresolved_ambiguous,
                "unresolved_actor_no_candidate_count": unresolved_no_candidate,
                "unknown_actor_signals_total": unknown_signals_total,
                "unknown_actor_reason_code_counts": unknown_reason_counts,
                "structural_violation_codes": sorted(structural_codes),
                "invalid_hand_structure": structural_invalid,
                "invalid_action_order": invalid_action_order,
                "hand_quality_tier": hand_quality_tier or None,
                "auto_collapse_risk": auto_collapse,
                "reporting_structural_desync": report_desync,
            }
        )

    root_causes: List[Dict[str, Any]] = []
    if low_medium_auto_collapse > 0:
        root_causes.append(
            {
                "failure_class": "over_strict_structural_invalidation",
                "description": "Low/medium-severity ambiguous unknown actor signals still collapse hands structurally.",
                "evidence_count": int(low_medium_auto_collapse),
            }
        )
    if reporting_structural_desync > 0:
        root_causes.append(
            {
                "failure_class": "structural_quality_reporting_desync",
                "description": "Hand quality/reporting tiers contradict structural invalidation outcome.",
                "evidence_count": int(reporting_structural_desync),
            }
        )
    if unresolved_reason_missing > 0:
        root_causes.append(
            {
                "failure_class": "unknown_reason_code_alignment_gap",
                "description": "Unknown actor unresolved rows are missing normalized reason-code attribution.",
                "evidence_count": int(unresolved_reason_missing),
            }
        )
    if not root_causes:
        root_causes.append(
            {
                "failure_class": "no_material_ambiguous_unknown_actor_gap_detected",
                "description": "No systemic ambiguous-unknown actor invariant gap detected in this snapshot.",
                "evidence_count": 0,
            }
        )

    return {
        "version": "ambiguous_unknown_actor_failure_breakdown_v1",
        "run_dir": snapshot.get("run_dir"),
        "root_causes": root_causes,
        "summary": {
            "relevant_hands_count": int(len(relevant)),
            "low_medium_auto_collapse_count": int(low_medium_auto_collapse),
            "reporting_structural_desync_count": int(reporting_structural_desync),
            "unresolved_reason_code_missing_count": int(unresolved_reason_missing),
            "no_candidate_paths_total": int(no_candidate_paths),
            "multiple_candidate_paths_total": int(multi_candidate_paths),
            "contaminated_basis_paths_total": int(contaminated_basis_paths),
            "missing_order_state_paths_total": int(missing_order_state_paths),
            "ocr_weak_identity_only_paths_total": int(ocr_weak_identity_paths),
        },
        "incidents": incidents[:50],
    }


def _build_order_state_failure_breakdown(snapshot: Mapping[str, Any]) -> Dict[str, Any]:
    rows = [dict(row) for row in list(snapshot.get("per_hand_report") or []) if isinstance(row, dict)]
    bridge_rows = {
        str(row.get("hand_id") or ""): dict(row)
        for row in list(snapshot.get("bridge_hand_diagnostics") or [])
        if isinstance(row, dict)
    }
    incidents: List[Dict[str, Any]] = []

    missing_from_source = 0
    lost_during_merge = 0
    denied_by_conflict_control = 0
    poisoned_by_conflicting_anchors = 0
    present_but_marked_unusable_too_aggressively = 0

    preflop_missing = 0
    postflop_missing = 0
    next_actor_pointer_missing = 0
    active_seats_basis_missing = 0
    bridge_contamination_cases = 0

    for row in rows:
        hand_id = str(row.get("hand_id") or "")
        bridge = dict(bridge_rows.get(hand_id) or {})
        preflop_reasons = {str(v) for v in list(row.get("preflop_order_basis_failure_reasons") or []) if str(v).strip()}
        postflop_failure = {
            str(k): int(_safe_int(v) or 0)
            for k, v in dict(row.get("postflop_actor_recovery_order_basis_failure_reason_counts") or {}).items()
            if str(k).strip()
        }
        postflop_diag = dict(row.get("postflop_actor_recovery_order_basis_diagnostics") or {})
        postflop_bucket = {
            str(k): int(_safe_int(v) or 0)
            for k, v in dict(postflop_diag.get("failure_bucket_counts") or {}).items()
            if str(k).strip()
        }
        bridge_conflicts = [str(v) for v in list(bridge.get("bridge_conflict_reason_codes") or []) if str(v).strip()]
        preflop_tier = str(row.get("preflop_order_basis_tier") or "").strip()
        unknown_reason_counts = {
            str(k): int(_safe_int(v) or 0)
            for k, v in dict(row.get("unknown_actor_reason_code_counts") or {}).items()
            if str(k).strip()
        }

        this_missing_from_source = bool(
            bool(row.get("preflop_order_state_missing"))
            or "preflop_order_state_missing_from_source" in preflop_reasons
            or int(postflop_bucket.get("order_state_missing_from_source") or 0) > 0
        )
        this_lost_during_merge = bool(
            "preflop_order_state_poisoned_by_conflicting_anchors" in preflop_reasons
            or int(postflop_bucket.get("order_state_lost_during_merge") or 0) > 0
            or (
                bridge_conflicts
                and preflop_tier == ORDER_BASIS_LEVEL_UNUSABLE
                and not bool(row.get("preflop_order_state_missing"))
            )
        )
        this_denied_by_conflict_control = bool(
            "bridge_conflict_denied_preflop_order_basis" in preflop_reasons
            or "preflop_order_state_denied_by_conflict_control" in preflop_reasons
            or int(postflop_bucket.get("order_state_denied_by_conflict_control") or 0) > 0
            or not bool(bridge.get("bridge_allow_preflop_order_usage", True))
        )
        this_poisoned_by_conflicting_anchors = bool(
            int(postflop_bucket.get("order_state_poisoned_by_conflicting_anchors") or 0) > 0
            or any(
                token in code
                for token in ("seat_to_player", "preflop_next_actor", "preflop_first_actor", "anchor_snapshot")
                for code in bridge_conflicts
            )
        )
        this_present_but_marked_unusable_too_aggressively = bool(
            _is_usable_basis_tier(preflop_tier)
            and (
                int(unknown_reason_counts.get("unknown_unresolved_missing_order_state") or 0) > 0
                or int(postflop_bucket.get("order_state_present_but_marked_unusable_too_aggressively") or 0) > 0
                or not bool(bridge.get("bridge_allow_postflop_recovery_usage", True))
            )
        )

        missing_from_source += int(this_missing_from_source)
        lost_during_merge += int(this_lost_during_merge)
        denied_by_conflict_control += int(this_denied_by_conflict_control)
        poisoned_by_conflicting_anchors += int(this_poisoned_by_conflicting_anchors)
        present_but_marked_unusable_too_aggressively += int(this_present_but_marked_unusable_too_aggressively)

        preflop_missing += int(this_missing_from_source or "preflop_order_anchor_missing" in preflop_reasons)
        postflop_missing += int(
            int(postflop_failure.get("missing_next_actor_pointer") or 0) > 0
            or int(postflop_failure.get("insufficient_street_local_active_seats") or 0) > 0
        )
        next_actor_pointer_missing += int(
            not bool(row.get("preflop_next_actor_pointer_usable"))
            or int(postflop_failure.get("missing_next_actor_pointer") or 0) > 0
        )
        active_seats_basis_missing += int(
            "insufficient_preflop_active_cycle" in preflop_reasons
            or not bool(bridge.get("bridge_allow_active_seat_usage", True))
        )
        bridge_contamination_cases += int(this_poisoned_by_conflicting_anchors or this_denied_by_conflict_control)

        incidents.append(
            {
                "hand_id": hand_id,
                "preflop_order_basis_tier": preflop_tier or None,
                "preflop_order_state_missing": bool(row.get("preflop_order_state_missing")),
                "preflop_order_state_weak": bool(row.get("preflop_order_state_weak")),
                "preflop_order_basis_failure_reasons": sorted(preflop_reasons),
                "postflop_order_basis_failure_reason_counts": postflop_failure,
                "postflop_order_state_failure_buckets": postflop_bucket,
                "bridge_conflict_reason_codes": bridge_conflicts,
                "flags": {
                    "missing_from_source": bool(this_missing_from_source),
                    "lost_during_merge": bool(this_lost_during_merge),
                    "denied_by_conflict_control": bool(this_denied_by_conflict_control),
                    "poisoned_by_conflicting_anchors": bool(this_poisoned_by_conflicting_anchors),
                    "present_but_marked_unusable_too_aggressively": bool(this_present_but_marked_unusable_too_aggressively),
                },
            }
        )

    return {
        "version": "order_state_failure_breakdown_v1",
        "run_dir": snapshot.get("run_dir"),
        "summary": {
            "hands_considered": int(len(rows)),
            "order_state_missing_from_source": int(missing_from_source),
            "order_state_lost_during_merge": int(lost_during_merge),
            "order_state_denied_by_conflict_control": int(denied_by_conflict_control),
            "order_state_poisoned_by_conflicting_anchors": int(poisoned_by_conflicting_anchors),
            "order_state_present_but_marked_unusable_too_aggressively": int(
                present_but_marked_unusable_too_aggressively
            ),
            "component_breakdown": {
                "preflop_order_state_issues": int(preflop_missing),
                "postflop_order_state_issues": int(postflop_missing),
                "next_actor_pointer_state_issues": int(next_actor_pointer_missing),
                "active_seats_basis_issues": int(active_seats_basis_missing),
                "bridge_derived_contamination_cases": int(bridge_contamination_cases),
            },
        },
        "incidents": incidents[:80],
    }


def _build_bridge_to_order_state_contamination(snapshot: Mapping[str, Any]) -> Dict[str, Any]:
    bridge_rows = [dict(row) for row in list(snapshot.get("bridge_hand_diagnostics") or []) if isinstance(row, dict)]
    incidents: List[Dict[str, Any]] = []

    seat_to_player_conflicts = 0
    forced_anchor_contamination = 0
    duplicate_contradictory_rows = 0
    active_seat_expansion_issues = 0
    confidence_policy_over_downgrade = 0

    for row in bridge_rows:
        conflict_codes = [str(v) for v in list(row.get("bridge_conflict_reason_codes") or []) if str(v).strip()]
        order_levels = dict(row.get("bridge_order_basis_levels") or {})
        contribution_controls = dict(row.get("bridge_contribution_controls") or {})
        downgrade_actions = [str(v) for v in list(row.get("bridge_downgrade_actions") or []) if str(v).strip()]

        has_seat_to_player = any("seat_to_player" in code for code in conflict_codes)
        has_forced_anchor = any("derived_forced" in code or "bet_amount" in code for code in conflict_codes)
        has_duplicate_rows = any("anchor_snapshot" in code for code in conflict_codes)
        has_active_seat = any("active_seat" in code for code in conflict_codes)
        has_over_downgrade = bool(
            not bool(row.get("bridge_allow_postflop_recovery_usage", True))
            and _is_usable_basis_tier(order_levels.get("postflop_global_basis"))
        )

        seat_to_player_conflicts += int(has_seat_to_player)
        forced_anchor_contamination += int(has_forced_anchor)
        duplicate_contradictory_rows += int(has_duplicate_rows)
        active_seat_expansion_issues += int(has_active_seat)
        confidence_policy_over_downgrade += int(has_over_downgrade)

        incidents.append(
            {
                "hand_id": str(row.get("hand_id") or ""),
                "conflict_reason_codes": conflict_codes,
                "downgrade_actions": downgrade_actions,
                "allow_flags": {
                    "allow_active_seat_usage": bool(row.get("bridge_allow_active_seat_usage", True)),
                    "allow_preflop_order_usage": bool(row.get("bridge_allow_preflop_order_usage", True)),
                    "allow_postflop_recovery_usage": bool(row.get("bridge_allow_postflop_recovery_usage", True)),
                    "allow_forced_anchor_usage": bool(row.get("bridge_allow_forced_anchor_usage", True)),
                },
                "order_basis_levels": order_levels,
                "contribution_controls": contribution_controls,
                "contamination_parts": {
                    "seat_to_player_conflict": bool(has_seat_to_player),
                    "forced_anchor_conflict": bool(has_forced_anchor),
                    "duplicate_contradictory_rows": bool(has_duplicate_rows),
                    "active_seat_expansion_issue": bool(has_active_seat),
                    "confidence_policy_over_downgrade": bool(has_over_downgrade),
                },
            }
        )

    return {
        "version": "bridge_to_order_state_contamination_v1",
        "run_dir": snapshot.get("run_dir"),
        "summary": {
            "hands_considered": int(len(bridge_rows)),
            "seat_to_player_conflicts": int(seat_to_player_conflicts),
            "forced_anchor_contamination": int(forced_anchor_contamination),
            "duplicate_contradictory_rows": int(duplicate_contradictory_rows),
            "active_seat_expansion_issues": int(active_seat_expansion_issues),
            "confidence_policy_over_downgrade": int(confidence_policy_over_downgrade),
        },
        "incidents": incidents[:80],
    }


def _build_merge_conflict_root_breakdown(snapshot: Mapping[str, Any]) -> Dict[str, Any]:
    hand_rows = [dict(row) for row in list(snapshot.get("per_hand_report") or []) if isinstance(row, dict)]
    bridge_rows = {
        str(row.get("hand_id") or ""): dict(row)
        for row in list(snapshot.get("bridge_hand_diagnostics") or [])
        if isinstance(row, dict)
    }

    root_counters: Dict[str, Dict[str, int]] = {
        "seat_mapping": {"total": 0, "reconstruction_killer": 0, "noise_only": 0},
        "forced_anchors": {"total": 0, "reconstruction_killer": 0, "noise_only": 0},
        "active_seats": {"total": 0, "reconstruction_killer": 0, "noise_only": 0},
        "action_order": {"total": 0, "reconstruction_killer": 0, "noise_only": 0},
        "duplicates_or_contradictions": {"total": 0, "reconstruction_killer": 0, "noise_only": 0},
    }
    hand_level: List[Dict[str, Any]] = []

    for row in hand_rows:
        hand_id = str(row.get("hand_id") or "")
        bridge = dict(bridge_rows.get(hand_id) or {})
        conflict_codes = [str(v) for v in list(bridge.get("bridge_conflict_reason_codes") or []) if str(v).strip()]
        disabled = {str(v) for v in list(row.get("preflop_inference_disabled_reasons") or []) if str(v).strip()}
        post_after = int(_safe_int(row.get("postflop_actor_recovery_supported_unresolved_after_count")) or 0)
        unresolved_actor = int(_safe_int(row.get("unresolved_actor_count")) or 0)
        structural = int(_safe_int(row.get("structural_violations_count")) or 0)
        damage = bool(
            post_after > 0
            or unresolved_actor > 0
            or structural > 0
            or "preflop_actor_seat_missing" in disabled
        )

        roots = {
            "seat_mapping": any("seat_to_player" in code for code in conflict_codes),
            "forced_anchors": any("derived_forced" in code or "bet_amount" in code for code in conflict_codes),
            "active_seats": any("active_seat" in code for code in conflict_codes),
            "action_order": any(
                token in code
                for code in conflict_codes
                for token in ("preflop_next_actor", "preflop_first_actor", "bb_seat", "sb_seat")
            )
            or bool("preflop_actor_seat_missing" in disabled),
            "duplicates_or_contradictions": any(
                token in code for code in conflict_codes for token in ("anchor_snapshot", "action_highlight")
            ),
        }

        for root_name, present in roots.items():
            if not bool(present):
                continue
            root_counters[root_name]["total"] += 1
            if damage:
                root_counters[root_name]["reconstruction_killer"] += 1
            else:
                root_counters[root_name]["noise_only"] += 1

        hand_level.append(
            {
                "hand_id": hand_id,
                "conflict_reason_codes": conflict_codes,
                "roots_present": [name for name, present in roots.items() if bool(present)],
                "damage_signals": {
                    "preflop_actor_seat_missing": bool("preflop_actor_seat_missing" in disabled),
                    "unresolved_actor_count": int(unresolved_actor),
                    "postflop_unresolved_after": int(post_after),
                    "structural_violations_count": int(structural),
                },
                "reconstruction_damage": bool(damage),
            }
        )

    ordered_roots = sorted(
        [
            {
                "root": str(root),
                "total": int(counters["total"]),
                "reconstruction_killer": int(counters["reconstruction_killer"]),
                "noise_only": int(counters["noise_only"]),
                "killer_ratio": float(
                    round(
                        (float(counters["reconstruction_killer"]) / float(max(1, counters["total"]))),
                        4,
                    )
                ),
            }
            for root, counters in root_counters.items()
        ],
        key=lambda row: (int(row.get("reconstruction_killer") or 0), int(row.get("total") or 0)),
        reverse=True,
    )

    return {
        "version": "merge_conflict_root_breakdown_v1",
        "run_dir": snapshot.get("run_dir"),
        "summary": {
            "hands_considered": int(len(hand_rows)),
            "hands_with_bridge_conflicts": int(
                sum(1 for row in hand_level if bool(list(row.get("conflict_reason_codes") or [])))
            ),
            "hands_with_reconstruction_damage": int(
                sum(1 for row in hand_level if bool(row.get("reconstruction_damage")))
            ),
            "roots": ordered_roots,
        },
        "hand_level": hand_level,
    }


def _build_postflop_fullrun_failure_breakdown(
    *,
    full_snapshot: Mapping[str, Any],
    targeted_snapshot: Mapping[str, Any],
) -> Dict[str, Any]:
    full_summary = dict(full_snapshot.get("summary_metrics") or {})
    targeted_summary = dict(targeted_snapshot.get("summary_metrics") or {})
    full_rows = [dict(row) for row in list(full_snapshot.get("per_hand_report") or []) if isinstance(row, dict)]

    actor_recovery_fail = dict(full_snapshot.get("postflop_failure_reason_counts") or {})
    order_fail = dict(full_snapshot.get("postflop_order_basis_failure_reason_counts") or {})
    reason_codes = dict(full_snapshot.get("postflop_reason_code_counts") or {})

    stage_breakdown = {
        "actor_recovery": {
            "bridge_conflict_contamination": int(_safe_int(actor_recovery_fail.get("postflop_failure_bridge_conflict_contamination")) or 0),
            "no_viable_order_basis": int(_safe_int(actor_recovery_fail.get("postflop_failure_no_viable_order_basis")) or 0),
            "multiple_candidates": int(_safe_int(actor_recovery_fail.get("postflop_failure_multiple_candidates")) or 0),
        },
        "street_order": {
            "missing_next_actor_pointer": int(_safe_int(order_fail.get("missing_next_actor_pointer")) or 0),
            "insufficient_street_local_active_seats": int(
                _safe_int(order_fail.get("insufficient_street_local_active_seats")) or 0
            ),
            "order_state_denied_by_conflict_control": int(
                _safe_int(order_fail.get("order_state_denied_by_conflict_control")) or 0
            ),
        },
        "street_transition": {
            "street_transition_state_lost": int(_safe_int(order_fail.get("street_transition_state_lost")) or 0),
            "cycle_state_not_initialized": int(_safe_int(order_fail.get("cycle_state_not_initialized")) or 0),
            "order_state_lost_during_merge": int(_safe_int(order_fail.get("order_state_lost_during_merge")) or 0),
        },
        "candidate_narrowing": {
            "multiple_remaining_candidates": int(_safe_int(reason_codes.get("postflop_multiple_remaining_candidates")) or 0),
            "no_remaining_candidates": int(_safe_int(reason_codes.get("postflop_no_remaining_candidates")) or 0),
            "relaxed_pool_exceeds_guardrail": int(
                _safe_int(reason_codes.get("postflop_relaxed_candidate_pool_exceeds_guardrail")) or 0
            ),
        },
        "merge_conflict_influence": {
            "order_state_poisoned_by_conflicting_anchors": int(
                _safe_int(order_fail.get("order_state_poisoned_by_conflicting_anchors")) or 0
            ),
            "bridge_conflict_denied_global_basis": int(
                _safe_int(order_fail.get("bridge_conflict_denied_global_basis")) or 0
            ),
            "order_state_present_but_marked_unusable_too_aggressively": int(
                _safe_int(order_fail.get("order_state_present_but_marked_unusable_too_aggressively")) or 0
            ),
        },
    }

    full_hand_level: List[Dict[str, Any]] = []
    for row in full_rows:
        before = int(_safe_int(row.get("postflop_actor_recovery_supported_unresolved_before_count")) or 0)
        after = int(_safe_int(row.get("postflop_actor_recovery_supported_unresolved_after_count")) or 0)
        recovered = int(_safe_int(row.get("postflop_actor_recovery_recovered_count")) or 0)
        if before <= 0 and after <= 0 and recovered <= 0:
            continue
        diag = dict(row.get("postflop_actor_recovery_order_basis_diagnostics") or {})
        global_basis = dict(diag.get("global_basis") or {})
        local_basis = dict(diag.get("street_local_basis") or {})
        pointer_support = int(
            sum(int(_safe_int((dict(stats) or {}).get("events_with_pointer_candidate")) or 0) for stats in local_basis.values())
        )
        minimal_safe = dict(diag.get("minimal_safe_basis_for_recovery") or {})
        full_hand_level.append(
            {
                "hand_id": str(row.get("hand_id") or ""),
                "before": int(before),
                "after": int(after),
                "recovered": int(recovered),
                "global_basis_tier": str(global_basis.get("basis_tier") or ""),
                "global_basis_allow_postflop_recovery_usage": bool(global_basis.get("allow_postflop_recovery_usage", True)),
                "local_pointer_support_events": int(pointer_support),
                "minimal_safe_basis_used_events": int(_safe_int(minimal_safe.get("used_events_count")) or 0),
                "failure_reason_counts": dict(row.get("postflop_actor_recovery_failure_reason_counts") or {}),
                "order_basis_failure_reason_counts": dict(
                    row.get("postflop_actor_recovery_order_basis_failure_reason_counts") or {}
                ),
                "preflop_disabled_reasons": [
                    str(v) for v in list(row.get("preflop_inference_disabled_reasons") or []) if str(v).strip()
                ],
            }
        )

    return {
        "version": "postflop_fullrun_failure_breakdown_v1",
        "full_run_dir": full_snapshot.get("run_dir"),
        "targeted_run_dir": targeted_snapshot.get("run_dir"),
        "summary": {
            "full": {
                "unresolved_before_total": int(_safe_int(full_summary.get("postflop_actor_recovery_unresolved_before_total")) or 0),
                "recovered_total": int(_safe_int(full_summary.get("postflop_actor_recovery_recovered_total")) or 0),
                "unresolved_after_total": int(_safe_int(full_summary.get("postflop_actor_recovery_unresolved_after_total")) or 0),
                "hands_with_recovery_help_count": int(
                    _safe_int(full_summary.get("hands_with_postflop_actor_recovery_help_count")) or 0
                ),
            },
            "targeted": {
                "unresolved_before_total": int(_safe_int(targeted_summary.get("postflop_actor_recovery_unresolved_before_total")) or 0),
                "recovered_total": int(_safe_int(targeted_summary.get("postflop_actor_recovery_recovered_total")) or 0),
                "unresolved_after_total": int(_safe_int(targeted_summary.get("postflop_actor_recovery_unresolved_after_total")) or 0),
                "hands_with_recovery_help_count": int(
                    _safe_int(targeted_summary.get("hands_with_postflop_actor_recovery_help_count")) or 0
                ),
            },
            "delta_full_minus_targeted": {
                "recovered_total": float(
                    (float(_safe_int(full_summary.get("postflop_actor_recovery_recovered_total")) or 0))
                    - (float(_safe_int(targeted_summary.get("postflop_actor_recovery_recovered_total")) or 0))
                ),
                "unresolved_after_total": float(
                    (float(_safe_int(full_summary.get("postflop_actor_recovery_unresolved_after_total")) or 0))
                    - (float(_safe_int(targeted_summary.get("postflop_actor_recovery_unresolved_after_total")) or 0))
                ),
            },
        },
        "where_it_breaks": stage_breakdown,
        "fullrun_hands_with_postflop_pressure": full_hand_level,
        "interpretation": [
            "Targeted ranges partially recover when local actor-order basis is coherent enough for bounded narrowing.",
            "Full run fails when merge conflicts contaminate order-state basis and postflop pointer/candidate narrowing collapses.",
            "Bounded recovery should stay conservative: recover only with explicit local order support, otherwise keep ambiguous.",
        ],
    }


def _render_simple_markdown(title: str, payload: Mapping[str, Any]) -> str:
    lines: List[str] = [f"# {title}", ""]
    lines.append("```json")
    lines.append(json.dumps(dict(payload), ensure_ascii=False, indent=2))
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


def _write_dual(path_json: Path, path_md: Path, title: str, payload: Mapping[str, Any]) -> None:
    _json_dump(path_json, payload)
    path_md.parent.mkdir(parents=True, exist_ok=True)
    path_md.write_text(_render_simple_markdown(title, payload), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="Build stage4 targeted remediation forensic diagnostics.")
    ap.add_argument("--full-run-dir", required=True, help="Existing failed full-run directory.")
    ap.add_argument("--targeted-run-dir", required=True, help="Known-good targeted run directory.")
    ap.add_argument("--out-dir", default="", help="Output directory (default: <full-run-dir>).")
    args = ap.parse_args()

    full_run_dir = Path(args.full_run_dir)
    targeted_run_dir = Path(args.targeted_run_dir)
    out_dir = Path(args.out_dir) if str(args.out_dir).strip() else full_run_dir

    full_snapshot = _build_run_snapshot(run_dir=full_run_dir)
    targeted_snapshot = _build_run_snapshot(run_dir=targeted_run_dir)

    forensic_diff = _build_forensic_diff(full_snapshot=full_snapshot, targeted_snapshot=targeted_snapshot)
    bridge_diag = _build_bridge_conflict_diagnostics(full_snapshot=full_snapshot, targeted_snapshot=targeted_snapshot)
    preflop_breakdown = _build_preflop_breakdown(full_snapshot)
    postflop_breakdown = _build_postflop_failure_breakdown(full_snapshot)
    postflop_order_basis = _build_postflop_order_basis_diagnostics(full_snapshot)
    taxonomy = _build_general_failure_taxonomy()
    bridge_invariant_violations = _build_bridge_invariant_violations(full_snapshot)
    preflop_invariant_violations = _build_preflop_invariant_violations(full_snapshot)
    postflop_invariant_violations = _build_postflop_invariant_violations(full_snapshot)
    structural_invariant_violations = _build_structural_invariant_violations(full_snapshot)
    ambiguous_unknown_actor_breakdown = _build_ambiguous_unknown_actor_failure_breakdown(full_snapshot)
    order_state_failure_breakdown = _build_order_state_failure_breakdown(full_snapshot)
    bridge_to_order_state_contamination = _build_bridge_to_order_state_contamination(full_snapshot)
    merge_conflict_root_breakdown = _build_merge_conflict_root_breakdown(full_snapshot)
    postflop_fullrun_failure_breakdown = _build_postflop_fullrun_failure_breakdown(
        full_snapshot=full_snapshot,
        targeted_snapshot=targeted_snapshot,
    )
    general_invariant_breakdown = _build_general_invariant_breakdown(
        snapshot=full_snapshot,
        bridge_violations=bridge_invariant_violations,
        preflop_violations=preflop_invariant_violations,
        postflop_violations=postflop_invariant_violations,
        structural_violations=structural_invariant_violations,
    )

    _write_dual(
        out_dir / "forensic_diff_targeted_vs_full.json",
        out_dir / "forensic_diff_targeted_vs_full.md",
        "Forensic Diff Targeted Vs Full",
        forensic_diff,
    )
    _write_dual(
        out_dir / "bridge_conflict_diagnostics.json",
        out_dir / "bridge_conflict_diagnostics.md",
        "Bridge Conflict Diagnostics",
        bridge_diag,
    )
    _write_dual(
        out_dir / "preflop_state_breakdown.json",
        out_dir / "preflop_state_breakdown.md",
        "Preflop State Breakdown",
        preflop_breakdown,
    )
    _write_dual(
        out_dir / "postflop_recovery_failure_breakdown.json",
        out_dir / "postflop_recovery_failure_breakdown.md",
        "Postflop Recovery Failure Breakdown",
        postflop_breakdown,
    )
    _write_dual(
        out_dir / "postflop_order_basis_diagnostics.json",
        out_dir / "postflop_order_basis_diagnostics.md",
        "Postflop Order Basis Diagnostics",
        postflop_order_basis,
    )
    _write_dual(
        out_dir / "general_failure_taxonomy.json",
        out_dir / "general_failure_taxonomy.md",
        "General Failure Taxonomy",
        taxonomy,
    )
    _write_dual(
        out_dir / "general_invariant_breakdown.json",
        out_dir / "general_invariant_breakdown.md",
        "General Invariant Breakdown",
        general_invariant_breakdown,
    )
    _write_dual(
        out_dir / "bridge_invariant_violations.json",
        out_dir / "bridge_invariant_violations.md",
        "Bridge Invariant Violations",
        bridge_invariant_violations,
    )
    _write_dual(
        out_dir / "preflop_invariant_violations.json",
        out_dir / "preflop_invariant_violations.md",
        "Preflop Invariant Violations",
        preflop_invariant_violations,
    )
    _write_dual(
        out_dir / "postflop_invariant_violations.json",
        out_dir / "postflop_invariant_violations.md",
        "Postflop Invariant Violations",
        postflop_invariant_violations,
    )
    _write_dual(
        out_dir / "structural_invariant_violations.json",
        out_dir / "structural_invariant_violations.md",
        "Structural Invariant Violations",
        structural_invariant_violations,
    )
    _write_dual(
        out_dir / "ambiguous_unknown_actor_failure_breakdown.json",
        out_dir / "ambiguous_unknown_actor_failure_breakdown.md",
        "Ambiguous Unknown Actor Failure Breakdown",
        ambiguous_unknown_actor_breakdown,
    )
    _write_dual(
        out_dir / "order_state_failure_breakdown.json",
        out_dir / "order_state_failure_breakdown.md",
        "Order State Failure Breakdown",
        order_state_failure_breakdown,
    )
    _write_dual(
        out_dir / "bridge_to_order_state_contamination.json",
        out_dir / "bridge_to_order_state_contamination.md",
        "Bridge To Order State Contamination",
        bridge_to_order_state_contamination,
    )
    _write_dual(
        out_dir / "merge_conflict_root_breakdown.json",
        out_dir / "merge_conflict_root_breakdown.md",
        "Merge Conflict Root Breakdown",
        merge_conflict_root_breakdown,
    )
    _write_dual(
        out_dir / "postflop_fullrun_failure_breakdown.json",
        out_dir / "postflop_fullrun_failure_breakdown.md",
        "Postflop Fullrun Failure Breakdown",
        postflop_fullrun_failure_breakdown,
    )

    print(
        json.dumps(
            {
                "out_dir": str(out_dir),
                "forensic_diff_json": str(out_dir / "forensic_diff_targeted_vs_full.json"),
                "bridge_conflict_diagnostics_json": str(out_dir / "bridge_conflict_diagnostics.json"),
                "preflop_state_breakdown_json": str(out_dir / "preflop_state_breakdown.json"),
                "postflop_recovery_failure_breakdown_json": str(out_dir / "postflop_recovery_failure_breakdown.json"),
                "postflop_order_basis_diagnostics_json": str(out_dir / "postflop_order_basis_diagnostics.json"),
                "general_failure_taxonomy_json": str(out_dir / "general_failure_taxonomy.json"),
                "general_invariant_breakdown_json": str(out_dir / "general_invariant_breakdown.json"),
                "bridge_invariant_violations_json": str(out_dir / "bridge_invariant_violations.json"),
                "preflop_invariant_violations_json": str(out_dir / "preflop_invariant_violations.json"),
                "postflop_invariant_violations_json": str(out_dir / "postflop_invariant_violations.json"),
                "structural_invariant_violations_json": str(out_dir / "structural_invariant_violations.json"),
                "ambiguous_unknown_actor_failure_breakdown_json": str(out_dir / "ambiguous_unknown_actor_failure_breakdown.json"),
                "order_state_failure_breakdown_json": str(out_dir / "order_state_failure_breakdown.json"),
                "bridge_to_order_state_contamination_json": str(out_dir / "bridge_to_order_state_contamination.json"),
                "merge_conflict_root_breakdown_json": str(out_dir / "merge_conflict_root_breakdown.json"),
                "postflop_fullrun_failure_breakdown_json": str(out_dir / "postflop_fullrun_failure_breakdown.json"),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
