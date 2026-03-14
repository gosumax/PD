# NLHE MTT Rules/State Layer (Safe Validation)

## Scope
- Purpose: validate canonical events, score confidence, reject impossible transitions, add forensic tags.
- Non-goals (phase 1): no aggressive reconstruction, no parser regex expansion, no preflop/forced-bet extraction rewrite.
- Integration point: post-assembly validation inside `HandAssembler._finalize_hand`.

## Project Rules Preserved
- Hand-scoped boundaries remain source of truth for hand open/close.
- Street marker cannot implicitly open a new hand.
- Preflop fold reconstruction stays narrow/safe and only under known active roster + seat order.
- Repeated ante/SB/BB tail noise remains in dedup/refinement control.
- Baseline/legacy benchmark suites are not re-run by default for this layer-only change.

## Poker Model

### Streets
- `preflop`
- `flop`
- `turn`
- `river`
- `showdown`
- `hand_end`

### Forced Bets
- `posts_ante`
- `posts_small_blind`
- `posts_big_blind`

### Action/Event Types (rules model)
- `folds`
- `checks`
- `calls`
- `bets`
- `raises_to`
- `all_in`
- `uncalled_bet_returned`
- `wins_main_pot`
- `wins_side_pot`
- `street_flop`
- `street_turn`
- `street_river`

### Lifecycle Markers
- `hand_opened`
- `hand_closed`
- `showdown_reached`
- `main_pot_only`
- `side_pot_possible`

## State Fields
- `current_street`
- `hand_is_open`
- `hand_is_closed`
- `showdown_reached`
- `bet_open`
- `current_highest_bet`
- `last_full_raise_size`
- `last_aggressor`
- `players_in_hand`
- `players_folded`
- `players_all_in`
- `players_pending_action`
- `street_closed`
- `side_pot_possible`
- `pending_uncalled_return_possible`

## Core NLHE Validation Rules
- Preflop starts after forced-bet setup.
- Street progression is strict: `preflop -> flop -> turn -> river -> showdown/hand_end`.
- `check` only when no open bet (with explicit BB-option exception path preflop).
- `call` only when open bet exists.
- `bet` only when street has no open bet.
- `raises_to` only over existing open bet.
- `all_in` supports open shove / call all-in / raise all-in classification.
- Short all-in raise does not reopen betting for already-acted players.
- No limit on number of raises (No-Limit).
- Betting round closes when remaining non-all-in players called max, folded, or cannot act.
- If aggression makes everyone else fold: hand ends without mandatory showdown.
- Showdown is valid after runout/river when 2+ live hands remain.
- `uncalled_bet_returned` only when uncovered aggression tail exists.

## PokerDom Project Assumptions (Config, not universal rules)
- Room: `PokerDom`
- Target tournament mode: `MTT`
- Target format: `8-max`
- Final table players: `8`
- Bubble definition: `one elimination before ITM`
- Final table definition: `last stage until champion`

## Canonical Mapping (Current Pipeline -> Rules Layer)
- `posts_ante` -> forced-bet stage update (does not open normal betting round)
- `posts_small_blind` -> forced bet
- `posts_big_blind` -> forced bet + preflop setup complete
- `folds` -> remove actor from `players_in_hand` and `players_pending_action`
- `bets` -> `bet_open=true`, update `current_highest_bet`, set `last_aggressor`
- `raises_to` -> increase `current_highest_bet`, update `last_full_raise_size`, reset response cycle, set aggressor
- `uncalled_bet_returned` -> resolve uncovered aggression tail
- `collected_main_pot` / `collected_main_pot_with_hand` -> `wins_main_pot` (close lifecycle)
- `collected_side_pot` -> `wins_side_pot`
- `street_flop` -> `preflop -> flop`, reset betting-round state
- `street_turn` -> `flop -> turn`, reset betting-round state
- `street_river` -> `turn -> river`, reset betting-round state
- `is_all_in` -> alias to rules event `all_in`

## Future Integration (Documented, not aggressively enabled now)
- `checks`: already consumed, still partial due OCR noise and actor/order uncertainty.
- `calls`: already consumed, still partial on amount semantics.
- `all_in`: currently alias from `is_all_in`; target is canonical `all_in` + subtype metadata.
- `wins_side_pot`: parsed, but side-pot chain validation remains partial.
- Showdown markers (`shows`, `shows_hand`, `doesnt_show_hand`): treated as `showdown_marker`; no forced reconstruction.

## Allowed Transitions (Catalog)
- `posts_ante -> posts_small_blind -> posts_big_blind -> preflop actions`
- `preflop -> street_flop -> flop actions`
- `flop -> street_turn -> turn actions`
- `turn -> street_river -> river actions`
- `aggression -> folds by others -> uncalled_bet_returned -> wins_main_pot -> hand_end`
- `all players checked/called on street -> next street`
- `all-in branches -> reduced/no further action -> runout -> showdown/hand_end`

## Impossible/Suspicious Transitions (Catalog)
- `street_turn` before `street_flop`
- `street_river` before `street_turn`
- `check` with open bet
- `call` without open bet
- `bet` when bet already open on same street
- `raises_to` without open bet
- Any action after `hand_closed`
- Duplicate street marker on current street
- `uncalled_bet_returned` without uncovered aggression
- `wins_main_pot` before reasonable conflict resolution
- Impossible street jump
- Action from folded player
- Action from all-in player outside legal path

## Forensic Flags
- `missing_response_to_raise_before_next_street`
- `unexpected_street_jump`
- `duplicate_street_marker_on_same_street`
- `action_after_closed_hand`
- `actor_drift`
- `unresolved_pending_action_order`
- `suspicious_merge_line_with_multiple_actions_in_one_ocr_line`
- `impossible_reopen_after_short_all_in`
- `orphan_aggression_without_matching_resolution`
- `pot_resolution_inconsistency`
- `tail_or_replay_marker_after_hand_close`
- `low_confidence_street_detection_from_ocr_hint_only`

## Gap Analysis: Current Canonical Pipeline vs Full Model

### Supported Well
- `posts_ante`, `posts_small_blind`, `posts_big_blind`
- `folds`, `raises_to`, `bets`
- `street_flop`, `street_turn`, `street_river`
- `uncalled_bet_returned`
- Main winner path (`collected_main_pot*` -> `wins_main_pot`)
- Hand boundaries from hand-scoped lifecycle (`hand_opened`/`hand_closed` are derived)

### Supported Partially
- `calls`, `checks`
- `all_in` (alias from `is_all_in`)
- `wins_side_pot`
- `showdown_marker`
- strict side-pot and showdown lifecycle markers

### Missing / Not Reliable Yet
- deterministic per-street pending-action order closure for every spot
- robust short all-in reopen math on incomplete amount semantics
- full side-pot chain consistency validation
- strict showdown requirement validation in every multiway runout branch

### Transitions Validated Now
- street order and duplicate markers
- check/call/bet/raise gating (when corresponding events exist)
- uncalled-return legality against aggression tail
- action-after-close detection
- folded/all-in actor illegal action detection

### Minimal Next Step for Safe Postflop Parsing
1. Stabilize `calls`/`checks` extraction quality on postflop lines (actor + amount confidence).
2. Promote `is_all_in` to canonical `all_in` with subtype metadata (`open/call/raise`, `to_amount`).
3. Link `uncalled_bet_returned` and winner events with explicit pot-resolution relation id.
4. Add deterministic per-street seat-order helper for narrow pending-action validation.
