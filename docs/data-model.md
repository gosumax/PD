# Data Model

## Таблицы верхнего уровня
- `players`
- `player_tags`
- `tournaments`
- `tournament_sessions`
- `tables`
- `hands`
- `preflop_action_events`
- `shown_cards`
- `player_observations`
- `player_aggregates`
- `field_aggregates`
- `import_jobs`
- `confidence_flags`

## Минимальные поля

### players
- id
- nickname
- first_seen_at
- last_seen_at
- notes

### player_tags
- id
- player_id
- tag_name

### tournaments
- id
- room_name
- tournament_name
- buy_in
- format_type
- has_bounty
- has_reentry
- has_addon

### hands
- id
- tournament_id
- table_id
- hand_started_at
- stage
- players_left
- paid_places
- table_size
- confidence_status

### preflop_action_events
- id
- hand_id
- action_order
- player_id
- position_name
- action_type
- sizing_bb
- effective_stack_bb
- stack_bucket
- is_first_aggressor
- is_all_in
- context_flags

### shown_cards
- id
- hand_id
- player_id
- source_type  -- showdown | voluntary_show
- cards_text
- confidence_status

## Индексы
Нужны индексы на:
- nickname
- tournament_name
- buy_in
- format_type
- stage
- position_name
- action_type
- stack_bucket
