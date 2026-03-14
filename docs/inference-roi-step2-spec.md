# Step 2: ROI Design Spec for Inference Layer

Цель шага 2: формально зафиксировать новые ROI-зоны для inference-layer, формат хранения и правила ручной разметки, без интеграции в pipeline.

## 1. Область шага

В этом шаге добавляется только проектирование:
- единые имена зон
- назначение зон
- JSON-формат хранения
- разделение на обязательные/optional зоны
- правила ручной разметки

Не делается на шаге 2:
- подключение новых ROI в рабочий parsing pipeline
- изменение preflop/postflop inference логики
- live-eval / forensic прогоны

## 2. Нейминг

Соглашения:
- `global`-зоны именуются как `snake_case`
- seat-зоны именуются симметрично и одинаково для каждого `seat1..seat8`
- существующий `seat_name_roi` не вводится заново: текущий `nick` остается источником имени игрока

## 3. Список зон

### 3.1 Обязательные зоны первой волны

Global:
- `pot_main_value`
- `street_indicator_area`

Per-seat (для каждого `seat1..seat8`):
- `seat_bet_amount_roi`
- `seat_sb_marker_roi`
- `seat_bb_marker_roi`

### 3.2 Optional зоны

Global optional:
- `hand_start_anchor_area`
- `blind_value_area`
- `button_marker_roi` (альтернатива per-seat dealer button)

Per-seat optional:
- `seat_action_highlight_roi`
- `seat_cards_presence_roi`
- `seat_stack_roi`
- `seat_dealer_button_roi`
- `seat_all_in_marker_roi`
- `seat_fold_visual_state_roi`

## 4. Формат хранения

Файл разметки для шага 2: `config/manual_inference_roi_8max_1920x1080.template.json`.

Формат координат зоны:
- `null` — зона не размечена
- `[x1, y1, x2, y2]` — абсолютные пиксельные координаты в референсном кадре 1920x1080

Структура:
- `schema_version`
- `spec`
- `table_size`
- `resolution`
- `required_minimum.global`
- `required_minimum.per_seat`
- `global`
- `seats.seat1..seat8`

## 5. Правила ручной разметки

- Размечать на стабильном reference-кадре (1920x1080) без ресайза.
- Для seat-зон соблюдать строгую симметрию имен и структуры во всех seat.
- Не размечать визуально нестабильные зоны как обязательные.
- Если условная зона неустойчива (например marker «плавает»), оставлять `null`.
- Для обязательной первой волны к завершению шага должны быть заполнены:
  - `global.pot_main_value`
  - `global.street_indicator_area`
  - `seat{1..8}.seat_bet_amount_roi`
  - `seat{1..8}.seat_sb_marker_roi`
  - `seat{1..8}.seat_bb_marker_roi`

## 6. Валидация схемы (каркас)

Добавлен модуль `app/roi/inference_roi_schema.py`:
- `build_inference_roi_template()` — строит пустой шаблон
- `validate_inference_roi_payload(..., require_filled_minimum=False)` — проверяет структуру/формат

Это только schema/design helper. В production pipeline модуль пока не подключается.
