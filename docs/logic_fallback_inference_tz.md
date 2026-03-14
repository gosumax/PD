ТЗ: Внедрение логико-математического inference-layer поверх текущего пайплайна PARSER PD

Цель
Добавить поверх текущей системы отдельный inference-layer, который не ломает существующий пайплайн, а усиливает его логикой и математикой в тех местах, где direct-распознавание из чата/стола неуверенно или отсутствует.

Общий принцип
1. Текущий pipeline сохраняется.
2. Новый слой не заменяет текущий parsing, а работает как fallback и consistency-layer.
3. Все восстановленные логикой события и суммы должны храниться отдельно от direct-confirmed.
4. Система должна различать:
   - confirmed: увидено напрямую
   - derived: вычислено логикой
   - ambiguous: недостаточно данных
5. Никаких глобальных ослаблений текущих guardrails не делать.
6. До полного завершения всего ТЗ не запускать полные live-eval/forensic прогоны. Разрешены только локальные unit/integration тесты по новым модулям и логике.

Целевой результат
Система должна уметь:
1. Восстанавливать forced-part руки логикой:
   - SB
   - BB
   - ante
   - active player count
   - forced contributions per seat
2. Восстанавливать positional structure:
   - BTN
   - SB
   - BB
   - preflop acting order
   - postflop acting order
3. Вести state руки:
   - active seats
   - folded seats
   - invested amount per seat per street
   - current to_call
   - opened aggression state
   - next actor pointer
4. Восстанавливать часть действий по поту и состоянию:
   - preflop fold
   - preflop limp/call
   - preflop raise
   - postflop check
   - postflop bet
   - postflop call
   - postflop raise
5. Использовать direct-сигналы из чата/стола как основной источник, а inference — как fallback/verification.
6. Ограничивать пространство кандидатов по оставшимся активным игрокам и позиции.

Обязательные ограничения
1. Не удалять и не ломать существующую логику.
2. Только добавление новых модулей/структур и точечная интеграция.
3. Не переводить систему полностью на table-first.
4. Не убирать чат.
5. Не внедрять агрессивный auto-recovery там, где логика не даёт однозначного ответа.
6. Не выполнять live-eval после каждого шага.
7. Проверка целого пайплайна только после завершения полного ТЗ.

Архитектура внедрения

1. Новый слой inference state
Нужно добавить отдельную сущность состояния руки, в которой будут храниться:
- hand_id
- street
- start_pot
- current_pot
- seat_to_player
- active_seats
- folded_seats
- button_seat
- sb_seat
- bb_seat
- sb_amount
- bb_amount
- ante_amount
- current_to_call
- opened_aggression
- invested_by_seat_by_street
- next_actor_seat
- confirmed_events
- derived_events
- ambiguous_events
- confidence flags per field/event

2. Источники данных
Система должна уметь принимать сигналы из:
- текущего chat parsing
- текущих structural/assembly событий
- будущих seat-based table ROI сигналов
- pot OCR
- SB/BB marker ROI
- street detection
- seat occupancy / seat-to-player mapping

3. Принцип применения inference
Правило применения:
- если direct signal уверенный, использовать direct
- если direct signal слабый/ambiguous, пробовать inference
- если inference даёт однозначный ответ с guardrails, сохранять как derived
- если inference не даёт однозначного ответа, сохранять ambiguous и ничего не форсить

Логические правила, которые нужно внедрить

Блок A. Forced bets и старт руки
1. Если известен только BB:
   - выводить SB = BB / 2
2. Если известен только SB:
   - выводить BB = SB * 2
3. Если известны:
   - start_pot
   - SB
   - BB
   - active player count
   тогда выводить:
   - ante = (start_pot - SB - BB) / active_players
4. Если известны:
   - start_pot
   - SB
   - BB
   - ante
   тогда выводить:
   - active_players = (start_pot - SB - BB) / ante
5. Для всех реально active players в начале руки генерировать forced ante contribution как derived, если ante вычислен или подтверждён.
6. Forced-part должен строиться по active players, а не по всем занятым seat.
7. Нужны guardrails:
   - числа должны сходиться без аномального остатка
   - derived ante должен быть положительным и разумным
   - active player count не может быть меньше 2 и больше числа реально занятых мест

Блок B. Позиции и порядок хода
1. Если известен BB seat:
   - SB = предыдущий активный seat перед BB
   - BTN = предыдущий активный seat перед SB
2. Если известен SB seat:
   - BB = следующий активный seat после SB
   - BTN = предыдущий активный seat перед SB
3. Вывести preflop first-to-act:
   - следующий активный seat после BB
4. Вывести postflop first-to-act:
   - первый активный seat слева от BTN
5. После каждого fold/update порядок должен пересчитываться только по remaining active seats.

Блок C. State tracking по игрокам
1. Для каждого active seat вести:
   - contributed total in hand
   - contributed on current street
   - active/folded/all-in state
2. После confirmed/derived fold:
   - seat исключается из remaining active list
   - seat больше не участвует в actor candidate generation
3. После raise/call/check/bet state должен обновляться immediately.

Блок D. Preflop inference по pot delta
Нужно реализовать правила:
1. delta = pot_after - pot_before
2. needed_call = current_to_call - already_invested_on_street(actor)

Правила:
1. Если preflop, actor не BB special case, delta = 0:
   - derived action = fold
2. Если preflop, actor = BB, round unopened for BB, delta = 0:
   - derived action = check
3. Если delta = needed_call:
   - derived action = call
   - если open raise ещё не было и to_call = BB, разрешается метка limp/call
4. Если delta > needed_call:
   - derived action = raise
   - raise_to = already_invested + delta
5. Если delta < 0:
   - invalid; ничего не форсить
6. Если delta не согласуется с legal action set:
   - пометить ambiguous/conflict
7. Для SB учитывать, что needed_call считается относительно уже вложенного SB.
8. После derived raise current_to_call должен обновляться.

Блок E. Postflop inference
1. Если street opened = false и delta = 0:
   - derived action = check
2. Если street opened = false и delta > 0:
   - derived action = bet
   - bet_size = delta
3. Если street opened = true и delta = 0:
   - candidate action = fold только если direct/structural context подтверждает, иначе не форсить
4. Если street opened = true и delta = needed_call:
   - derived action = call
5. Если street opened = true и delta > needed_call:
   - derived action = raise
6. Postflop delta-only inference делать более консервативно, чем preflop.
7. Для postflop всегда использовать actor-order constraints.

Блок F. Candidate narrowing
1. После каждого confirmed/derived fold сокращать список возможных actor для следующих действий.
2. На flop/turn/river actor candidates должны строиться только из:
   - remaining active seats
   - корректного порядка хода
3. В heads-up:
   - postflop first actor = игрок вне позиции
4. В multiway:
   - порядок от первого активного слева от button

Блок G. Consistency layer
1. Если direct signal и inferred signal совпали:
   - повышать confidence
2. Если direct signal и inferred signal конфликтуют:
   - сохранять конфликт
   - не затирать direct без жёсткого правила
3. Если inferred signal не проходит legality/range checks:
   - не применять
4. Для derived fields/events нужен отдельный reason code:
   - derived_from_blind_ratio
   - derived_from_start_pot
   - derived_from_pot_delta
   - derived_from_actor_order
   - derived_from_remaining_active
   - derived_from_forced_structure

Новые зоны для ручной разметки
Нужно добавить и вручную разметить новые ROI-зоны:

1. Общие зоны
- pot_main_value
- street_indicator_area
- hand_start_anchor_area (если есть визуальный якорь старта руки)
- blind_value_area, если есть стабильное место показа блайндов

2. По каждому seat
Для каждого seat_1 ... seat_8:
- seat_bet_amount_roi
- seat_sb_marker_roi
- seat_bb_marker_roi
- seat_action_highlight_roi, если на столе есть визуальный индикатор очереди хода
- seat_cards_presence_roi, если по картам/overlay можно определять active/inactive status
- seat_stack_roi, только если зона стабильная и действительно полезна
- seat_name_roi оставить как есть, если уже существует; если нет — отдельно не вводить в этом ТЗ

3. Дополнительные условные зоны
Только если они реально стабильны на видео:
- dealer_button_roi per seat or button_marker_roi system
- seat_all_in_marker_roi per seat
- seat_fold_visual_state_roi per seat

Важно по разметке
1. Все новые зоны должны быть описаны единообразно.
2. Для каждого seat ROI naming должно быть строго симметричным.
3. Если какая-то зона нестабильна визуально, её не включать в обязательную первую реализацию.
4. Обязательные минимальные новые зоны первой волны:
- pot_main_value
- street_indicator_area
- seat_bet_amount_roi для всех seat
- seat_sb_marker_roi для всех seat
- seat_bb_marker_roi для всех seat

План выполнения по шагам

Шаг 1. Проектирование inference-layer
Сделать структуру нового inference/state слоя без интеграции в полный pipeline.
Что должно быть:
- data model hand inference state
- data model derived event
- confidence model
- reason codes
- state update API
- basic legality checks API

Шаг 2. Проектирование ROI и схемы новых зон
Сделать полную спецификацию новых ROI:
- имена
- назначение
- формат хранения
- какие обязательные, какие optional
- правила ручной разметки
На этом шаге пользователь вручную размечает новые зоны.

Шаг 3. Реализация forced-bet inference
Реализовать:
- SB ↔ BB derivation
- ante derivation from start pot
- active player count derivation from forced math
- forced contributions generation
Пока без глубокого preflop/postflop action inference.

Шаг 4. Реализация positional/order inference
Реализовать:
- BTN/SB/BB inference
- preflop order
- postflop order
- remaining active order rebuild after fold

Шаг 5. Реализация player state tracking
Реализовать:
- invested_by_street
- current_to_call
- opened aggression
- fold exclusion
- remaining active seats
- actor candidate generation

Шаг 6. Реализация preflop pot-delta inference
Реализовать:
- fold/call/limp/raise inference
- BB special-case check
- raise_to derivation
- legality guards
- derived reason codes

Шаг 7. Реализация postflop inference
Реализовать:
- check/bet/call/raise inference
- more conservative postflop guards
- actor-order restrictions
- no-force policy on weak cases

Шаг 8. Реализация consistency layer
Реализовать:
- direct vs derived reconciliation
- conflict flags
- confidence escalation
- ambiguous retention

Шаг 9. Точечная интеграция с текущим pipeline
Интегрировать новый inference-layer поверх текущего parsing так, чтобы:
- direct parsing не ломался
- inference использовался как fallback/verification
- можно было видеть confirmed/derived/ambiguous отдельно

Шаг 10. Финальная проверка после завершения всего ТЗ
Только после выполнения всех шагов:
- unit tests
- integration tests
- targeted live-eval
- forensic comparison before/after

Правила разработки
1. Идти строго по шагам.
2. Не запускать полные прогоны после каждого шага.
3. На промежуточных шагах допустимы только локальные тесты новой логики.
4. Не вносить unrelated refactor.
5. Не менять старую логику там, где можно добавить новую.
6. Все новые derived решения должны быть объяснимыми reason-code.

Критерии завершения ТЗ
1. Существует отдельный inference-layer.
2. Существует отдельная модель confirmed/derived/ambiguous.
3. Forced-part руки может быть частично восстановлена логикой.
4. Позиции и порядок хода могут быть восстановлены логикой.
5. Preflop action inference работает на разрешённых паттернах.
6. Postflop inference работает консервативно.
7. ROI для стола и blind/bet зон добавлены и описаны.
8. Текущий pipeline не сломан.
9. Полная проверка запускается только после полного завершения всех шагов.