# Frame Parser Spec

Техническое задание на модуль Frame Parser для Parser PD MVP.

---

## A. Назначение модуля

### Что такое Frame Parser
Frame Parser — первый детерминированный слой обработки. Модуль принимает на вход один screenshot стола PokerDom и возвращает структурированный JSON с извлечёнными данными.

### Зачем он нужен
- извлечь observable данные из кадра: players, stacks, actions, stage, shown cards
- обеспечить единый контракт input/output для следующих слоёв
- отделить распознавание от интерпретации и агрегации

### Почему это первый практический этап
Без Frame Parser невозможны:
- video ingest и keyframe extraction
- preflop sequence engine
- hand records
- player profile
- field analytics

Frame Parser — фундамент для всей последующей обработки.

---

## B. Жёсткие границы этапа

### Входит
- один screenshot (файл изображения)
- один стол PokerDom
- только preflop-context (какой stage, какие действия видны)
- детерминированное чтение по ROI
- structured JSON output
- debug artifacts

### Не входит
- видео (sequence of frames)
- multi-table
- postflop interpretation
- sequence reconstruction
- player profile UI
- field analytics UI
- агрегация статистики
- сравнение кадров
- определение позиции по порядку действий

---

## C. Входные данные

### Обязательные параметры
| Параметр | Тип | Описание |
|----------|-----|----------|
| `image_path` | string | Абсолютный путь к screenshot |
| `roi_template_path` | string | Путь к roi-template.json |

### Опциональные параметры
| Параметр | Тип | По умолчанию | Описание |
|----------|-----|--------------|----------|
| `frame_index` | int | 0 | Индекс кадра (для логирования) |
| `import_job_id` | string | null | ID задачи импорта (для трассировки) |
| `debug_mode` | bool | false | Сохранять ли debug artifacts |
| `debug_output_dir` | string | "./debug" | Папка для debug artifacts |

### Предположения о layout
- разрешение: 2560×1440 (reference из roi-template.json)
- layout_code: `default_single_table`
- table_size: 6 или 8 max
- все ROI координаты заданы в roi-template.json

---

## D. Выходные данные

### Структура JSON результата
```json
{
  "parser_meta": { ... },
  "table_context": { ... },
  "tournament_context": { ... },
  "stage": { ... },
  "seats": [ ... ],
  "shown_cards": [ ... ],
  "confidence": { ... },
  "debug": { ... }
}
```

### Поля по разделам

#### parser_meta
| Поле | Обязательное | Тип | Описание |
|------|--------------|-----|----------|
| `parser_version` | да | string | Версия парсера |
| `parsed_at` | да | string | ISO timestamp |
| `image_path` | да | string | Путь к исходному файлу |
| `image_hash` | да | string | MD5/SHA256 хеш файла |
| `frame_index` | да | int | Индекс кадра |
| `roi_template_id` | да | string | ID использованного ROI template |
| `parse_duration_ms` | да | int | Время парсинга в ms |

#### table_context
| Поле | Обязательное | Тип | Описание |
|------|--------------|-----|----------|
| `room` | да | string | "PokerDom" |
| `layout_code` | да | string | "default_single_table" |
| `table_size_max` | да | int | 6 или 8 |
| `table_size_current` | нет | int | Текущее число игроков за столом |
| `pot_bb` | нет | float | Размер пота в BB |
| `hero_cards` | нет | array | Карты героя ["As", "Kh"] |

#### tournament_context
| Поле | Обязательное | Тип | Описание |
|------|--------------|-----|----------|
| `tournament_name_raw` | нет | string | Raw OCR текст названия |
| `buy_in_raw` | нет | string | Raw OCR текст бай-ина |
| `players_left_raw` | нет | string | Raw OCR текст |
| `players_left` | нет | int | Распарсенное число |
| `paid_places_raw` | нет | string | Raw OCR текст |
| `paid_places` | нет | int | Распарсенное число |

#### stage
| Поле | Обязательное | Тип | Описание |
|------|--------------|-----|----------|
| `stage_code` | да | string | late_reg, post_late_reg, bubble, itm, final_table, top_3, unknown |
| `stage_color_raw` | нет | string | Цвет из ROI: orange, dark, red, green |
| `stage_confidence` | да | float | 0.0–1.0 |

#### seats (array)
Каждый элемент array — объект seat:

| Поле | Обязательное | Тип | Описание |
|------|--------------|-----|----------|
| `seat_no` | да | int | 1–8 |
| `nick_raw` | нет | string | Raw OCR текст ника |
| `nick` | нет | string | Очищенный ник |
| `stack_bb_raw` | нет | string | Raw OCR текст стека |
| `stack_bb` | нет | float | Стек в BB |
| `stack_bucket` | нет | string | "0-10", "10-15", ... |
| `seat_active` | да | bool | Игрок за столом? |
| `in_hand` | нет | bool | В текущей руке? |
| `has_dealer_button` | нет | bool | Есть кнопка? |
| `action_label_raw` | нет | string | Raw OCR: "fold", "call", "raise", ... |
| `parsed_action_type` | нет | string | Нормализованный тип действия |
| `sizing_bb_raw` | нет | string | Raw OCR размера ставки |
| `sizing_bb` | нет | float | Размер в BB |
| `cards_visible` | нет | bool | Видны карты? |
| `cards_raw` | нет | string | Raw OCR карт |
| `cards_parsed` | нет | array | ["As", "Kh"] |
| `confidence_score` | да | float | 0.0–1.0 для seat |
| `confidence_low_fields` | да | array | Список полей с low confidence |

#### shown_cards (array)
Отдельный массив для всех показанных карт:

| Поле | Обязательное | Тип | Описание |
|------|--------------|-----|----------|
| `seat_no` | да | int | Номер места |
| `cards_raw` | да | string | Raw OCR |
| `cards_parsed` | нет | array | ["As", "Kh"] |
| `source_type` | да | string | showdown, voluntary_show, unknown |
| `confidence` | да | float | 0.0–1.0 |

#### confidence
| Поле | Обязательное | Тип | Описание |
|------|--------------|-----|----------|
| `overall` | да | float | 0.0–1.0 для всего кадра |
| `low_fields` | да | array | Список всех полей с low confidence |
| `failed_fields` | да | array | Список полей, которые не удалось прочитать |

#### debug
| Поле | Обязательное | Тип | Описание |
|------|--------------|-----|----------|
| `debug_image_path` | нет | string | Путь к debug image с ROI overlays |
| `roi_crops_dir` | нет | string | Папка с cropped ROI images |
| `raw_ocr_dir` | нет | string | Папка с raw OCR fragments |

---

## E. Минимальный набор полей

Parser обязан вернуть эти поля даже при отсутствии данных (null допустим):

### Обязательно
- `parser_meta.*` (все поля)
- `table_context.room`
- `table_context.layout_code`
- `table_context.table_size_max`
- `stage.stage_code`
- `stage.stage_confidence`
- `seats[].seat_no`
- `seats[].seat_active`
- `seats[].confidence_score`
- `seats[].confidence_low_fields`
- `confidence.overall`
- `confidence.low_fields`
- `confidence.failed_fields`

### Optional (null если не удалось прочитать)
- все `*_raw` поля
- все числовые поля (`stack_bb`, `players_left`, etc.)
- `nick`, `cards_parsed`, `sizing_bb`

---

## F. Seat Model

### Структура seat объекта
```json
{
  "seat_no": 1,
  "nick_raw": "Player123",
  "nick": "Player123",
  "stack_bb_raw": "45.5",
  "stack_bb": 45.5,
  "stack_bucket": "40-100",
  "seat_active": true,
  "in_hand": true,
  "has_dealer_button": false,
  "action_label_raw": "raises",
  "parsed_action_type": "open_raise",
  "sizing_bb_raw": "2.5",
  "sizing_bb": 2.5,
  "cards_visible": false,
  "cards_raw": null,
  "cards_parsed": null,
  "confidence_score": 0.92,
  "confidence_low_fields": []
}
```

### Логика заполнения seat_active
- `true` — место занято игроком (виден ник или стек)
- `false` — место пустое

### Логика заполнения in_hand
- `true` — игрок участвует в текущей руке
- `false` — игрок сфолдил
- `null` — невозможно определить

### Логика заполнения stack_bucket
Определяется по `stack_bb`:
- 0–10 → "0-10"
- 10–15 → "10-15"
- 15–20 → "15-20"
- 20–30 → "20-30"
- 30–40 → "30-40"
- 40–100 → "40-100"
- 100–200 → "100-200"
- 200+ → "200+"

---

## G. Tournament/Stage Context

### Определение stage
Stage определяется по цвету плашки (banner) в интерфейсе PokerDom.

| stage_color_raw | stage_code | Описание |
|-----------------|------------|----------|
| orange | late_reg | Late Registration |
| dark | post_late_reg | After Late Registration |
| red | bubble | Direct Bubble |
| green | itm | ITM / Prizes |

### Если stage не определяется
- `stage_code` = "unknown"
- `stage_color_raw` = null или raw значение
- `stage_confidence` = 0.0
- поле добавляется в `confidence.low_fields`

### Дополнительные правила
- Final Table, Near Final Table, Top 3 — определяются логически по players_left
- На этом этапе parser только читает banner color, логический вывод stage — следующий слой

### Tournament context
- `players_left` — число оставшихся игроков в турнире
- `paid_places` — число призовых мест
- Оба поля optional, помечаются как confidence low если нечитаемы

---

## H. Confidence Low Rules

### Когда поле помечается confidence low
1. OCR вернул текст, но уверенность ниже порога (например, < 0.7)
2. Текст распознан, но не проходит валидацию формата
3. ROI область пуста или перекрыта
4. Несколько конфликтующих чтений

### Когда поле можно оставить null
1. ROI область не найдена в template
2. Данные не видны на кадре (например, карты скрыты)
3. OCR не вернул никакого текста

### Когда parser не должен выдумывать значение
Parser **никогда** не должен:
- угадывать nick по частичному совпадению
- интерполировать stack по соседним значениям
- присваивать stage без чёткого banner color
- придумывать cards, если они не видны

### Принцип
**Лучше null + confidence low, чем ложная уверенность.**

### Пример confidence low
```json
{
  "seat_no": 3,
  "nick_raw": "Play??123",
  "nick": null,
  "stack_bb": 25.0,
  "confidence_score": 0.65,
  "confidence_low_fields": ["nick"]
}
```

### Пороги confidence
| Диапазон | Статус | Действие |
|----------|--------|----------|
| 0.9–1.0 | high | Поле считается достоверным |
| 0.7–0.9 | medium | Поле допустимо, но требует внимания |
| 0.5–0.7 | low | Поле помечается confidence_low |
| 0.0–0.5 | fail | Поле null, добавляется в failed_fields |

---

## I. Debug Artifacts

### При debug_mode=true parser сохраняет:

#### 1. Debug Image
- путь: `{debug_output_dir}/{image_hash}_debug.png`
- содержание: исходный кадр с нарисованными ROI bounding boxes

#### 2. ROI Crops
- путь: `{debug_output_dir}/{image_hash}/crops/`
- содержание: отдельные PNG файлы для каждого ROI
-命名: `{seat_no}_{field}.png` или `global_{field}.png`

#### 3. Raw OCR Fragments
- путь: `{debug_output_dir}/{image_hash}/ocr/`
- содержание: TXT файлы с raw OCR output для каждого ROI
-命名: `{seat_no}_{field}_raw.txt`

#### 4. Final JSON
- путь: `{debug_output_dir}/{image_hash}_result.json`
- содержание: полный output JSON

### Структура debug папки
```
debug/
├── abc123_debug.png
├── abc123_result.json
└── abc123/
    ├── crops/
    │   ├── seat_1_nick.png
    │   ├── seat_1_stack_bb.png
    │   ├── global_players_left.png
    │   └── ...
    └── ocr/
        ├── seat_1_nick_raw.txt
        ├── seat_1_stack_bb_raw.txt
        └── ...
```

---

## J. Definition of Done

Этап считается завершённым, когда:

### 1. Реализован модуль
- [ ] Создан `app/parsers/frame_parser.py`
- [ ] Модуль принимает input по контракту (пункт C)
- [ ] Модуль возвращает output по контракту (пункт D)

### 2. Реализованы ROI reading
- [ ] Чтение всех ROI из roi-template.json
- [ ] Извлечение регионов из изображения
- [ ] OCR текстовых ROI

### 3. Реализованы confidence rules
- [ ] Расчёт confidence для каждого поля
- [ ] Пометка confidence_low_fields
- [ ] Пометка failed_fields

### 4. Реализованы debug artifacts
- [ ] Debug image с ROI overlays
- [ ] ROI crops сохраняются в папку
- [ ] Raw OCR сохраняется в файлы

### 5. Протестировано на sample frames
- [ ] Минимум 10 размеченных sample frames
- [ ] Все sample frames парсятся без падений
- [ ] Confidence корректно помечает проблемные поля

### 6. Документация
- [ ] Код задокументирован docstrings
- [ ] README обновлён (если нужно)

---

## K. Out of Scope

Следующее **не входит** в этот этап:

### Обработка
- видео и video sequences
- multi-table detection
- postflop interpretation (flop, turn, river)
- sequence reconstruction (порядок действий)
- hand identification

### Аналитика
- player profile aggregation
- field analytics aggregation
- position inference
- action interpretation (нормализация действий)

### UI
- любой интерфейс
- просмотр результатов
- валидация через UI

### Интеграции
- запись в SQLite
- export в Excel
- API endpoints

### AI/ML
- нейросетевой OCR
- классификация сцен
- детекция объектов

---

## Приложение: Пример полного output

```json
{
  "parser_meta": {
    "parser_version": "0.1.0",
    "parsed_at": "2026-03-07T12:00:00Z",
    "image_path": "/path/to/screenshot.png",
    "image_hash": "abc123def456",
    "frame_index": 0,
    "roi_template_id": "pokerdom_single_table_v1",
    "parse_duration_ms": 450
  },
  "table_context": {
    "room": "PokerDom",
    "layout_code": "default_single_table",
    "table_size_max": 8,
    "table_size_current": 7,
    "pot_bb": 3.5,
    "hero_cards": ["As", "Kh"]
  },
  "tournament_context": {
    "tournament_name_raw": "Weekly Special $50",
    "buy_in_raw": "$50",
    "players_left_raw": "142",
    "players_left": 142,
    "paid_places_raw": "18",
    "paid_places": 18
  },
  "stage": {
    "stage_code": "post_late_reg",
    "stage_color_raw": "dark",
    "stage_confidence": 0.95
  },
  "seats": [
    {
      "seat_no": 1,
      "nick_raw": "PokerShark",
      "nick": "PokerShark",
      "stack_bb_raw": "35.2",
      "stack_bb": 35.2,
      "stack_bucket": "30-40",
      "seat_active": true,
      "in_hand": true,
      "has_dealer_button": false,
      "action_label_raw": "raises",
      "parsed_action_type": null,
      "sizing_bb_raw": "2.5",
      "sizing_bb": 2.5,
      "cards_visible": false,
      "cards_raw": null,
      "cards_parsed": null,
      "confidence_score": 0.88,
      "confidence_low_fields": []
    },
    {
      "seat_no": 2,
      "nick_raw": "???",
      "nick": null,
      "stack_bb_raw": "18.0",
      "stack_bb": 18.0,
      "stack_bucket": "15-20",
      "seat_active": true,
      "in_hand": false,
      "has_dealer_button": true,
      "action_label_raw": null,
      "parsed_action_type": null,
      "sizing_bb_raw": null,
      "sizing_bb": null,
      "cards_visible": false,
      "cards_raw": null,
      "cards_parsed": null,
      "confidence_score": 0.55,
      "confidence_low_fields": ["nick"]
    }
  ],
  "shown_cards": [],
  "confidence": {
    "overall": 0.78,
    "low_fields": ["seats.2.nick"],
    "failed_fields": []
  },
  "debug": {
    "debug_image_path": "/debug/abc123def456_debug.png",
    "roi_crops_dir": "/debug/abc123def456/crops/",
    "raw_ocr_dir": "/debug/abc123def456/ocr/"
  }
}
```
