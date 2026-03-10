# Chat-First Parser Pipeline Implementation Plan

## Overview
Перевод парсера на архитектуру `chat-first + table-support + deterministic ROI` для новой раскладки `table-left + chat-right` (1358x698).

---

## Phase 1: Layout Profile & ROI Template

### 1.1 Create new layout profile `layout_chat_right_v1.json`
**File:** `roi-template-v2.json` (переименовать/расширить)

**Structure:**
```json
{
  "room": "PokerDom",
  "layout_code": "layout_chat_right_v1",
  "resolution_reference": { "width": 1358, "height": 698 },
  "layout_regions": {
    "table": { "x": 0, "y": 0, "w": 787, "h": 698 },
    "chat": { "x": 797, "y": 0, "w": 561, "h": 698 }
  },
  "chat_regions": {
    "chat_container": {...},
    "chat_feed": {...},
    "chat_header": {...},
    "chat_input_area": {...}
  },
  "table_regions": {
    "table_area": {...},
    "pot_text_region": {...},
    "pot_chip_region": {...},
    "board_region": {...},
    "hero_seat_region": {...}
  },
  "seats": [...]
}
```

### 1.2 Define Chat ROI zones (based on Screenshot_3/4 analysis)
- `chat_container`: x=797, y=0, w=561, h=698 (весь правый блок)
- `chat_feed`: x=807, y=50, w=541, h=598 (область истории)
- `chat_header`: x=797, y=0, w=561, h=50 (заголовок "Чат")
- `chat_input_area`: x=797, y=658, w=561, h=40 (поле ввода)

### 1.3 Define Table ROI zones
- `table_area`: x=0, y=0, w=787, h=698
- `pot_text_region`: x=340, y=290, w=140, h=30 (текст "Банк: X")
- `board_region`: x=300, y=250, w=200, h=60 (все board cards одной зоной)
- `hero_seat_region`: x=360, y=380, w=100, h=80

### 1.4 Define Seat regions (8-max, ориентировочно по скринам)
- seat_top (seat 1): x=360, y=30, w=100, h=100
- seat_top_right (seat 2): x=550, y=80, w=100, h=100
- seat_right (seat 3): x=650, y=250, w=100, h=100
- seat_bottom_right (seat 4): x=550, y=450, w=100, h=100
- seat_bottom (seat 5): x=360, y=490, w=100, h=100
- seat_bottom_left (seat 6): x=150, y=450, w=100, h=100
- seat_left (seat 7): x=100, y=250, w=100, h=100
- seat_top_left (seat 8): x=150, y=80, w=100, h=100

Каждый seat имеет подзоны:
- `name_region` (смещение внутри seat блока)
- `stack_region` (смещение внутри seat блока)

---

## Phase 2: Data Models for Chat-First Architecture

### 2.1 New models in `app/models/hand_record.py`

**ChatEvent:**
```python
class ChatEventType(str, Enum):
    NEW_HAND = "NEW_HAND"
    ANTE = "ANTE"
    SMALL_BLIND = "SMALL_BLIND"
    BIG_BLIND = "BIG_BLIND"
    DEAL_HOLE = "DEAL_HOLE"
    DEAL_FLOP = "DEAL_FLOP"
    DEAL_TURN = "DEAL_TURN"
    DEAL_RIVER = "DEAL_RIVER"
    CHECK = "CHECK"
    BET = "BET"
    CALL = "CALL"
    RAISE_TO = "RAISE_TO"
    FOLD = "FOLD"
    ALL_IN = "ALL_IN"
    UNCALLED_RETURN = "UNCALLED_RETURN"
    SHOW_HAND = "SHOW_HAND"
    WIN_POT = "WIN_POT"
    IGNORE = "IGNORE"

class ChatEvent(BaseModel):
    event_type: ChatEventType
    raw_text: str
    player_name: Optional[str] = None
    amount: Optional[int] = None  # в фишках
    cards: Optional[List[str]] = None
    street: Optional[str] = None  # preflop, flop, turn, river
    hand_id: Optional[str] = None
    confidence: float = 0.0
```

**HandStructure:**
```python
class HandAction(BaseModel):
    street: str
    actor: str
    action_type: str
    amount: Optional[int] = None
    raw_text: str
    confidence: float

class ShowdownInfo(BaseModel):
    player: str
    shown_cards: List[str]
    combination_text: Optional[str] = None
    confidence: float

class WinnerInfo(BaseModel):
    player: str
    amount: int
    bank_type: Optional[str] = None
    raw_text: str

class HandRecord(BaseModel):
    hand_id: Optional[str] = None
    timestamp: Optional[str] = None
    blind_level: Optional[Dict] = None
    players: List[str] = []
    seat_map: Dict[int, str] = {}  # seat_no -> player_name
    starting_stacks: Dict[str, int] = {}  # player_name -> chips
    actions: List[HandAction] = []
    board: List[str] = []
    showdown: List[ShowdownInfo] = []
    winners: List[WinnerInfo] = []
    confidence_summary: Dict[str, float] = {}
```

---

## Phase 3: Chat Parser Implementation

### 3.1 Create `app/parsers/chat_parser.py`

**ChatParser class:**
- `parse_chat_lines(raw_text: str) -> List[ChatEvent]`
- `_normalize_text(text: str) -> str` - очистка, нормализация символов
- `_classify_line(text: str) -> ChatEventType`
- `_extract_player_name(text: str) -> Optional[str]`
- `_extract_amount(text: str) -> Optional[int]` - парсинг сумм типа "1 000", "19 990"
- `_extract_cards(text: str) -> List[str]` - парсинг карт типа "Ah Kd"
- `_parse_hand_id(text: str) -> Optional[str]`

**Regex patterns:**
```python
PATTERNS = {
    "new_hand": r"Начинается новая рука #?(\d+)",
    "ante": r"(.+?) ставит анте (\d[\d\s]*)",
    "sb": r"(.+?) ставит малый блайнд (\d[\d\s]*)",
    "bb": r"(.+?) ставит большой блайнд (\d[\d\s]*)",
    "deal_flop": r"Раздаётся флоп",
    "deal_turn": r"Раздаётся тёрн",
    "deal_river": r"Раздаётся ривер",
    "check": r"(.+?) делает чек",
    "bet": r"(.+?) ставит (\d[\d\s]*)",
    "call": r"(.+?) уравнивает",
    "raise": r"(.+?) повышает до (\d[\d\s]*)",
    "fold": r"(.+?) сбрасывает",
    "all_in": r"(.+?) идёт ва-банк",
    "win": r"(.+?) выигрывает (\d[\d\s]*)",
    "show": r"(.+?) показывает",
}
```

---

## Phase 4: Table Parser (Support Role)

### 4.1 Refactor `app/parsers/frame_parser.py`

**Changes:**
1. Добавить метод `_parse_chat_region()`
2. Модифицировать `_parse_seats()` для чтения `stack_chips` вместо `stack_bb`
3. Добавить метод `_build_seat_map()` - связка nick -> seat
4. Ослабить зависимость от верхней панели (tournament context)

### 4.2 New SeatInfo fields
- `stack_chips_raw: Optional[str]`
- `stack_chips: Optional[int]`
- Убрать `stack_bb` как обязательное поле

---

## Phase 5: Multi-Frame Aggregation

### 5.1 Create `app/pipeline/hand_aggregator.py`

**HandAggregator class:**
```python
class HandAggregator:
    def aggregate_frames(self, frame_results: List[FrameResult]) -> HandRecord:
        # 1. Объединить OCR строки чата
        # 2. Выбрать наиболее частые/уверенные значения
        # 3. Построить seat_map из нескольких кадров
        # 4. Усреднить stack values
        pass
    
    def _merge_chat_lines(self, lines: List[str]) -> List[str]:
        # Дедупликация + выбор лучшей версии
        pass
    
    def _best_stack_value(self, stacks: List[Tuple[int, float]]) -> int:
        # Выбор по majority/confidence
        pass
```

---

## Phase 6: Integration Pipeline

### 6.1 Create `app/pipeline/hand_pipeline.py`

**HandPipeline class:**
```python
class HandPipeline:
    def parse_hand(self, frames: List[str]) -> HandRecord:
        """
        1. Прочитать chat_feed из всех кадров
        2. Разбить на candidate lines
        3. Нормализовать линии
        4. Выделить hand boundaries
        5. Собрать actions и streets
        6. Выделить board из чата
        7. Выделить showdown и winners
        8. Отдельно прочитать table seat blocks
        9. Собрать seat_map и stack snapshots
        10. Склеить всё в final hand object
        """
        pass
```

---

## Phase 7: Testing & Validation

### 7.1 Test on sample frames
- `samples/frames/Screenshot_3.png`
- `samples/frames/Screenshot_4.png`

### 7.2 Validation checklist
- [ ] префлоп / новая рука / анте / блайнды
- [ ] флоп
- [ ] тёрн
- [ ] ривер
- [ ] showdown
- [ ] winner lines
- [ ] устойчивость seat name + stack parse
- [ ] устойчивость pot parse
- [ ] корректность отделения чата от стола

---

## Files to Create/Modify

### New Files:
1. `app/models/hand_record.py` - модели для HandRecord, ChatEvent
2. `app/parsers/chat_parser.py` - парсер чата
3. `app/pipeline/hand_aggregator.py` - агрегация нескольких кадров
4. `app/pipeline/hand_pipeline.py` - основной пайплайн

### Modified Files:
1. `roi-template-v2.json` - полный ROI профиль для layout_chat_right_v1
2. `app/models/frame_record.py` - добавить stack_chips поля
3. `app/parsers/frame_parser.py` - интеграция с chat parsing
4. `app/roi/roi_registry.py` - поддержка chat_regions и table_regions
5. `run_frame_parser.py` - использование нового пайплайна

---

## Expected Output

### Example Parsed Hand JSON:
```json
{
  "hand_id": "2718502520",
  "players": ["guru767", "tootski01", "stas2393123", "romik151", "bondarb12", "desperaddo", "iambizion"],
  "seat_map": {
    "1": "guru767",
    "2": "tootski01",
    "3": "stas2393123",
    "4": "romik151",
    "5": "bondarb12",
    "6": "desperaddo",
    "7": "iambizion"
  },
  "starting_stacks": {
    "guru767": 89141,
    "tootski01": 217280,
    ...
  },
  "actions": [
    {"street": "preflop", "actor": "guru767", "action_type": "ANTE", "amount": 500, "raw_text": "guru767 ставит анте 500"},
    ...
  ],
  "board": ["Ah", "Kd", "7c", "Ts", "2h"],
  "winners": [...],
  "confidence_summary": {"overall": 0.85}
}
```

---

## Remaining Issues (Known Limitations)
1. Board cards визуальное распознавание не реализовано (только из чата)
2. Hero position определение требует дополнительной логики
3. Dealer button детекция опциональна
4. Верхняя панель игнорируется по умолчанию

---

## Next Steps After Implementation
1. Протестировать на предоставленных скриншотах
2. Проверить качество OCR чата
3. Настроить ROI по фактическим результатам
4. Добавить обработку edge cases