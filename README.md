# Parser PD

Локальная система префлоп-разведки по MTT-оппонентам на основе видео с PokerDom.

## Цель MVP
Собирать и показывать player profile и field analytics:
- только preflop на MVP
- offline video processing
- сначала 1 стол, затем 4, затем 9
- shown cards (showdown и voluntary show) — источник подтверждённых рук

## Базовые принципы
- один рум: PokerDom
- один layout
- детерминированные ROI вместо «магического» распознавания всего экрана
- локальное хранение данных в SQLite
- все неуверенные распознавания помечаются как confidence low
- без HUD и realtime в MVP

## Что уже подготовлено
- SQLite schema (`sqlite-schema.sql`)
- ROI template (`roi-template.json`)
- Frame parser contract (`docs/frame-parser-contract.md`)
- Sample labeling guide (`docs/sample-labeling-guide.md`)
- Структура проекта (app/, scripts/, tests/, samples/, data/, debug/)

## Структура папок
```
├── app/           # Python-модули (parsers, ocr, roi, storage, pipeline)
├── config/        # Конфигурация (settings.example.json)
├── data/          # База данных SQLite
├── debug/         # Debug-артефакты
├── docs/          # Техническая документация
├── samples/       # Sample-кадры и видео для тестирования
├── scripts/       # Скрипты импорта и обработки
├── tests/         # Тесты
```

## С чего начинать разработку
1. Подготовить sample frames по `docs/sample-labeling-guide.md`
2. Реализовать frame parser по `docs/frame-parser-contract.md`
3. Валидировать на размеченных примерах

**Подробная документация:** см. `docs/` → `docs/docs-index.md`
