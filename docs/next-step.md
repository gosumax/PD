# Next Step

## Текущий статус
Подготовлены:
- SQLite schema (`sqlite-schema.sql`)
- ROI template (`roi-template.json`)
- Frame parser contract (`docs/frame-parser-contract.md`)
- Frame parser spec (`docs/frame-parser-spec.md`) ← ТЗ на implementation
- Sample labeling guide (`docs/sample-labeling-guide.md`)

## Следующий практический этап
Реализовать frame parser по ТЗ `docs/frame-parser-spec.md`.

### Ограничения первого frame parser
- один скриншот (не видео)
- один стол
- только preflop
- без sequence reconstruction
- результат: структурированный output кадра с confidence low и debug artifacts

### Критерии успеха
- nick read стабилен на test dataset
- stack_bb read стабилен на test dataset
- stage banner color стабилен на test dataset
- shown cards извлекаются, когда явно видны
- action label и sizing извлекаются, когда явно видны

### Перед implementation
1. Подготовить 20-30 sample frames по `docs/sample-labeling-guide.md`
2. Разметить их вручную
3. Реализовать frame parser по `docs/frame-parser-spec.md`
4. Валидировать parser на размеченных примерах
