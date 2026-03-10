# ROI Map Spec

## Что такое ROI
ROI = Region of Interest, область экрана, откуда читается конкретный тип информации.

## Обязательные ROI
Для каждого seat:
- nickname ROI
- stack ROI
- action ROI
- bet/sizing ROI
- shown cards ROI

Общие:
- hero cards ROI
- pot ROI
- players left ROI
- paid places ROI
- stage color ROI
- blind info ROI
- tournament title / buy-in ROI (если доступно)

## Требования
- карта ROI фиксируется под PokerDom и конкретный layout
- каждая ROI должна иметь имя, координаты, тип данных и стратегию чтения
- нужны debug overlays, чтобы визуально проверять попадание ROI

## Формат шаблона
См. `roi-template.json` в корне проекта.
