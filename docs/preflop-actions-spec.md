# Preflop Actions Spec

## Обязательные действия
- fold
- limp
- open raise
- overcall
- cold call
- isolate
- 3-bet
- 4-bet
- 5-bet
- all-in
- open shove
- reshove
- call all-in
- squeeze
- SB complete
- BB check vs complete
- BB raise vs complete

## Требования
- хранить sizing в BB
- хранить порядок действий
- хранить, кто был первым агрессором
- отличать open shove от reshove
- отличать squeeze от обычного 3-bet
- отдельно учитывать игру SB vs BB

## Sequence example
UTG fold → HJ open 2.1bb → BTN call → SB reshove 18bb → BB fold → HJ fold → BTN call
