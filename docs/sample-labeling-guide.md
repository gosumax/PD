# Sample Labeling Guide

## Goal
Создать небольшой, но качественный размеченный dataset для Parser PD MVP.

## What to collect first
Собрать 20-30 примеров для каждого важного случая:
- standard open raise
- limp
- cold call
- 3-bet
- 4-bet
- shove
- reshove
- squeeze
- SB complete
- BB check vs complete
- BB raise vs complete
- showdown shown cards
- voluntary show
- late reg banner
- bubble banner
- ITM banner
- after late reg dark banner

## Required metadata for each sample
Для каждого скриншота или клипа записать:
- filename
- tournament name
- buy-in
- tournament format
- players left
- paid places
- stage
- table size
- visible seats count
- expected actions visible
- expected shown cards visible
- notes about blur, overlap, or animation

## Folder structure
```text
samples/
  frames/
  videos/
  labels/
```

## Label file format
Один JSON на каждый файл:
- expected seat names
- expected stacks in BB
- expected action labels
- expected sizing in BB
- expected stage color и stage code
- expected shown cards
- comments

## Labeling rules
1. Размечать только то, что реально видно.
2. Не угадывать скрытые карты.
3. Не угадывать stage по памяти — только по баннеру.
4. Если текст нечитаем даже для человека — пометить как unreadable.
5. Если действие неоднозначно — добавить note.

## Good first dataset composition
- 10 clean frames
- 10 medium quality frames
- 10 hard frames with motion or overlap
- 10 short clips for sequence validation

## Why this matters
Без размеченного dataset OCR tuning и ROI tuning становятся случайными.
Первый parser должен валидироваться на фиксированных примерах.
