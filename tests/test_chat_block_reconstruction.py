from __future__ import annotations

from pathlib import Path
import sys
import json

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.parsers.chat_reconstruction import ChatBlockReconstructor
from app.roi.chat_blocks import ChatBlock, load_chat_blocks_config


def test_chat_blocks_config_load_and_validation(tmp_path: Path) -> None:
    cfg_path = tmp_path / "chat_blocks.json"
    cfg_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "resolution": {"width": 1920, "height": 1080},
                "chat_roi": {"x1": 1400, "y1": 90, "x2": 1880, "y2": 950},
                "blocks": [
                    {"block_id": "b1", "x1": 1400, "y1": 100, "x2": 1880, "y2": 130, "order_index": 1},
                    {"block_id": "b2", "x1": 1400, "y1": 132, "x2": 1880, "y2": 162, "order_index": 2},
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    payload = load_chat_blocks_config(cfg_path)
    assert list(payload.get("errors") or []) == []
    blocks = list(payload.get("blocks") or [])
    assert len(blocks) == 2
    assert isinstance(blocks[0], ChatBlock)
    assert blocks[0].block_id == "b1"


def test_message_reconstruction_hhmm_new_message_and_continuation() -> None:
    reconstructor = ChatBlockReconstructor()
    block = ChatBlock(block_id="b1", x1=0, y1=0, x2=100, y2=40, order_index=1)

    result = reconstructor.process_frame(
        frame_index=1,
        blocks=[block],
        read_block_lines=lambda _b: ["12:10 Hero СЃС‚Р°РІРёС‚ 100", "РІ Р±Р°РЅРє", "12:11 Villain СѓСЂР°РІРЅРёРІР°РµС‚ 100"],
    )

    messages = list(result.get("reconstructed_messages") or [])
    assert messages == [
        "12:10 Hero СЃС‚Р°РІРёС‚ 100 РІ Р±Р°РЅРє",
        "12:11 Villain СѓСЂР°РІРЅРёРІР°РµС‚ 100",
    ]
    assert list(result.get("new_messages") or []) == messages


def test_111_timestamp_prefix_starts_new_message() -> None:
    reconstructor = ChatBlockReconstructor(min_bottom_scan_blocks=1)
    block = ChatBlock(block_id="b1", x1=0, y1=0, x2=100, y2=40, order_index=1)

    result = reconstructor.process_frame(
        frame_index=1,
        blocks=[block],
        read_block_lines=lambda _b: ["[11:35] @ a c6pacbisaet", "111:35] @ b c6pacbisaet"],
    )

    assert list(result.get("reconstructed_messages") or []) == [
        "[11:35] @ a c6pacbisaet",
        "111:35] @ b c6pacbisaet",
    ]


def test_incremental_bottom_scan_and_upward_expansion_on_change() -> None:
    reconstructor = ChatBlockReconstructor(min_bottom_scan_blocks=2)
    blocks = [
        ChatBlock(block_id="top", x1=0, y1=0, x2=100, y2=20, order_index=1),
        ChatBlock(block_id="mid", x1=0, y1=20, x2=100, y2=40, order_index=2),
        ChatBlock(block_id="bot", x1=0, y1=40, x2=100, y2=60, order_index=3),
    ]

    frame_map = {
        1: {"top": ["12:01 top"], "mid": ["12:02 mid"], "bot": ["12:03 bot"]},
        2: {"top": ["12:01 top"], "mid": ["12:02 mid"], "bot": ["12:04 bot_new"]},
        3: {"top": ["12:01 top"], "mid": ["12:05 mid_new"], "bot": ["12:06 bot_new2"]},
    }

    def _reader(frame_idx: int):
        return lambda b: list(frame_map[frame_idx][b.block_id])

    baseline = reconstructor.process_frame(frame_index=1, blocks=blocks, read_block_lines=_reader(1))
    assert str(baseline.get("scan_mode")) == "baseline_full_scan"
    assert list(baseline.get("scanned_blocks") or []) == ["top", "mid", "bot"]

    second = reconstructor.process_frame(frame_index=2, blocks=blocks, read_block_lines=_reader(2))
    assert str(second.get("scan_mode")) == "incremental_bottom_up"
    assert list(second.get("scanned_blocks") or []) == ["bot", "mid"]
    assert list(second.get("changed_blocks") or []) == ["bot"]
    assert str(second.get("scan_stopped_on_block") or "") == "mid"

    third = reconstructor.process_frame(frame_index=3, blocks=blocks, read_block_lines=_reader(3))
    assert list(third.get("scanned_blocks") or []) == ["bot", "mid", "top"]
    assert list(third.get("changed_blocks") or []) == ["bot", "mid"]
    assert str(third.get("scan_stopped_on_block") or "") == "top"


def test_new_message_with_small_ocr_variation_is_not_dropped_as_seen() -> None:
    reconstructor = ChatBlockReconstructor(min_bottom_scan_blocks=1)
    block = ChatBlock(block_id="b1", x1=0, y1=0, x2=100, y2=40, order_index=1)

    baseline = reconstructor.process_frame(
        frame_index=1,
        blocks=[block],
        read_block_lines=lambda _b: ["[11:34] @ hero ctasut ante 60"],
    )
    assert list(baseline.get("new_messages") or []) == ["[11:34] @ hero ctasut ante 60"]

    second = reconstructor.process_frame(
        frame_index=2,
        blocks=[block],
        read_block_lines=lambda _b: ["[11:34] @ hero ctasut ante 6O", "[11:35] @ hero cta5ut ante 60"],
    )
    assert list(second.get("new_messages") or [])[-1] == "[11:35] @ hero cta5ut ante 60"
    assert "[11:35] @ hero cta5ut ante 60" not in list(second.get("dropped_as_seen_messages") or [])


def test_visible_street_row_keeps_occurrence_id_across_ocr_and_card_drift() -> None:
    reconstructor = ChatBlockReconstructor(min_bottom_scan_blocks=1)
    block = ChatBlock(block_id="b1", x1=0, y1=0, x2=100, y2=40, order_index=1)

    first = reconstructor.process_frame(
        frame_index=1100,
        blocks=[block],
        read_block_lines=lambda _b: ["[23:06] @ Pasnaérca Onon |"],
    )
    second = reconstructor.process_frame(
        frame_index=1120,
        blocks=[block],
        read_block_lines=lambda _b: ["[23:06] @ Pasgaétca Onon 2 @lJe[4 a] |"],
    )

    first_ids = list(first.get("reconstructed_message_occurrence_ids") or [])
    second_ids = list(second.get("reconstructed_message_occurrence_ids") or [])
    assert len(first_ids) == len(second_ids) == 1
    assert first_ids[0] == second_ids[0]
    assert list(second.get("new_messages") or []) == []


def test_visible_turn_row_keeps_occurrence_id_across_teepx_ocr_drift() -> None:
    reconstructor = ChatBlockReconstructor(min_bottom_scan_blocks=1)
    block = ChatBlock(block_id="b1", x1=0, y1=0, x2=100, y2=40, order_index=1)

    first = reconstructor.process_frame(
        frame_index=2540,
        blocks=[block],
        read_block_lines=lambda _b: ["[23:07] @ Pasnaétca Tépu |"],
    )
    second = reconstructor.process_frame(
        frame_index=2560,
        blocks=[block],
        read_block_lines=lambda _b: ["[23:07] @ Pasgaétca Téepx HO@[52]4+] Ae]"],
    )

    assert first["reconstructed_message_occurrence_ids"] == second[
        "reconstructed_message_occurrence_ids"
    ]
    assert list(second.get("new_messages") or []) == []


def test_valid_forced_bet_prefix_survives_reconstruction_order() -> None:
    reconstructor = ChatBlockReconstructor(min_bottom_scan_blocks=1)
    blocks = [
        ChatBlock(block_id=f"b{i:02d}", x1=0, y1=i * 10, x2=100, y2=i * 10 + 9, order_index=i)
        for i in range(1, 10)
    ]
    frame_lines = {
        "b01": ["[11:34] @ p1 ctasut ante 60"],
        "b02": ["[11:34] @ p2 ctasut ante 60"],
        "b03": ["[11:34] @ p3 ctasut ante 60"],
        "b04": ["[11:34] @ p4 ctasut ante 60"],
        "b05": ["[11:34] @ p5 ctasut ante 60"],
        "b06": ["[11:34] @ p6 ctasut manbiii 6naiing 250"],
        "b07": ["[11:34] @ p7 ctasut 6onbwoii 6naiing"],
        "b08": ["500"],
        "b09": ["[11:34] @ Pasgaiotca kaptor"],
    }

    result = reconstructor.process_frame(
        frame_index=1,
        blocks=blocks,
        read_block_lines=lambda b: list(frame_lines[b.block_id]),
    )
    messages = list(result.get("reconstructed_messages") or [])
    assert messages[:6] == [
        "[11:34] @ p1 ctasut ante 60",
        "[11:34] @ p2 ctasut ante 60",
        "[11:34] @ p3 ctasut ante 60",
        "[11:34] @ p4 ctasut ante 60",
        "[11:34] @ p5 ctasut ante 60",
        "[11:34] @ p6 ctasut manbiii 6naiing 250",
    ]
    assert "[11:34] @ p7 ctasut 6onbwoii 6naiing 500" in messages


def test_unchanged_upper_blocks_are_not_rescanned_forever() -> None:
    reconstructor = ChatBlockReconstructor(min_bottom_scan_blocks=2)
    blocks = [
        ChatBlock(block_id=f"b{i}", x1=0, y1=i * 10, x2=100, y2=i * 10 + 9, order_index=i)
        for i in range(1, 6)
    ]
    frame_map = {bid: [f"[11:34] {bid}"] for bid in [b.block_id for b in blocks]}

    baseline = reconstructor.process_frame(
        frame_index=1,
        blocks=blocks,
        read_block_lines=lambda b: list(frame_map[b.block_id]),
    )
    assert list(baseline.get("scanned_blocks") or []) == ["b1", "b2", "b3", "b4", "b5"]

    second = reconstructor.process_frame(
        frame_index=2,
        blocks=blocks,
        read_block_lines=lambda b: list(frame_map[b.block_id]),
    )
    assert list(second.get("scanned_blocks") or []) == ["b5", "b4"]
    assert list(second.get("changed_blocks") or []) == []
    assert str(second.get("scan_stopped_on_block") or "") == "b4"

    third = reconstructor.process_frame(
        frame_index=3,
        blocks=blocks,
        read_block_lines=lambda b: list(frame_map[b.block_id]),
    )
    assert list(third.get("scanned_blocks") or []) == ["b5", "b4"]
    assert list(third.get("changed_blocks") or []) == []


def test_forced_bet_ocr_token_fix_normalizes_ante_before_reconstruction() -> None:
    reconstructor = ChatBlockReconstructor(min_bottom_scan_blocks=1)
    block = ChatBlock(block_id="b1", x1=0, y1=0, x2=100, y2=40, order_index=1)

    baseline = reconstructor.process_frame(
        frame_index=1,
        blocks=[block],
        read_block_lines=lambda _b: [
            "[11:34] @ p1 ctasut ante 60",
            "[11:34] @ p2 ctasut axte 60",
            "[11:34] @ p3 ctasut manbiii 6naiing 250",
            "[11:34] @ p4 ctasut 6onbwoii 6naiing 500",
        ],
    )
    assert list(baseline.get("reconstructed_messages") or []) == [
        "[11:34] @ p1 ctasut ante 60",
        "[11:34] @ p2 ctasut ante 60",
        "[11:34] @ p3 ctasut manbiii 6naiing 250",
        "[11:34] @ p4 ctasut 6onbwoii 6naiing 500",
    ]


def test_forced_bet_token_fix_keeps_only_truly_new_message() -> None:
    reconstructor = ChatBlockReconstructor(min_bottom_scan_blocks=1)
    block = ChatBlock(block_id="b1", x1=0, y1=0, x2=100, y2=40, order_index=1)

    reconstructor.process_frame(
        frame_index=1,
        blocks=[block],
        read_block_lines=lambda _b: [
            "[11:34] @ p1 ctasut ante 60",
            "[11:34] @ p2 ctasut axte 60",
            "[11:34] @ p3 ctasut manbiii 6naiing 250",
            "[11:34] @ p4 ctasut 6onbwoii 6naiing 500",
        ],
    )

    second = reconstructor.process_frame(
        frame_index=2,
        blocks=[block],
        read_block_lines=lambda _b: [
            "[11:34] @ p1 ctasut ante 60",
            "[11:34] @ p2 ctasut ante 60",
            "[11:34] @ p3 ctasut manbiii 6naiing 250",
            "[11:34] @ p4 ctasut 6onbwoii 6naiing 500",
            "[11:35] @ Pasgaiotca Kaptor",
        ],
    )
    assert list(second.get("new_messages") or []) == ["[11:35] @ Pasgaiotca Kaptor"]
    assert int(second.get("overlap_count") or 0) == 4


def test_ante_correction_does_not_replay_after_blinds() -> None:
    reconstructor = ChatBlockReconstructor(min_bottom_scan_blocks=1)
    block = ChatBlock(block_id="b1", x1=0, y1=0, x2=100, y2=40, order_index=1)

    baseline = reconstructor.process_frame(
        frame_index=1,
        blocks=[block],
        read_block_lines=lambda _b: [
            "[11:34] @ p1 ctasut ante 60",
            "[11:34] @ p2 ctasut axte 60",
            "[11:34] @ p3 ctasut manbiii 6naiing 250",
            "[11:34] @ p4 ctasut 6onbwoii 6naiing 500",
        ],
    )
    baseline_messages = list(baseline.get("reconstructed_messages") or [])
    assert baseline_messages[0] == "[11:34] @ p1 ctasut ante 60"
    assert baseline_messages[2:] == [
        "[11:34] @ p3 ctasut manbiii 6naiing 250",
        "[11:34] @ p4 ctasut 6onbwoii 6naiing 500",
    ]
    assert baseline_messages[1] in {
        "[11:34] @ p2 ctasut axte 60",
        "[11:34] @ p2 ctasut ante 60",
    }

    corrected = reconstructor.process_frame(
        frame_index=2,
        blocks=[block],
        read_block_lines=lambda _b: [
            "[11:34] @ p1 ctasut ante 60",
            "[11:34] @ p2 ctasut ante 60",
            "[11:34] @ p3 ctasut manbiii 6naiing 250",
            "[11:34] @ p4 ctasut 6onbwoii 6naiing 500",
        ],
    )
    assert list(corrected.get("new_messages") or []) == []
    messages = list(corrected.get("reconstructed_messages") or [])
    assert messages[0] == "[11:34] @ p1 ctasut ante 60"
    assert messages[2:] == [
        "[11:34] @ p3 ctasut manbiii 6naiing 250",
        "[11:34] @ p4 ctasut 6onbwoii 6naiing 500",
    ]
    assert messages[1] in {
        "[11:34] @ p2 ctasut axte 60",
        "[11:34] @ p2 ctasut ante 60",
    }


def test_forced_bet_token_normalization_repairs_common_ocr_typos() -> None:
    reconstructor = ChatBlockReconstructor(min_bottom_scan_blocks=1)
    block = ChatBlock(block_id="b1", x1=0, y1=0, x2=100, y2=40, order_index=1)

    result = reconstructor.process_frame(
        frame_index=1,
        blocks=[block],
        read_block_lines=lambda _b: [
            "[11:34] @ p1 crasut axte 60",
            "[11:34] @ p2 ctasut axte 60",
            "[11:34] @ p3 ctasut ante 60",
            "[11:34] @ p4 ctasut manbiii 6naiing 250",
            "[11:34] @ p5 ctasut 6onbwoii 6naiing 500",
        ],
    )
    messages = list(result.get("reconstructed_messages") or [])
    assert messages[:3] == [
        "[11:34] @ p1 crasut ante 60",
        "[11:34] @ p2 ctasut ante 60",
        "[11:34] @ p3 ctasut ante 60",
    ]


def test_forced_bet_token_normalization_repairs_remaining_early_ante_variants() -> None:
    reconstructor = ChatBlockReconstructor(min_bottom_scan_blocks=1)
    block = ChatBlock(block_id="b1", x1=0, y1=0, x2=100, y2=40, order_index=1)

    result = reconstructor.process_frame(
        frame_index=1,
        blocks=[block],
        read_block_lines=lambda _b: [
            "[11:34] @ p1 ctaeut ate 60 |",
            "[11:34] @ p2 ctasnt ante 60",
            "[11:34] @ p3 ctaent axte 60 |",
            "[11:34] @ p4 crasut aute 60",
        ],
    )
    assert list(result.get("reconstructed_messages") or []) == [
        "[11:34] @ p1 ctasut ante 60 |",
        "[11:34] @ p2 ctasut ante 60",
        "[11:34] @ p3 ctasut ante 60 |",
        "[11:34] @ p4 crasut ante 60",
    ]


def test_forced_bet_token_normalization_keeps_correct_ante_intact() -> None:
    reconstructor = ChatBlockReconstructor(min_bottom_scan_blocks=1)
    block = ChatBlock(block_id="b1", x1=0, y1=0, x2=100, y2=40, order_index=1)

    result = reconstructor.process_frame(
        frame_index=1,
        blocks=[block],
        read_block_lines=lambda _b: ["[11:34] @ p1 ctasut ante 60"],
    )
    assert list(result.get("reconstructed_messages") or []) == ["[11:34] @ p1 ctasut ante 60"]


def test_forced_bet_token_normalization_does_not_rewrite_after_blinds_context() -> None:
    reconstructor = ChatBlockReconstructor(min_bottom_scan_blocks=1)
    block = ChatBlock(block_id="b1", x1=0, y1=0, x2=100, y2=40, order_index=1)

    result = reconstructor.process_frame(
        frame_index=1,
        blocks=[block],
        read_block_lines=lambda _b: [
            "[11:34] @ p1 ctasut manbiii 6naiing 250",
            "[11:34] @ p2 ctaeut ate 60",
        ],
    )
    assert list(result.get("reconstructed_messages") or []) == [
        "[11:34] @ p1 ctasut manbiii 6naiing 250",
        "[11:34] @ p2 ctaeut ate 60",
    ]


def test_forced_bet_token_normalization_does_not_rewrite_unrelated_text() -> None:
    reconstructor = ChatBlockReconstructor(min_bottom_scan_blocks=1)
    block = ChatBlock(block_id="b1", x1=0, y1=0, x2=100, y2=40, order_index=1)

    result = reconstructor.process_frame(
        frame_index=1,
        blocks=[block],
        read_block_lines=lambda _b: [
            "[11:35] @ user late registration closes at 60",
            "[11:35] @ user status update",
        ],
    )
    assert list(result.get("reconstructed_messages") or []) == [
        "[11:35] @ user late registration closes at 60",
        "[11:35] @ user status update",
    ]


def _single_block_frame(
    reconstructor: ChatBlockReconstructor,
    frame_index: int,
    lines: list[str],
) -> dict[str, object]:
    block = ChatBlock(
        block_id="b1", x1=0, y1=0, x2=200, y2=80, order_index=1
    )
    return reconstructor.process_frame(
        frame_index=frame_index,
        blocks=[block],
        read_block_lines=lambda _block: list(lines),
    )


def test_same_fold_overlay_across_three_frames_is_one_logical_occurrence() -> None:
    reconstructor = ChatBlockReconstructor(min_bottom_scan_blocks=1)
    rows = [
        _single_block_frame(reconstructor, 1, ["[11:35] @ hero c6pacbisaet"]),
        _single_block_frame(reconstructor, 2, ["[11:35] @ hero cépacbigaer"]),
        _single_block_frame(reconstructor, 3, ["[11:35] @ hero c6pacbipaet"]),
    ]

    assert [len(list(row.get("new_messages") or [])) for row in rows] == [1, 0, 0]
    occurrence_ids = [
        list(row.get("reconstructed_message_occurrence_ids") or [])[0]
        for row in rows
    ]
    assert len(set(occurrence_ids)) == 1


def test_same_call_overlay_across_three_frames_is_one_logical_occurrence() -> None:
    reconstructor = ChatBlockReconstructor(min_bottom_scan_blocks=1)
    rows = [
        _single_block_frame(reconstructor, 1, ["[11:35] @ hero cOpacbiBaet"]),
        _single_block_frame(reconstructor, 2, ["[11:35] @ hero copacbipaet"]),
        _single_block_frame(reconstructor, 3, ["[11:35] @ hero cOpacbigaet"]),
    ]

    assert [len(list(row.get("new_messages") or [])) for row in rows] == [1, 0, 0]


def test_same_raise_overlay_across_three_frames_is_one_logical_occurrence() -> None:
    reconstructor = ChatBlockReconstructor(min_bottom_scan_blocks=1)
    rows = [
        _single_block_frame(reconstructor, 1, ["[11:35] @ hero nosbiwaer go 7 500"]),
        _single_block_frame(reconstructor, 2, ["[11:35] @ hero nosbiwaet po 7500"]),
        _single_block_frame(reconstructor, 3, ["[11:35] @ hero nospiwaer go 7 500"]),
    ]

    assert [len(list(row.get("new_messages") or [])) for row in rows] == [1, 0, 0]


def test_h3_visible_all_in_raise_ocr_drift_is_one_logical_occurrence() -> None:
    reconstructor = ChatBlockReconstructor(min_bottom_scan_blocks=1)
    lines = [
        "[23:07] M linkinil nosbiwaert ao 79 592 u uaerT | Ba-6aHK",
        "[23:07] @ linkinil nostiwaet po 79 592 vu upet Ba-6aHK |",
        "[23:07] @ linkinil nopbiwaet go 79 592 u uget Ba-6aHK",
        "[23:07] @ linkinil noppiwaet go 79 592 unger Ba-6aHK",
        "[23:07] @ linkinil noebwaer go 79 592 u uger Ba-6aHK",
    ]
    rows = [
        _single_block_frame(reconstructor, frame, [line])
        for frame, line in zip((2280, 2420, 2460, 2520, 2540), lines)
    ]

    assert [len(list(row.get("new_messages") or [])) for row in rows] == [1, 0, 0, 0, 0]
    occurrence_ids = [
        list(row.get("reconstructed_message_occurrence_ids") or [])[0]
        for row in rows
    ]
    assert len(set(occurrence_ids)) == 1
    assert [
        list(row.get("reconstructed_message_occurrence_first_frame_indices") or [])[0]
        for row in rows
    ] == [2280, 2280, 2280, 2280, 2280]


def test_late_semantic_upgrade_keeps_original_occurrence_frame() -> None:
    reconstructor = ChatBlockReconstructor(min_bottom_scan_blocks=1)
    weak = _single_block_frame(
        reconstructor,
        2280,
        ["[23:07] @ easybro nosbiwaer no S OOO"],
    )
    upgraded = _single_block_frame(
        reconstructor,
        2420,
        ["[23:07] @ easybro nosbiwaer no 7 500"],
    )

    assert len(list(weak.get("new_messages") or [])) == 1
    assert list(upgraded.get("new_messages") or []) == [
        "[23:07] @ easybro nosbiwaer no 7 500"
    ]
    assert list(weak.get("new_message_occurrence_ids") or []) == list(
        upgraded.get("new_message_occurrence_ids") or []
    )
    assert list(
        upgraded.get("new_message_occurrence_first_frame_indices") or []
    ) == [2280]


def test_same_actor_and_amount_after_visual_absence_is_distinct_occurrence() -> None:
    reconstructor = ChatBlockReconstructor(min_bottom_scan_blocks=1)
    first = _single_block_frame(
        reconstructor, 100, ["[23:07] @ hero nosbiwaer go 7 500"]
    )
    _single_block_frame(reconstructor, 120, [])
    second = _single_block_frame(
        reconstructor, 140, ["[23:07] @ hero nosbiwaer go 7 500"]
    )

    assert list(first.get("new_message_occurrence_ids") or []) != list(
        second.get("new_message_occurrence_ids") or []
    )
    assert list(first.get("new_message_occurrence_first_frame_indices") or []) == [100]
    assert list(second.get("new_message_occurrence_first_frame_indices") or []) == [140]


def test_visible_payout_and_return_rows_each_emit_once() -> None:
    reconstructor = ChatBlockReconstructor(min_bottom_scan_blocks=1)
    first = _single_block_frame(
        reconstructor,
        1,
        [
            "[23:08] @ ibra05ru nonyyaet o6patHo' HeypaBHeHHyto CTaBKy 2 500",
            "[23:08] Mibra05ru spinrppisaet 18350 u3 rnaBHoro banka",
        ],
    )
    drifted = _single_block_frame(
        reconstructor,
        2,
        [
            "[23:08] @ ibraO5ru nonyuaet o6patHo HeypaBHeHHyt0 CTaBKy 2500",
            "[23:08] @ ibraO5ru sbinrppipaet 18 350 u3 rnaBHoro banka",
        ],
    )

    assert len(list(first.get("new_messages") or [])) == 2
    assert list(drifted.get("new_messages") or []) == []
    assert len(set(first.get("reconstructed_message_occurrence_ids") or [])) == 2


def test_split_pot_rows_are_distinct_payout_occurrences() -> None:
    reconstructor = ChatBlockReconstructor(min_bottom_scan_blocks=1)
    result = _single_block_frame(
        reconstructor,
        1,
        [
            "[23:07] @ easybro sbinrppisaet 189919 u3 rnaBHoro banka",
            "[23:07] @ easybro sbinrppisaet 35838 u3 6aHka #1",
        ],
    )

    assert len(list(result.get("new_messages") or [])) == 2
    assert len(set(result.get("new_message_occurrence_ids") or [])) == 2


def test_overlay_disappearance_then_reappearance_is_a_new_occurrence() -> None:
    reconstructor = ChatBlockReconstructor(min_bottom_scan_blocks=1)
    first = _single_block_frame(reconstructor, 1, ["[11:35] @ hero c6pacbisaet"])
    absent = _single_block_frame(reconstructor, 2, [])
    second = _single_block_frame(reconstructor, 3, ["[11:35] @ hero c6pacbisaet"])

    assert len(list(first.get("new_messages") or [])) == 1
    assert list(absent.get("new_messages") or []) == []
    assert len(list(second.get("new_messages") or [])) == 1
    assert list(first.get("new_message_occurrence_ids") or []) != list(
        second.get("new_message_occurrence_ids") or []
    )


def test_legal_returned_action_sequence_is_preserved() -> None:
    reconstructor = ChatBlockReconstructor(min_bottom_scan_blocks=1)
    _single_block_frame(
        reconstructor,
        1,
        [
            "[11:35] @ actor_a nosbiwaer go 5 000",
            "[11:35] @ actor_b nosbiwaer go 7 500",
        ],
    )
    returned_call = _single_block_frame(
        reconstructor,
        2,
        [
            "[11:35] @ actor_a nosbiwaet po 5 000",
            "[11:35] @ actor_b nosbiwaer go 7 500",
            "[11:35] @ actor_a cOpacbiBaet",
        ],
    )
    returned_raise = _single_block_frame(
        reconstructor,
        3,
        [
            "[11:35] @ actor_a nosbiwaet po 5 000",
            "[11:35] @ actor_b nosbiwaer go 7 500",
            "[11:35] @ actor_a cOpacbiBaet",
            "[11:35] @ actor_b nosbiwaer go 10 000",
            "[11:35] @ actor_a nosbiwaer go 15 000",
        ],
    )

    assert list(returned_call.get("new_messages") or []) == [
        "[11:35] @ actor_a cOpacbiBaet"
    ]
    assert list(returned_raise.get("new_messages") or []) == [
        "[11:35] @ actor_b nosbiwaer go 10 000",
        "[11:35] @ actor_a nosbiwaer go 15 000",
    ]


def test_different_actors_with_same_action_are_distinct_occurrences() -> None:
    reconstructor = ChatBlockReconstructor(min_bottom_scan_blocks=1)
    _single_block_frame(reconstructor, 1, ["[11:35] @ actor_a c6pacbisaet"])
    second = _single_block_frame(
        reconstructor,
        2,
        [
            "[11:35] @ actor_a c6pacbigaer",
            "[11:35] @ actor_b c6pacbisaet",
        ],
    )

    assert list(second.get("new_messages") or []) == [
        "[11:35] @ actor_b c6pacbisaet"
    ]


def test_fold_to_call_ocr_confusion_reuses_visible_occurrence() -> None:
    reconstructor = ChatBlockReconstructor(min_bottom_scan_blocks=1)
    _single_block_frame(reconstructor, 1, ["[11:35] @ easybro c6pacbisaet"])
    confused = _single_block_frame(
        reconstructor, 2, ["[11:35] @easybro cOpacbiBaet"]
    )

    assert list(confused.get("new_messages") or []) == []
    assert int(confused.get("stale_overlay_suppressed_count") or 0) == 1
    assert list(confused.get("occurrence_diagnostics") or [])[0]["code"] == (
        "ACTION_STALE_OVERLAY_SUPPRESSED"
    )


def test_actor_digit_letter_ocr_drift_reuses_visible_occurrence() -> None:
    reconstructor = ChatBlockReconstructor(min_bottom_scan_blocks=1)
    _single_block_frame(reconstructor, 1, ["[11:35] @ ibra05ru c6pacbisaet"])
    drifted = _single_block_frame(
        reconstructor, 2, ["[11:35] @ ibra0Sru c6pacbigaet"]
    )

    assert list(drifted.get("new_messages") or []) == []


def test_actor_strong_internal_ocr_match_keeps_fold_call_in_one_occurrence() -> None:
    reconstructor = ChatBlockReconstructor(min_bottom_scan_blocks=1)
    _single_block_frame(reconstructor, 1, ["[11:35] @ gosumax c6pacbisaet"])
    confused = _single_block_frame(
        reconstructor, 2, ["[11:35] @ qosumax cOpacbigaet"]
    )

    assert list(confused.get("new_messages") or []) == []
    assert int(confused.get("stale_overlay_suppressed_count") or 0) == 1


def test_weak_persistent_action_gets_one_later_recognition_upgrade() -> None:
    reconstructor = ChatBlockReconstructor(min_bottom_scan_blocks=1)
    weak = _single_block_frame(
        reconstructor, 1, ["[11:35] @ gosumax craemt 10 258"]
    )
    clear = _single_block_frame(
        reconstructor, 2, ["[11:35] @ qosumax crasut 10 258"]
    )
    weak_again = _single_block_frame(
        reconstructor, 3, ["[11:35] @ gosumax craemt 10 258"]
    )
    clear_again = _single_block_frame(
        reconstructor, 4, ["[11:35] @ gosumax craeut 10 258"]
    )

    assert list(weak.get("new_messages") or []) == [
        "[11:35] @ gosumax craemt 10 258"
    ]
    assert list(clear.get("new_messages") or []) == [
        "[11:35] @ qosumax crasut 10 258"
    ]
    assert int(clear.get("occurrence_recognition_upgrade_count") or 0) == 1
    assert list(weak_again.get("new_messages") or []) == []
    assert list(clear_again.get("new_messages") or []) == []


def test_h2_observed_hand_boundary_makes_all_forced_rows_new_occurrences() -> None:
    reconstructor = ChatBlockReconstructor(min_bottom_scan_blocks=1)
    _single_block_frame(
        reconstructor,
        540,
        [
            "[23:05] @ easybro ctasut ante 300",
            "[23:05] @ ibra05ru ctasut big blind 2 500",
        ],
    )
    h2_rows = [
        "[23:05] @ Haunnaetca Hopaa pyka #2836677885",
        "[23:05] @ damir6635 crasnt ante 300",
        "[23:05] @ veteran51 ctasut ante 300",
        "[23:05] @ gosumax crasmt ante 300",
        "[23:05] @ ibra05ru ctasut ante 300",
        "[23:05] @ linkinil ctasut ante 300",
        "[23:05] @ bsstxt ctasut ante 300",
        "[23:05] @ zwing79 ctasut ante 300",
        "[23:05] @ easybro ctasut ante 300",
        "[23:05] @ ibra05ru ctasut small blind 1 250",
        "[23:05] @ linkinil ctasut big blind 2 500",
    ]

    h2 = _single_block_frame(reconstructor, 560, h2_rows)

    assert list(h2.get("new_messages") or []) == h2_rows
    assert len(set(h2.get("new_message_occurrence_ids") or [])) == len(h2_rows)


def test_same_visible_hand_marker_ocr_drift_does_not_create_new_hand_occurrence() -> None:
    reconstructor = ChatBlockReconstructor(min_bottom_scan_blocks=1)
    first = _single_block_frame(
        reconstructor,
        560,
        ["[23:05] @ Haunnaetca Hopaa pyka #2836677885"],
    )
    drifted = _single_block_frame(
        reconstructor,
        780,
        ["[23:05] @ Haynnaetca Hopan pyka #2836677885"],
    )

    assert len(list(first.get("new_messages") or [])) == 1
    assert list(drifted.get("new_messages") or []) == []
    assert list(first.get("reconstructed_message_occurrence_ids") or []) == list(
        drifted.get("reconstructed_message_occurrence_ids") or []
    )


def test_new_street_and_different_amount_preserve_real_later_actions() -> None:
    reconstructor = ChatBlockReconstructor(min_bottom_scan_blocks=1)
    _single_block_frame(
        reconstructor,
        1340,
        [
            "[23:06] @ Pasaaetca Onon [2h Jd 4c]",
            "[23:06] @ linkinil genaet yex",
            "[23:06] @ gosumax crasut 10 258",
        ],
    )
    turn_rows = [
        "[23:06] @ Pasaaetca Tepu [9h]",
        "[23:06] @ linkinil genaet yex",
        "[23:06] @ qosumax crasut29192uuoeT Ba-6aHK",
    ]

    turn = _single_block_frame(reconstructor, 1460, turn_rows)

    assert list(turn.get("new_messages") or []) == turn_rows
    assert ChatBlockReconstructor._action_occurrence_anchor(turn_rows[-1])[-1] == 29_192

