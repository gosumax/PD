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

