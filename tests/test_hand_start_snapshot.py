from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import threading
import time
import types

import cv2
import numpy as np
import pytest
from pydantic import ValidationError

from app.models.frame_record import FrameResult, ParserMeta, SeatInfo
from app.pipeline.hand_start_snapshot import (
    BoundaryProviderResult,
    BoundaryVerdict,
    ConditionalBoundaryArbitrator,
    FieldConfidence,
    HandStartSnapshotManager,
    HandStartSnapshotRequest,
    HandStartSnapshotSettings,
    HandStartVisionResponse,
    HandBoundaryRequest,
    HandBoundaryVisionResponse,
    OpenAIHandStartSnapshotProvider,
    ProviderResult,
    SeatSnapshot,
    SnapshotCache,
    SnapshotMode,
    reconcile_snapshot,
)
from app.roi.roi_registry import load_roi_template


def seat(
    seat_id: int,
    *,
    nick: str | None = None,
    stack: int | None = None,
    confidence: FieldConfidence = FieldConfidence.HIGH,
) -> SeatSnapshot:
    return SeatSnapshot(
        seat_id=seat_id,
        occupied=bool(nick or stack is not None),
        nickname=nick,
        nickname_confidence=confidence,
        stack_text=str(stack) if stack is not None else None,
        stack_value=stack,
        stack_confidence=confidence,
        nickname_visible=nick is not None,
        stack_visible=stack is not None,
    )


def response(*, nick: str = "ApiNick", stack: int = 1234, confidence: FieldConfidence = FieldConfidence.HIGH) -> HandStartVisionResponse:
    return HandStartVisionResponse(
        seats=tuple(
            seat(i, nick=(nick if i == 1 else None), stack=(stack if i == 1 else None), confidence=confidence)
            for i in range(1, 9)
        )
    )


class FakeProvider:
    provider_name = "fake-gemini"
    model = "fake-model"

    def __init__(self, result: HandStartVisionResponse | None = None, *, fail: bool = False, delay: float = 0.0) -> None:
        self.result = result or response()
        self.fail = fail
        self.delay = delay
        self.calls = 0
        self._lock = threading.Lock()

    def available(self) -> tuple[bool, str | None]:
        return True, None

    def acquire(self, request: HandStartSnapshotRequest) -> ProviderResult:
        with self._lock:
            self.calls += 1
        if self.delay:
            time.sleep(self.delay)
        if self.fail:
            raise RuntimeError("provider secret detail must not persist")
        assert request.mosaic_bgr.shape[0] > 100
        return ProviderResult(
            response=self.result,
            input_tokens=100,
            output_tokens=25,
            latency_sec=0.02,
            raw_usage={"prompt_token_count": 100, "candidates_token_count": 25},
        )


class UnavailableProvider(FakeProvider):
    def available(self) -> tuple[bool, str | None]:
        return False, "GEMINI_API_KEY_MISSING"


@pytest.fixture
def source_frame(tmp_path: Path) -> FrameResult:
    path = tmp_path / "frame.png"
    assert cv2.imwrite(str(path), np.full((697, 1357, 3), 80, dtype=np.uint8))
    return FrameResult(
        parser_meta=ParserMeta(image_path=str(path), frame_index=100),
        seats=[
            SeatInfo(
                seat_no=i,
                nick=("LocalNick" if i == 1 else None),
                nick_raw=("LocalNick" if i == 1 else None),
                stack_chips=(1000 if i == 1 else None),
                stack_chips_raw=("1000" if i == 1 else None),
                seat_active=(i == 1),
                confidence_score=(0.9 if i == 1 else 0.0),
            )
            for i in range(1, 9)
        ],
    )


def epoch(epoch_id: str, start: int = 100, *, partial: bool = False) -> dict:
    return {
        "epoch_id": epoch_id,
        "start_boundary": {"absolute_frame_index": start, "partial": partial},
    }


def settings(tmp_path: Path, mode: SnapshotMode = SnapshotMode.SHADOW) -> HandStartSnapshotSettings:
    return HandStartSnapshotSettings(
        mode=mode,
        cache_dir=tmp_path / "cache",
        input_cost_per_1m=1.0,
        output_cost_per_1m=2.0,
    )


def run_manager(tmp_path: Path, provider: FakeProvider, source_frame: FrameResult, epochs: list[dict], *, mode: SnapshotMode = SnapshotMode.SHADOW):
    manager = HandStartSnapshotManager(settings(tmp_path, mode), provider)
    report = manager.process(
        epochs=epochs,
        frames=[source_frame],
        source_id="source-a",
        table_id="table-a",
        fps=25.0,
        roi_template=load_roi_template("roi-template-v2.json"),
    )
    return manager, report


def test_off_mode_makes_zero_provider_calls(tmp_path: Path, source_frame: FrameResult) -> None:
    provider = FakeProvider()
    manager = HandStartSnapshotManager(settings(tmp_path, SnapshotMode.OFF), provider)
    report = manager.process(
        epochs=[epoch("one")], frames=[source_frame], source_id="s", table_id="t",
        fps=25.0, roi_template=load_roi_template("roi-template-v2.json"),
    )
    assert provider.calls == 0
    assert report["mode"] == "off"


def test_one_call_per_non_partial_epoch_and_second_epoch(tmp_path: Path, source_frame: FrameResult) -> None:
    provider = FakeProvider()
    _, report = run_manager(
        tmp_path,
        provider,
        source_frame,
        [epoch("prefix", partial=True), epoch("one"), epoch("two")],
    )
    assert provider.calls == 2
    assert report["stats"]["eligible_epochs"] == 2
    assert report["stats"]["new_api_requests"] == 2


def test_persistent_cache_prevents_second_billable_call(tmp_path: Path, source_frame: FrameResult) -> None:
    first = FakeProvider()
    run_manager(tmp_path, first, source_frame, [epoch("one")])
    second = FakeProvider()
    _, report = run_manager(tmp_path, second, source_frame, [epoch("one")])
    assert first.calls == 1
    assert second.calls == 0
    assert report["stats"]["cached_snapshots"] == 1
    assert report["stats"]["new_api_requests"] == 0


def test_shadow_cached_snapshot_cuts_over_without_new_request(tmp_path: Path, source_frame: FrameResult) -> None:
    first = FakeProvider()
    run_manager(tmp_path, first, source_frame, [epoch("one")], mode=SnapshotMode.SHADOW)
    assert first.calls == 1

    second = FakeProvider()
    manager, report = run_manager(
        tmp_path, second, source_frame, [epoch("one")], mode=SnapshotMode.PREFER_API
    )
    assert second.calls == 0
    assert report["stats"]["cached_snapshots"] == 1
    effective = manager.results["one"]["comparison"][0]["effective"]
    assert effective["nickname"] == "ApiNick"
    assert effective["nickname_source"] == "GEMINI_HIGH_CONFIDENCE"


def test_provider_and_model_have_distinct_cache_identity(tmp_path: Path, source_frame: FrameResult) -> None:
    gemini = FakeProvider()
    gemini.provider_name = "gemini"
    gemini.model = "gemini-model"
    run_manager(tmp_path, gemini, source_frame, [epoch("one")])
    openai = FakeProvider()
    openai.provider_name = "openai"
    openai.model = "gpt-5.6-luna"
    run_manager(tmp_path, openai, source_frame, [epoch("one")])
    terra = FakeProvider()
    terra.provider_name = "openai"
    terra.model = "gpt-5.6-terra"
    run_manager(tmp_path, terra, source_frame, [epoch("one")])
    assert gemini.calls == openai.calls == terra.calls == 1
    assert len(list((tmp_path / "cache").glob("*.json"))) == 3


def test_three_evidence_frames_still_make_one_request(tmp_path: Path, source_frame: FrameResult) -> None:
    frames = []
    for offset in (0, 15, 30):
        row = source_frame.model_copy(deep=True)
        row.parser_meta.frame_index = 100 + offset
        frames.append(row)
    provider = FakeProvider()
    manager = HandStartSnapshotManager(settings(tmp_path), provider)
    report = manager.process(
        epochs=[epoch("one")], frames=frames, source_id="s", table_id="t",
        fps=25.0, roi_template=load_roi_template("roi-template-v2.json"),
    )
    assert provider.calls == 1
    assert len(report["epochs"][0]["evidence_frames"]) == 3


def test_duplicate_epoch_in_same_internal_replay_acquires_once(tmp_path: Path, source_frame: FrameResult) -> None:
    provider = FakeProvider()
    _, report = run_manager(
        tmp_path, provider, source_frame, [epoch("one"), epoch("one"), epoch("one")]
    )
    assert provider.calls == 1
    assert report["stats"]["eligible_epochs"] == 1
    assert report["stats"]["new_api_requests"] == 1


def test_failed_request_is_not_retried_and_falls_back(tmp_path: Path, source_frame: FrameResult) -> None:
    failing = FakeProvider(fail=True)
    _, first_report = run_manager(tmp_path, failing, source_frame, [epoch("one")])
    replacement = FakeProvider()
    _, second_report = run_manager(tmp_path, replacement, source_frame, [epoch("one")])
    assert failing.calls == 1
    assert replacement.calls == 0
    assert first_report["epochs"][0]["status"] == "failed"
    assert second_report["epochs"][0]["cache_hit"] is True
    cache_text = next((tmp_path / "cache").glob("*.json")).read_text(encoding="utf-8")
    assert "provider secret detail" not in cache_text


def test_missing_key_semantics_do_not_claim_or_call(tmp_path: Path, source_frame: FrameResult) -> None:
    provider = UnavailableProvider()
    _, report = run_manager(tmp_path, provider, source_frame, [epoch("one")])
    assert provider.calls == 0
    assert report["epochs"][0]["reason"] == "GEMINI_API_KEY_MISSING"
    assert not (tmp_path / "cache").exists()


def test_concurrent_duplicate_acquisition_claims_once(tmp_path: Path, source_frame: FrameResult) -> None:
    provider = FakeProvider(delay=0.15)

    def invoke() -> dict:
        return run_manager(tmp_path, provider, source_frame, [epoch("one")])[1]

    with ThreadPoolExecutor(max_workers=2) as pool:
        reports = list(pool.map(lambda _: invoke(), range(2)))
    assert provider.calls == 1
    assert sum(row["stats"]["new_api_requests"] for row in reports) == 1


def test_prefer_api_high_confidence_and_low_confidence_fallback(tmp_path: Path, source_frame: FrameResult) -> None:
    high_provider = FakeProvider(response(confidence=FieldConfidence.HIGH))
    manager, _ = run_manager(tmp_path, high_provider, source_frame, [epoch("one")], mode=SnapshotMode.PREFER_API)
    manager.apply_preferred_values([source_frame], [epoch("one")])
    assert source_frame.seats[0].nick == "ApiNick"
    assert source_frame.seats[0].stack_chips == 1234

    low_frame = source_frame.model_copy(deep=True)
    low_frame.seats[0].nick = "LocalNick"
    low_frame.seats[0].stack_chips = 1000
    low_provider = FakeProvider(response(confidence=FieldConfidence.LOW))
    low_manager, _ = run_manager(tmp_path / "low", low_provider, low_frame, [epoch("one")], mode=SnapshotMode.PREFER_API)
    low_manager.apply_preferred_values([low_frame], [epoch("one")])
    assert low_frame.seats[0].nick == "LocalNick"
    assert low_frame.seats[0].stack_chips == 1000


def test_shadow_reconciliation_preserves_raw_mismatch() -> None:
    local = tuple(seat(i, nick=("Exact0" if i == 1 else None)) for i in range(1, 9))
    api = tuple(seat(i, nick=("ExactO" if i == 1 else None)) for i in range(1, 9))
    rows = reconcile_snapshot(local, api, mode=SnapshotMode.SHADOW)
    assert rows[0]["classification"] == "API_LOCAL_NICK_MISMATCH"
    assert rows[0]["local"]["nickname"] == "Exact0"
    assert rows[0]["api"]["nickname"] == "ExactO"
    assert rows[0]["effective"]["nickname"] == "Exact0"


def test_high_confidence_unoccupied_api_seat_cannot_override_local() -> None:
    local = tuple(seat(i, nick=("Local" if i == 1 else None)) for i in range(1, 9))
    api_rows = list(tuple(seat(i, nick=("Api" if i == 1 else None)) for i in range(1, 9)))
    api_rows[0] = api_rows[0].model_copy(update={"occupied": False})
    rows = reconcile_snapshot(local, tuple(api_rows), mode=SnapshotMode.PREFER_API)
    assert rows[0]["effective"]["nickname"] == "Local"
    assert rows[0]["effective"]["nickname_source"] == "LOCAL_API_LOW_CONFIDENCE"


def test_conditional_api_can_clear_stale_local_occupant() -> None:
    local = tuple(seat(i, nick=("StalePlayer" if i == 1 else None), stack=(1000 if i == 1 else None)) for i in range(1, 9))
    api_rows = list(tuple(seat(i) for i in range(1, 9)))
    api_rows[0] = api_rows[0].model_copy(update={"occupied": False})
    rows = reconcile_snapshot(local, tuple(api_rows), mode=SnapshotMode.CONDITIONAL_API)
    assert rows[0]["effective"]["occupied"] is False
    assert rows[0]["effective"]["nickname"] is None
    assert rows[0]["effective"]["api_changed_production"] is True


def test_conditional_api_preserves_stable_local_nick_against_transient_mutation() -> None:
    local = tuple(seat(i, nick=("kaptblrabho" if i == 1 else None), stack=(12000 if i == 1 else None)) for i in range(1, 9))
    api = tuple(seat(i, nick=("kaptblrabbho" if i == 1 else None), stack=(12000 if i == 1 else None)) for i in range(1, 9))
    rows = reconcile_snapshot(
        local,
        api,
        mode=SnapshotMode.CONDITIONAL_API,
        local_history=(local, local, local),
    )
    assert rows[0]["effective"]["nickname"] == "kaptblrabho"


def test_conditional_epoch_values_do_not_promote_matching_midhand_stack(tmp_path: Path) -> None:
    manager = HandStartSnapshotManager(
        settings(tmp_path, SnapshotMode.CONDITIONAL_API), FakeProvider()
    )
    manager.results["one"] = {
        "status": "success",
        "comparison": [{
            "seat_id": 5,
            "effective": {
                "nickname": "gosumax",
                "nickname_source": "OPENAI_HIGH_CONFIDENCE",
                "stack_value": 68058,
                "stack_source": "OPENAI_HIGH_CONFIDENCE",
                "nickname_changed_production": True,
                "stack_changed_production": False,
                "api_changed_production": True,
            },
        }],
    }
    values = manager.epoch_production_values()["one"]
    assert values["roster"] == {5: "gosumax"}
    assert values["initial_stacks"] == {}


def test_conditional_epoch_values_promote_matching_authoritative_hand_start_stack(
    tmp_path: Path,
) -> None:
    manager = HandStartSnapshotManager(
        settings(tmp_path, SnapshotMode.CONDITIONAL_API), FakeProvider()
    )
    manager.results["one"] = {
        "status": "success",
        "source_frame_index": 100,
        "evidence_frames": [100, 101, 102],
        "comparison": [{
            "seat_id": 5,
            "api": {"stack_confidence": "high"},
            "effective": {
                "nickname": "gosumax",
                "nickname_source": "OPENAI_HIGH_CONFIDENCE",
                "stack_value": 68058,
                "stack_source": "OPENAI_HIGH_CONFIDENCE",
                "stack_visible": True,
                "nickname_changed_production": False,
                "stack_changed_production": False,
                "api_changed_production": False,
            },
        }],
    }

    values = manager.epoch_production_values()["one"]

    assert values["initial_stacks"] == {5: 68058}
    assert values["stack_baseline"]["seats"][5] == {
        "seat_id": 5,
        "nickname": "gosumax",
        "baseline_value": 68058,
        "observed_visual_stack": 68058,
        "baseline_source": "current_epoch_hand_start_snapshot",
        "baseline_source_frame": 100,
        "baseline_confirmation_frame": 102,
        "baseline_source_epoch": "one",
        "observation_semantics": "current_epoch_visual_stack",
        "carry_from_previous_hand": False,
        "forced_bets_already_reflected": None,
        "stack_changed_production": False,
        "confidence": "high",
    }


def test_conditional_epoch_values_propagate_validated_empty_seat(tmp_path: Path) -> None:
    manager = HandStartSnapshotManager(
        settings(tmp_path, SnapshotMode.CONDITIONAL_API), FakeProvider()
    )
    manager.results["one"] = {
        "status": "success",
        "comparison": [{
            "seat_id": 4,
            "effective": {
                "occupied": False,
                "occupancy_changed_production": True,
                "api_changed_production": True,
            },
        }],
    }
    assert manager.epoch_production_values()["one"]["empty_seats"] == [4]


def test_conditional_mode_skips_confident_complete_epoch(tmp_path: Path, source_frame: FrameResult) -> None:
    for row in source_frame.seats:
        row.seat_active = False
        row.nick = None
        row.stack_chips = None
        row.confidence_score = 0.9
    source_frame.seats[0].seat_active = True
    source_frame.seats[0].nick = "Stable"
    source_frame.seats[0].stack_chips = 5000
    provider = FakeProvider()
    manager = HandStartSnapshotManager(settings(tmp_path, SnapshotMode.CONDITIONAL_API), provider)
    report = manager.process(
        epochs=[epoch("one")], frames=[source_frame], source_id="s", table_id="t",
        fps=25.0, roi_template=load_roi_template("roi-template-v2.json"),
    )
    assert provider.calls == 0
    assert report["epochs"][0]["status"] == "not_requested"


def test_boundary_arbitration_merges_only_high_confidence_continuation(tmp_path: Path, source_frame: FrameResult) -> None:
    class BoundaryProvider(FakeProvider):
        def acquire_boundary(self, request: HandBoundaryRequest) -> BoundaryProviderResult:
            self.calls += 1
            return BoundaryProviderResult(
                response=HandBoundaryVisionResponse(
                    verdict=BoundaryVerdict.CONTINUATION_OR_REPLAY,
                    confidence=FieldConfidence.HIGH,
                    evidence=("same table state",),
                ),
                input_tokens=10,
                output_tokens=5,
                total_tokens=15,
            )

    frames = []
    for frame_index in (80, 100, 120):
        row = source_frame.model_copy(deep=True)
        row.parser_meta.frame_index = frame_index
        frames.append(row)
    epochs = [
        {"epoch_id": "a", "start_boundary": {"absolute_frame_index": 0, "partial": True}, "occurrence_refs": ["x"]},
        {
            "epoch_id": "b",
            "start_boundary": {"absolute_frame_index": 100, "partial": False},
            "start_evidence": [{"reason": "forced_bet_cycle"}],
            "end_boundary": {"absolute_frame_index": 200},
            "status": "closed",
            "occurrence_refs": ["y"],
        },
    ]
    blind_log = [
        {"timestamp_frame": 80, "decision_class": "HOLD_AMBIGUOUS", "candidate_signature": {"sb_amount": 50, "bb_amount": 100}},
        {"timestamp_frame": 100, "decision_class": "NEW", "candidate_signature": {"sb_amount": 50, "bb_amount": 100}},
    ]
    provider = BoundaryProvider()
    merged, audit = ConditionalBoundaryArbitrator(
        settings(tmp_path, SnapshotMode.CONDITIONAL_API), provider
    ).process(
        epochs=epochs, frames=frames, blind_log=blind_log,
        source_id="s", table_id="t", fps=20.0,
    )
    assert len(merged) == 1
    assert merged[0]["occurrence_refs"] == ["x", "y"]
    assert audit["calls"][0]["api_changed_production"] is True


def test_invalid_structured_response_is_rejected() -> None:
    with pytest.raises(ValidationError):
        HandStartVisionResponse(seats=(seat(1),))


def test_budget_guard_stops_before_provider_call(tmp_path: Path, source_frame: FrameResult) -> None:
    cfg = settings(tmp_path)
    cfg.max_budget_usd = 0.0005
    cfg.request_reserve_usd = 0.001
    provider = FakeProvider()
    manager = HandStartSnapshotManager(cfg, provider)
    report = manager.process(
        epochs=[epoch("one")], frames=[source_frame], source_id="s", table_id="t",
        fps=25.0, roi_template=load_roi_template("roi-template-v2.json"),
    )
    assert provider.calls == 0
    assert report["epochs"][0]["reason"] == "API_BUDGET_EXHAUSTED"


def test_openai_provider_uses_one_responses_parse_with_original_detail(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict = {}

    class Usage:
        def model_dump(self, mode: str) -> dict:
            return {
                "input_tokens": 120,
                "input_tokens_details": {"cached_tokens": 20},
                "output_tokens": 30,
                "total_tokens": 150,
            }

    class Responses:
        def parse(self, **kwargs):
            captured.update(kwargs)
            return types.SimpleNamespace(output_parsed=response(), usage=Usage())

    class Client:
        def __init__(self, **kwargs):
            captured["client"] = kwargs
            self.responses = Responses()

    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=Client))
    provider = OpenAIHandStartSnapshotProvider(
        model="gpt-5.6-luna",
        api_key="test-key",
        base_url="https://gateway.example:8443/v1/",
    )
    result = provider.acquire(HandStartSnapshotRequest(
        epoch_id="one",
        mosaic_bgr=np.full((100, 100, 3), 1, dtype=np.uint8),
        evidence_frame_indices=(100, 115, 130),
    ))
    assert captured["model"] == "gpt-5.6-luna"
    assert captured["reasoning"] == {"effort": "minimal"}
    assert captured["client"]["max_retries"] == 0
    assert captured["client"]["base_url"] == "https://gateway.example:8443/v1"
    image = captured["input"][1]["content"][1]
    assert image["type"] == "input_image"
    assert image["detail"] == "original"
    assert captured["text_format"] is HandStartVisionResponse
    assert result.cached_input_tokens == 20
    assert result.total_tokens == 150


def test_openai_provider_passes_base_url_and_exposes_safe_endpoint_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict = {}

    class Client:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=Client))
    provider = OpenAIHandStartSnapshotProvider(
        model="gpt-5.6-luna",
        api_key="secret-value",
        base_url="https://gateway.example:8443/v1/",
    )
    # Construction happens during acquire; the stable identity is available before spending.
    assert provider.endpoint_identity == "https://gateway.example:8443/v1"
    assert "secret-value" not in provider.endpoint_identity


def test_snapshot_cache_identity_separates_remote_endpoints() -> None:
    common = dict(source_id="source", table_id="table", epoch_id="epoch", provider="openai", model="model")
    official_hash, official = SnapshotCache.identity(
        **common, endpoint_identity="https://api.openai.com/v1"
    )
    gateway_hash, gateway = SnapshotCache.identity(
        **common, endpoint_identity="https://gateway.example/v1"
    )
    assert official_hash != gateway_hash
    assert official["endpoint_identity"] != gateway["endpoint_identity"]


def test_openai_missing_key_is_safe(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    provider = OpenAIHandStartSnapshotProvider(model="gpt-5.6-luna")
    assert provider.available() == (False, "OPENAI_API_KEY_MISSING")


def test_first_hand_fresh_snapshot_is_terminal_and_projects_all_accepted_seeds(
    tmp_path: Path, source_frame: FrameResult
) -> None:
    provider = FakeProvider(response(nick="LocalNick", stack=1000))
    manager, report = run_manager(
        tmp_path, provider, source_frame, [epoch("h1")], mode=SnapshotMode.PREFER_API
    )
    manager.set_first_hand_identity(hand_number="9001", frame_index=90)
    initialization = manager.first_hand_initialization()
    values = manager.epoch_production_values()["h1"]

    assert provider.calls == 1
    assert report["epochs"][0]["cache_hit"] is False
    assert initialization["terminal_before_assembly"] is True
    assert initialization["snapshot_source"] == "api"
    assert [row["event"] for row in initialization["timeline"]] == [
        "FIRST_HAND_IDENTITY_STABLE",
        "START_SNAPSHOT_REQUESTED",
        "START_SNAPSHOT_API_CALL",
        "START_SNAPSHOT_ACCEPTED",
        "START_ROSTER_ESTABLISHED",
        "START_STACKS_ESTABLISHED",
    ]
    # An accepted, unchanged H1 value is still the authoritative math seed.
    assert values["roster"][1] == "LocalNick"
    assert values["initial_stacks"][1] == 1000


def test_first_hand_cache_hit_is_terminal_before_seed_projection(
    tmp_path: Path, source_frame: FrameResult
) -> None:
    run_manager(
        tmp_path,
        FakeProvider(response(nick="LocalNick", stack=1000)),
        source_frame,
        [epoch("h1")],
        mode=SnapshotMode.PREFER_API,
    )
    provider = FakeProvider()
    manager, _ = run_manager(
        tmp_path, provider, source_frame, [epoch("h1")], mode=SnapshotMode.PREFER_API
    )
    initialization = manager.first_hand_initialization()

    assert provider.calls == 0
    assert initialization["snapshot_source"] == "cache"
    assert initialization["terminal_before_assembly"] is True
    assert initialization["timeline"][2]["event"] == "START_SNAPSHOT_CACHE_HIT"


def test_first_hand_delayed_provider_blocks_process_until_terminal(
    tmp_path: Path, source_frame: FrameResult
) -> None:
    provider = FakeProvider(delay=0.05)
    started = time.perf_counter()
    manager, _ = run_manager(
        tmp_path, provider, source_frame, [epoch("h1")], mode=SnapshotMode.PREFER_API
    )
    elapsed = time.perf_counter() - started

    assert elapsed >= 0.045
    assert manager.first_hand_initialization()["terminal_before_assembly"] is True


def test_first_hand_provider_failure_is_explicit_terminal_local_fallback(
    tmp_path: Path, source_frame: FrameResult
) -> None:
    manager, _ = run_manager(
        tmp_path, FakeProvider(fail=True), source_frame, [epoch("h1")],
        mode=SnapshotMode.PREFER_API,
    )
    initialization = manager.first_hand_initialization()

    assert initialization["snapshot_status"] == "failed"
    assert initialization["snapshot_source"] == "local_fallback"
    assert initialization["terminal_before_assembly"] is True
    assert initialization["resolved_roster"] == {1: "LocalNick"}
    assert initialization["accepted_starting_stacks"] == {1: 1000}
    assert initialization["timeline"][3]["event"] == "START_SNAPSHOT_FALLBACK_EXHAUSTED"
