from __future__ import annotations

from app.parsers.chat_parser import ChatParser


def test_token_similarity_cache_preserves_exact_uncached_results(monkeypatch) -> None:
    tokens = ["ctabht", "noblw", "unknown-player", "100", "@nick", "BBIKFP"]

    monkeypatch.setenv("ENABLE_TOKEN_SIMILARITY_CACHE", "0")
    monkeypatch.setenv("ENABLE_CHAT_PERF_PROFILE", "1")
    ChatParser.reset_token_similarity_performance_stats()
    uncached_parser = ChatParser()
    expected = [uncached_parser._map_token_by_similarity(token) for token in tokens]
    uncached_stats = ChatParser.get_token_similarity_performance_stats()

    monkeypatch.setenv("ENABLE_TOKEN_SIMILARITY_CACHE", "1")
    ChatParser.reset_token_similarity_performance_stats()
    cached_parser = ChatParser()
    first = [cached_parser._map_token_by_similarity(token) for token in tokens]
    second = [cached_parser._map_token_by_similarity(token) for token in tokens]
    cached_stats = ChatParser.get_token_similarity_performance_stats()

    assert first == expected
    assert second == expected
    assert uncached_stats["cache_hits"] == 0
    assert cached_stats["calls"] == len(tokens) * 2
    assert cached_stats["cache_hits"] == len(tokens)
    assert cached_stats["cache_misses"] == len(tokens)
    assert cached_stats["unique_raw_tokens"] == len(tokens)
    assert cached_stats["repeated_raw_token_calls"] == len(tokens)
