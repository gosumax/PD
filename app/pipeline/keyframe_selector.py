def select_keyframes(video_path: str) -> list[str]:
    """Placeholder for future keyframe selection."""
    return []


class KeyframeSelector:
    """Compatibility wrapper used by pipeline package exports."""

    @staticmethod
    def select(video_path: str) -> list[str]:
        return select_keyframes(video_path)
