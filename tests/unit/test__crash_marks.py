from typing import Final

from litellm._crash_marks import RecentMarks


def test_marks_are_ignored_until_diagnostics_are_enabled() -> None:
    marks: Final = RecentMarks()

    marks.mark("before")

    assert marks.snapshot() == ()


def test_only_the_latest_marks_are_kept_oldest_first() -> None:
    marks: Final = RecentMarks(limit=3)
    marks.enable()

    for index in range(5):
        marks.mark(f"event-{index}")

    events: Final = [event for _, event in marks.snapshot()]
    timestamps: Final = [at for at, _ in marks.snapshot()]
    assert events == ["event-2", "event-3", "event-4"]
    assert timestamps == sorted(timestamps)
