"""A read from the start of a pruned JSON-file event inbox (2026-12-12, AbstractGateway slow load).

The gateway's per-person event stream keeps 10,000 events; the sequences before them stay
reserved (receipts) but their files are deleted. AbstractCode replays the stream from 0 at every
load: the first read probed each pruned sequence for a file (12,087 missing files, 118 ms, under
the inbox lock the runner's appends wait on) before reaching the first stored event. It now starts
at the lowest stored sequence (one directory listing), with the same events.
"""

from __future__ import annotations

from pathlib import Path
from typing import List

import pytest

from abstractruntime.email.inbox import JsonFileEventInbox


def _inbox(tmp_path: Path, n: int, keep: int) -> JsonFileEventInbox:
    inbox = JsonFileEventInbox(tmp_path / "inbox")
    for i in range(n):
        inbox.append(stream="s", event_id=f"e{i}", payload={"i": i})
    report = inbox.prune(retention={"keep_events": keep})
    assert report["removed"] == n - keep
    return inbox


def test_a_read_from_zero_skips_the_pruned_sequences_with_the_same_events(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    inbox = _inbox(tmp_path, 300, 20)
    probed: List[str] = []
    real = Path.is_file

    def is_file(self):
        if self.parent.name == "events":
            probed.append(self.name)
        return real(self)

    monkeypatch.setattr(Path, "is_file", is_file)
    rows = inbox.read(after_seq=0, limit=5)
    assert [r["seq"] for r in rows] == [281, 282, 283, 284, 285]
    assert len(probed) <= 10, len(probed)  # was 286: every pruned sequence, then the five
    probed.clear()
    # Every read past the floor, and a read of everything, are unchanged.
    assert [r["seq"] for r in inbox.read(after_seq=290, limit=3)] == [291, 292, 293]
    assert [r["seq"] for r in inbox.read(after_seq=0)] == list(range(281, 301))
    assert [r["seq"] for r in inbox.read(after_seq=100)] == list(range(281, 301))
    assert inbox.read(after_seq=300) == [] and inbox.head_seq() == 300


def test_a_fully_pruned_or_empty_inbox_reads_nothing(tmp_path: Path) -> None:
    empty = JsonFileEventInbox(tmp_path / "empty")
    assert empty.read(after_seq=0) == []
    inbox = _inbox(tmp_path, 5, 1)
    for path in (tmp_path / "inbox" / "events").glob("*.json"):
        path.unlink()
    assert inbox.read(after_seq=0) == []
    # A new event after that is read.
    inbox.append(stream="s", event_id="late", payload={})
    assert [r["event_id"] for r in inbox.read(after_seq=0)] == ["late"]
