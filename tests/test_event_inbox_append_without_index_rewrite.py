"""A JSON-file event inbox append no longer rewrites the whole receipt index (2026-12-12).

`index.json` holds every event id ever received (the receipts) and the dedupe keys: 1.4 MB on a
stream of 22,000 receipts, rewritten with an fsync on every append (23 ms, under the inbox lock
that every `me/events` read waits on; the runner appends on every run start, finish and attention
change). Now the event file (written and fsynced first, as before) is the durable record of an
append; `index.json` is rewritten every INDEX_FLUSH_EVERY appends and before a prune; a load
completes it from the event files past its `next_seq` (the existing crash repair). These tests pin:

1. nothing acknowledged is lost: a new object (a restart, a crash, the other process of split
   mode) sees every appended event, receipt and dedupe key;
2. two objects on one folder (two processes) append in turn without reusing a sequence;
3. a reader that knows only the previous release's algorithm (parse `index.json`, then repair from
   the event files) reads the same state;
4. a prune never loses a receipt that was not yet in `index.json`;
5. an append parses and rewrites `index.json` at most once per INDEX_FLUSH_EVERY appends.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import pytest

from abstractruntime.email.inbox import JsonFileEventInbox


def _previous_release_view(base: Path) -> Dict[str, Any]:
    """The previous release's `_load_index`: index.json, then the files past its next_seq."""
    try:
        idx = json.loads((base / "index.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        idx = {}
    idx.setdefault("next_seq", 1)
    idx.setdefault("event_ids", {})
    idx.setdefault("dedupe", {})
    while True:
        p = base / "events" / f"{int(idx['next_seq']):012d}.json"
        if not p.is_file():
            break
        rec = json.loads(p.read_text(encoding="utf-8"))
        idx["event_ids"][rec["event_id"]] = rec["seq"]
        if rec.get("dedupe_key"):
            idx["dedupe"].setdefault(rec["stream"], {})[rec["dedupe_key"]] = rec["seq"]
        idx["next_seq"] = int(rec["seq"]) + 1
    return idx


def test_a_restart_or_the_other_process_sees_every_acknowledged_append(tmp_path: Path) -> None:
    a = JsonFileEventInbox(tmp_path / "ib")
    for i in range(10):  # fewer than a flush: index.json is behind
        assert a.append(stream="s", event_id=f"e{i}", payload={"i": i}, dedupe_key=f"d{i}").seq == i + 1
    b = JsonFileEventInbox(tmp_path / "ib")  # a restart, or the other process
    assert b.head_seq() == 10
    assert [r["event_id"] for r in b.read(after_seq=0)] == [f"e{i}" for i in range(10)]
    assert b.append(stream="s", event_id="e3", payload={}).duplicate is True
    assert b.has_dedupe_key("s", "d7")
    view = _previous_release_view(tmp_path / "ib")
    assert view["next_seq"] == 11 and set(view["event_ids"]) == {f"e{i}" for i in range(10)}


def test_two_objects_append_in_turn_without_reusing_a_sequence(tmp_path: Path) -> None:
    a, b = JsonFileEventInbox(tmp_path / "ib"), JsonFileEventInbox(tmp_path / "ib")
    seqs = []
    for i in range(150):  # crosses two flushes, from either side
        ib = a if i % 3 else b
        seqs.append(ib.append(stream="s", event_id=f"x{i}", payload={}).seq)
    assert seqs == list(range(1, 151))
    assert a.head_seq() == b.head_seq() == 150
    assert a.append(stream="s", event_id="x10", payload={}).duplicate is True
    assert b.append(stream="s", event_id="x149", payload={}).duplicate is True
    assert _previous_release_view(tmp_path / "ib")["next_seq"] == 151


def test_a_prune_keeps_every_receipt(tmp_path: Path) -> None:
    a = JsonFileEventInbox(tmp_path / "ib")
    for i in range(30):
        a.append(stream="s", event_id=f"p{i}", payload={})
    a.prune(retention={"keep_events": 5})
    fresh = JsonFileEventInbox(tmp_path / "ib")
    assert fresh.append(stream="s", event_id="p2", payload={}).duplicate is True  # pruned, still received
    assert fresh.append(stream="s", event_id="new", payload={}).seq == 31
    view = _previous_release_view(tmp_path / "ib")
    assert "p0" in view["event_ids"] and view["next_seq"] == 32


def test_an_append_rewrites_the_index_once_per_flush(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from abstractruntime.email import inbox as I

    a = JsonFileEventInbox(tmp_path / "ib")
    writes = []
    real = I._atomic_write_json
    monkeypatch.setattr(I, "_atomic_write_json", lambda path, value: (writes.append(Path(path).name), real(path, value))[1])
    for i in range(130):
        a.append(stream="s", event_id=f"w{i}", payload={})
    events = sum(1 for w in writes if w.endswith(".json") and w != "index.json")
    assert events == 130
    assert writes.count("index.json") == 130 // JsonFileEventInbox.INDEX_FLUSH_EVERY  # was 130
