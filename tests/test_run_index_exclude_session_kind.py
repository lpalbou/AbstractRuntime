"""`list_run_index(exclude_session_kind=...)` (2026-12-12, AbstractGateway slow load).

A store of 120 automations x 150 occurrences and ten conversations: a conversation listing
(`root_only`) asked the store for turn roots, got 17,800 occurrence rows built one by one, and
the gateway dropped them all to keep the 30 conversation turns (4-5 s per load in `verify`,
0.3-0.4 s in `trusted`). These tests pin:

1. every store skips the rows of the excluded session kinds (a row without one, and a wake's
   `chat` occurrence, are kept), with the same answer as filtering the full listing;
2. a trusted `root_only` listing walks only the other turn roots, and that cut follows every
   save (a new conversation turn is listed at once, a new occurrence never);
3. the verify scan stats each run file once (it stat'ed every file twice).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List

import pytest

from abstractruntime.core.models import RunState, RunStatus
from abstractruntime.storage.in_memory import InMemoryRunStore
from abstractruntime.storage.json_files import JsonFileRunStore

EXCLUDED = ("automation", "occurrence")


def _run(*, vars: Dict[str, Any] | None = None, parent: Any = None, session: str = "s") -> RunState:
    run = RunState.new(workflow_id="wf", entry_node="n", vars=dict(vars or {}))
    run.status = RunStatus.COMPLETED
    run.parent_run_id = parent
    run.session_id = session
    return run


def _controller() -> RunState:
    return _run(vars={"_meta": {"automation": {"title": "t"}}}, session="automation:x")


def _occurrence(aid: str, index: int, *, kind: str = "occurrence") -> RunState:
    occ = {"automation_id": aid, "occurrence_index": index, "role": "occurrence", "session_kind": kind}
    return _run(vars={"_meta": {"occurrence": occ}}, parent=aid, session=f"occ-{aid}-{index}")


def _populate(store: Any, *, occurrences: int = 40) -> Dict[str, List[str]]:
    ctrl = _controller()
    store.save(ctrl)
    chats = []
    for i in range(3):
        run = _run(session=f"chat-{i}")
        store.save(run)
        chats.append(run.run_id)
        child = _run(parent=run.run_id, session=f"chat-{i}")  # a sub-run: never a turn root
        store.save(child)
    wake = _occurrence(ctrl.run_id, 0, kind="chat")  # a wake's turn in its caller's conversation
    store.save(wake)
    occ = []
    for i in range(1, occurrences + 1):
        run = _occurrence(ctrl.run_id, i)
        store.save(run)
        occ.append(run.run_id)
    return {"chats": chats + [wake.run_id], "occurrences": occ, "controller": [ctrl.run_id]}


def _ids(rows: List[Dict[str, Any]]) -> set:
    return {r["run_id"] for r in rows}


def _stores(tmp_path: Path):
    yield "json-trusted", JsonFileRunStore(tmp_path / "t", trust_index=True)
    yield "json-verify", JsonFileRunStore(tmp_path / "v", trust_index=False)
    yield "in-memory", InMemoryRunStore()
    try:
        from abstractruntime.storage.sqlite import SqliteDatabase, SqliteRunStore
    except Exception:  # pragma: no cover - sqlite is optional
        return
    yield "sqlite", SqliteRunStore(SqliteDatabase(tmp_path / "db.sqlite3"))


def test_every_store_skips_the_excluded_kinds_with_the_same_answer_as_filtering(tmp_path: Path) -> None:
    for name, store in _stores(tmp_path):
        made = _populate(store)
        full = store.list_run_index(root_only=True, limit=10_000)
        expected = {r["run_id"] for r in full if r.get("session_kind") not in EXCLUDED}
        got = store.list_run_index(root_only=True, limit=10_000, exclude_session_kind=",".join(EXCLUDED))
        assert _ids(got) == expected == set(made["chats"]), name
        # The same forms as the other attribution filters (a list), and order kept (newest first).
        as_list = store.list_run_index(root_only=True, limit=10_000, exclude_session_kind=list(EXCLUDED))
        assert [r["run_id"] for r in as_list] == [r["run_id"] for r in full if r["run_id"] in expected], name
        # A short page: the newest of them.
        assert [r["run_id"] for r in store.list_run_index(root_only=True, limit=2, exclude_session_kind=EXCLUDED)] == \
            [r["run_id"] for r in as_list][:2], name
        # Not root_only: sub-runs stay, occurrences still go.
        everything = store.list_run_index(limit=10_000, exclude_session_kind=EXCLUDED)
        assert not (_ids(everything) & set(made["occurrences"])) and set(made["chats"]) <= _ids(everything), name


def test_the_offloading_store_forwards_it(tmp_path: Path) -> None:
    from abstractruntime.storage.artifacts import FileArtifactStore
    from abstractruntime.storage.offloading import OffloadingRunStore

    inner = JsonFileRunStore(tmp_path / "o")
    store = OffloadingRunStore(inner, artifact_store=FileArtifactStore(tmp_path / "a"))
    made = _populate(store)
    assert _ids(store.list_run_index(root_only=True, limit=1000, exclude_session_kind=EXCLUDED)) == set(made["chats"])


def test_a_trusted_conversation_listing_walks_only_its_own_rows_and_follows_every_save(tmp_path: Path) -> None:
    store = JsonFileRunStore(tmp_path / "t", trust_index=True)
    made = _populate(store, occurrences=200)
    store.list_run_index(limit=1)  # builds the memo (one complete pass)
    assert store.run_index_stats()["trusted_listings"] >= 1

    walked: List[str] = []
    real = JsonFileRunStore._trusted_roots_without

    def spy(self, *a, **kw):
        items = real(self, *a, **kw)
        walked.extend(rid for _m, _n, rid, _f, _t in items)
        return items

    JsonFileRunStore._trusted_roots_without = spy  # type: ignore[assignment]
    try:
        rows = store.list_run_index(root_only=True, limit=100, exclude_session_kind=EXCLUDED)
        assert _ids(rows) == set(made["chats"])
        # The listing walked the 4 conversation turn roots, not the 200 occurrences beside them.
        assert set(walked) == set(made["chats"])

        # A new turn is listed at once; a new occurrence never is (the cut follows the memo).
        turn = _run(session="chat-new")
        store.save(turn)
        store.save(_occurrence(made["controller"][0], 999))
        again = store.list_run_index(root_only=True, limit=100, exclude_session_kind=EXCLUDED)
        assert _ids(again) == set(made["chats"]) | {turn.run_id}
        assert again[0]["run_id"] == turn.run_id
        # A deleted turn leaves it.
        store.delete(turn.run_id)
        assert _ids(store.list_run_index(root_only=True, limit=100, exclude_session_kind=EXCLUDED)) == set(made["chats"])
    finally:
        JsonFileRunStore._trusted_roots_without = real  # type: ignore[assignment]


def test_the_verify_scan_stats_each_run_file_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = JsonFileRunStore(tmp_path / "v", trust_index=False)
    _populate(store, occurrences=60)
    store.list_run_index(root_only=True, limit=10_000)  # memo filled: the next scan parses nothing
    files = len(list((tmp_path / "v").glob("run_*.json")))

    counts: Dict[str, int] = {}
    real_stat = Path.stat

    def stat(self, *a, **kw):
        if self.name.startswith("run_") and self.name.endswith(".json"):
            counts[self.name] = counts.get(self.name, 0) + 1
        return real_stat(self, *a, **kw)

    monkeypatch.setattr(Path, "stat", stat)
    store.list_run_index(root_only=True, limit=10_000)
    assert len(counts) == files
    assert max(counts.values()) == 1, sorted(counts.values())[-3:]


def test_a_row_filter_lists_what_it_keeps_and_its_cut_follows_the_index(tmp_path: Path) -> None:
    """`row_filter` (+ `row_filter_key`): the store applies the caller's predicate to its index
    fields; a trusted root listing walks a cut made once per index change."""
    keep = lambda f: str(f.get("session_id") or "").startswith("chat-")  # noqa: E731
    for name, store in _stores(tmp_path):
        made = _populate(store, occurrences=30)
        full = store.list_run_index(root_only=True, limit=10_000)
        expected = [r["run_id"] for r in full if keep(r)]
        got = store.list_run_index(root_only=True, limit=10_000, row_filter=keep, row_filter_key="chats")
        assert [r["run_id"] for r in got] == expected and set(expected) == set(made["chats"]) - {made["chats"][-1]}, name
        assert [r["run_id"] for r in store.list_run_index(root_only=True, limit=1, row_filter=keep, row_filter_key="chats")] == expected[:1], name
        # Without a key (no cut): the same answer.
        assert [r["run_id"] for r in store.list_run_index(root_only=True, limit=10_000, row_filter=keep)] == expected, name
        turn = _run(session="chat-late")
        store.save(turn)
        assert store.list_run_index(root_only=True, limit=1, row_filter=keep, row_filter_key="chats")[0]["run_id"] == turn.run_id, name


def test_an_unnamed_row_filter_never_enters_a_kept_cut(tmp_path: Path) -> None:
    """`exclude_session_kind` + a `row_filter` WITHOUT `row_filter_key`: the filter is applied to
    this listing only; the next exclusion-only listing still lists every conversation turn."""
    store = JsonFileRunStore(tmp_path / "t", trust_index=True)
    made = _populate(store, occurrences=20)
    first = store.list_run_index(root_only=True, limit=100, exclude_session_kind=EXCLUDED,
                                 row_filter=lambda f: f.get("session_id") == "chat-0")
    assert len(first) == 1
    after = store.list_run_index(root_only=True, limit=100, exclude_session_kind=EXCLUDED)
    assert _ids(after) == set(made["chats"])


def test_a_sqlite_filtered_page_reads_bounded_chunks_not_the_whole_index(tmp_path: Path) -> None:
    from abstractruntime.storage.sqlite import SqliteDatabase, SqliteRunStore

    store = SqliteRunStore(SqliteDatabase(tmp_path / "db.sqlite3"))
    made = _populate(store, occurrences=900)
    reads: List[int] = []
    real = store._select_index_rows

    def spy(where, params, order_sql, lim, offset=0):
        rows = real(where, params, order_sql, lim, offset)
        reads.append(len(rows))
        return rows

    store._select_index_rows = spy  # type: ignore[method-assign]
    # The newest rows are occurrences: a page of 1 kept row needs a few chunks, never the index.
    keep_occ = lambda f: f.get("session_kind") == "occurrence"  # noqa: E731
    page = store.list_run_index(root_only=True, limit=1, row_filter=keep_occ)
    assert len(page) == 1 and len(reads) == 1 and reads[0] <= 200, reads
    # Every chat (the oldest rows) is still found, and in order, through further chunks.
    reads.clear()
    chats = store.list_run_index(root_only=True, limit=100, row_filter=lambda f: str(f.get("session_id") or "").startswith("chat-"))
    assert {r["run_id"] for r in chats} == set(made["chats"]) - {made["chats"][-1]}
    assert len(reads) >= 2 and all(n <= 400 for n in reads), reads
