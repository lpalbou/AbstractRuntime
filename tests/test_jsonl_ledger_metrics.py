"""A listing never parses a ledger twice: the file store keeps each run's counters beside its ledger.

`JsonlLedgerStore.metrics_many` answers the counters the SQLite store computes in SQL (`ledger_metrics`). They are
kept in `ledger_<run_id>.met`, describe the file they were counted from (inode and counted size) and are extended by
the complete lines appended since. `JsonFileRunStore.child_run_ids` names a parent's children from the children
index, without loading a run file. Every count is compared with `metrics_of_records(store.list(run_id))`.

Mutants this file kills (each checked by hand when it was written):
- `metrics_many` re-reads the whole ledger on every call -> the tampered-prefix cases fail;
- the counters are not written beside the ledger -> the fresh-process case fails;
- a ledger cut short keeps its old counters (size check removed) -> the cut-short case fails;
- the fingerprint of the file's first bytes is not checked -> the rewritten-under-the-same-name case fails;
- the boot preparation does not write counters that were behind -> the preparation case fails;
- a line without its newline is counted -> the torn-line case fails;
- `delete_run` leaves the counters -> the delete case fails;
- `child_run_ids` loads the children -> the no-load case fails.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import pytest

from abstractruntime.core.models import RunState, RunStatus, StepRecord, StepStatus
from abstractruntime.storage.in_memory import InMemoryRunStore
from abstractruntime.storage.json_files import JsonFileRunStore, JsonlLedgerStore
from abstractruntime.storage.ledger_metrics import LEDGER_METRIC_KEYS, metrics_of_records

pytestmark = pytest.mark.basic

RID = "run-metrics"


def _llm(i: int, status: StepStatus = StepStatus.COMPLETED, usage: Dict[str, Any] | None = None) -> StepRecord:
    return StepRecord(
        run_id=RID, step_id=f"llm-{i}", node_id="n", status=status,
        effect={"type": "llm_call", "payload": {"prompt": "p" * 40}},
        result={"content": "ok", "usage": usage if usage is not None else {"total_tokens": 100 + i, "input_tokens": 70, "output_tokens": 30 + i}},
    )


def _tools(i: int, calls: List[Any], status: StepStatus = StepStatus.COMPLETED) -> StepRecord:
    return StepRecord(run_id=RID, step_id=f"tools-{i}", node_id="n", status=status,
                      effect={"type": "tool_calls", "payload": {"tool_calls": calls}}, result={"results": []})


def _fill(store: JsonlLedgerStore, n: int = 6) -> None:
    for i in range(n):
        store.append(_llm(i))
        store.append(_tools(i, [{"name": "a"}, None, {"name": "b"}]))
        store.append(_llm(i, status=StepStatus.STARTED))  # not completed: never counted


def _counts(store: JsonlLedgerStore, run_id: str = RID) -> Dict[str, int]:
    return store.metrics_many([run_id])[run_id]


def _tamper_first_line(path: Path) -> None:
    """Replace the first line with one of the SAME length that would count differently if it were read again."""
    data = path.read_bytes()
    first, rest = data.split(b"\n", 1)
    record = json.loads(first)
    assert record["status"] == "completed"
    changed = first.replace(b'"completed"', b'"cancelled"')
    assert len(changed) == len(first) and changed != first
    path.write_bytes(changed + b"\n" + rest)


def test_the_counters_are_the_rule_over_the_records(tmp_path: Path) -> None:
    store = JsonlLedgerStore(tmp_path)
    _fill(store)
    store.append(_llm(99, usage={"total_tokens": 9, "prompt_tokens": 5, "completion_tokens": 4}))  # older usage names
    store.append(_llm(98, usage={}))
    counts = _counts(store)
    assert counts == metrics_of_records(store.list(RID))
    assert tuple(counts) == LEDGER_METRIC_KEYS
    assert counts["steps"] == 6 * 2 + 2 and counts["llm_calls"] == 8 and counts["tool_calls"] == 12  # null calls are not calls
    assert counts["tokens_input"] == 6 * 70 + 5 and counts["tokens_output"] == sum(30 + i for i in range(6)) + 4


def test_a_run_without_a_ledger_counts_zeros_and_an_id_is_answered_once(tmp_path: Path) -> None:
    store = JsonlLedgerStore(tmp_path)
    out = store.metrics_many(["missing", " missing ", "", None])  # type: ignore[list-item]
    assert out == {"missing": {key: 0 for key in LEDGER_METRIC_KEYS}}
    assert not list(tmp_path.glob("*.met"))


def test_only_what_was_appended_is_read_again(tmp_path: Path) -> None:
    store = JsonlLedgerStore(tmp_path)
    _fill(store)
    before = _counts(store)
    path = tmp_path / f"ledger_{RID}.jsonl"
    _tamper_first_line(path)  # a full re-read would now count one step less
    store.append(_llm(50))
    after = _counts(store)
    assert after["steps"] == before["steps"] + 1 and after["llm_calls"] == before["llm_calls"] + 1
    assert after["tokens_total"] == before["tokens_total"] + 150


def test_a_fresh_process_reads_the_counters_kept_beside_the_ledger(tmp_path: Path) -> None:
    first = JsonlLedgerStore(tmp_path)
    _fill(first)
    before = _counts(first)
    met = tmp_path / f"ledger_{RID}.met"
    assert json.loads(met.read_text())["counts"] == before
    _tamper_first_line(tmp_path / f"ledger_{RID}.jsonl")
    second = JsonlLedgerStore(tmp_path)  # a restart: nothing in memory
    assert _counts(second) == before
    second.append(_tools(77, [{"name": "c"}]))
    third = JsonlLedgerStore(tmp_path)  # the appended tail is counted on top of what was kept
    assert _counts(third)["tool_calls"] == before["tool_calls"] + 1


def test_counters_that_do_not_describe_this_file_are_counted_again(tmp_path: Path) -> None:
    store = JsonlLedgerStore(tmp_path)
    _fill(store)
    path, met = tmp_path / f"ledger_{RID}.jsonl", tmp_path / f"ledger_{RID}.met"
    truth = metrics_of_records(store.list(RID))
    assert _counts(store) == truth
    kept = json.loads(met.read_text())
    for bad in (
        {**kept, "ino": kept["ino"] + 1},  # another file
        {**kept, "size": kept["size"] + 10},  # more than the file holds
        {**kept, "size": kept["size"] - 3},  # not the end of a line
        {**kept, "counts": {**kept["counts"], "steps": -1}},
        {**kept, "counts": {"steps": 1}},
        {**kept, "head": ""},
        {k: v for k, v in kept.items() if k != "head"},
        {**kept, "head": "0" * 40},  # another file's beginning: seen as soon as this one is read (it has grown)
        {**kept, "v": 2},
        ["not", "an", "object"],
    ):
        met.write_text(json.dumps(bad))
        if isinstance(bad, dict) and (bad.get("size") == kept["size"] - 3 or bad.get("head") == "0" * 40):
            store.append(_llm(60))  # where the counted part ends and how the file begins are checked when it is read
            truth = metrics_of_records(store.list(RID))
            met.write_text(json.dumps(bad))  # the append above may have rewritten it
        assert _counts(JsonlLedgerStore(tmp_path)) == truth, bad
    met.write_text("{ not json")
    assert _counts(JsonlLedgerStore(tmp_path)) == truth
    assert path.exists()


def test_a_ledger_rewritten_under_the_same_name_is_counted_from_its_start(tmp_path: Path) -> None:
    """Deleted by another process and written again, larger, where the old file was (same inode here: the file is
    rewritten in place): the counters remember how the file they counted began."""
    store = JsonlLedgerStore(tmp_path)
    _fill(store, n=2)
    assert _counts(store)["steps"] == 4
    path = tmp_path / f"ledger_{RID}.jsonl"
    ino = path.stat().st_ino
    line = json.dumps({"run_id": RID, "status": "completed", "effect": {"type": "llm_call"}, "result": {"usage": {"total_tokens": 1}}})
    with path.open("r+b") as f:  # same inode, other content, more bytes than were counted
        f.truncate(0)
        f.write((line + "\n").encode() * 40)
    assert path.stat().st_ino == ino
    truth = metrics_of_records(store.list(RID))
    assert truth["steps"] == 40
    assert _counts(store) == truth  # the store that had counted the old file
    assert _counts(JsonlLedgerStore(tmp_path)) == truth  # and one that only has the counters kept beside it


def test_a_ledger_is_read_in_pieces(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(JsonlLedgerStore, "_METRICS_READ_BYTES", 64)  # every line is longer than a piece
    store = JsonlLedgerStore(tmp_path)
    _fill(store)
    assert _counts(store) == metrics_of_records(store.list(RID))
    store.append(_tools(9, [{"name": "x" * 500}]))
    assert _counts(store) == metrics_of_records(store.list(RID))


def test_the_preparation_writes_counters_that_were_behind(tmp_path: Path) -> None:
    store = JsonlLedgerStore(tmp_path)
    _fill(store)
    _counts(store)
    path, met = tmp_path / f"ledger_{RID}.jsonl", tmp_path / f"ledger_{RID}.met"
    store.append(_llm(70))  # a short tail: a listing counts it without rewriting the file beside the ledger
    assert _counts(store)["llm_calls"] == 7
    assert json.loads(met.read_text())["size"] < path.stat().st_size
    assert store.prepare_metrics() == 1
    assert json.loads(met.read_text())["size"] == path.stat().st_size
    assert JsonlLedgerStore(tmp_path).prepare_metrics() == 1  # a later boot: nothing to count, nothing rewritten
    assert json.loads(met.read_text())["counts"]["llm_calls"] == 7


def test_a_ledger_cut_short_is_counted_from_its_start(tmp_path: Path) -> None:
    store = JsonlLedgerStore(tmp_path)
    _fill(store)
    path = tmp_path / f"ledger_{RID}.jsonl"
    lines = path.read_bytes().split(b"\n")
    path.write_bytes(b"\n".join(lines[:4]) + b"\n")  # same file (inode), fewer records
    assert _counts(store) == metrics_of_records(store.list(RID))
    assert _counts(store)["steps"] < 12


def test_a_line_still_being_written_is_counted_once_it_ends(tmp_path: Path) -> None:
    store = JsonlLedgerStore(tmp_path)
    _fill(store, n=2)
    before = _counts(store)
    path = tmp_path / f"ledger_{RID}.jsonl"
    whole = json.dumps({"run_id": RID, "status": "completed", "effect": {"type": "tool_calls", "payload": {"tool_calls": [{"name": "z"}]}}})
    with path.open("ab") as f:
        f.write(whole.encode()[:25])  # a writer in the middle of its line
    assert _counts(store) == before
    with path.open("ab") as f:
        f.write(whole.encode()[25:] + b"\n")
    after = _counts(store)
    assert after["steps"] == before["steps"] + 1 and after["tool_calls"] == before["tool_calls"] + 1


def test_deleting_a_run_removes_its_counters(tmp_path: Path) -> None:
    store = JsonlLedgerStore(tmp_path)
    _fill(store)
    assert _counts(store)["steps"] > 0
    assert (tmp_path / f"ledger_{RID}.met").exists()
    store.delete(RID)
    assert not (tmp_path / f"ledger_{RID}.met").exists()
    assert _counts(store) == {key: 0 for key in LEDGER_METRIC_KEYS}
    store.append(_llm(1))  # a new ledger under the same id starts from nothing
    assert _counts(store)["steps"] == 1


def test_prepare_metrics_counts_every_ledger_of_the_folder_and_can_be_stopped(tmp_path: Path) -> None:
    store = JsonlLedgerStore(tmp_path)
    for k in range(5):
        for i in range(3):
            store.append(StepRecord(run_id=f"r{k}", step_id=f"s{i}", node_id="n", status=StepStatus.COMPLETED, effect={"type": "llm_call"}))
    fresh = JsonlLedgerStore(tmp_path)
    assert fresh.prepare_metrics() == 5
    assert sorted(p.name for p in tmp_path.glob("*.met")) == [f"ledger_r{k}.met" for k in range(5)]
    for p in tmp_path.glob("ledger_*.jsonl"):
        _tamper_first_line(p)  # prepared: a listing reads no ledger
    assert all(fresh.metrics_many([f"r{k}"])[f"r{k}"]["steps"] == 3 for k in range(5))
    looked = []
    assert JsonlLedgerStore(tmp_path).prepare_metrics(should_stop=lambda: looked.append(1) is None and len(looked) > 2) == 2


def _run(run_id: str, parent: str | None = None) -> RunState:
    return RunState(run_id=run_id, workflow_id="wf", status=RunStatus.COMPLETED, current_node="n", vars={}, parent_run_id=parent)


def test_child_run_ids_names_the_children_without_loading_them(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = JsonFileRunStore(tmp_path)
    store.save(_run("parent"))
    for name in ("c2", "c1", "c3"):
        store.save(_run(name, parent="parent"))
    store.save(_run("grandchild", parent="c1"))
    listed = sorted(r.run_id for r in store.list_children(parent_run_id="parent"))
    fresh = JsonFileRunStore(tmp_path)
    monkeypatch.setattr(fresh, "load", lambda run_id: (_ for _ in ()).throw(AssertionError("a run file was loaded")))
    assert fresh.child_run_ids(parent_run_id="parent") == listed == ["c1", "c2", "c3"]
    assert fresh.child_run_ids(parent_run_id="c1") == ["grandchild"]
    assert fresh.child_run_ids(parent_run_id="nobody") == []


def test_the_other_stores_name_children_too(tmp_path: Path) -> None:
    from abstractruntime.storage.artifacts import FileArtifactStore
    from abstractruntime.storage.offloading import OffloadingRunStore
    from abstractruntime.storage.sqlite import SqliteDatabase, SqliteRunStore

    memory = InMemoryRunStore()
    sqlite = SqliteRunStore(SqliteDatabase(tmp_path / "db.sqlite3"))
    wrapped = OffloadingRunStore(JsonFileRunStore(tmp_path / "files"), artifact_store=FileArtifactStore(tmp_path / "files"))
    for store in (memory, sqlite, wrapped):
        store.save(_run("parent"))
        store.save(_run("a", parent="parent"))
        store.save(_run("b", parent="parent"))
        assert sorted(store.child_run_ids(parent_run_id="parent")) == ["a", "b"], type(store).__name__
        assert store.child_run_ids(parent_run_id="a") == []

    class OnlyListsChildren:
        def list_children(self, *, parent_run_id: str, status: Any = None) -> List[RunState]:
            return [_run("x", parent=parent_run_id)]

    wrapped._inner = OnlyListsChildren()  # an inner store without the id-only lookup
    assert wrapped.child_run_ids(parent_run_id="parent") == ["x"]
