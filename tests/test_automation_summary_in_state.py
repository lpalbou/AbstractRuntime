"""The controller keeps the newest occurrence's summary and its attention items' rows in its own
state (2026-12-12, AbstractGateway's automation list after a restart: 120 cards opened 120
ledgers and 120 occurrence runs, 3.9 to 4.7 s cold).

- `occurrence_summary`: every occurrence decision (admitted, dispatched, retry, completed) folds
  its record into it IN ITS OWN DELTA, so a crash between the record and the save replays it; the
  completing decision adds what it read from the occurrence's run (`child`: answer,
  context_used_tokens). `recorded_latest_occurrence` serves `latest_occurrence(user_turn=False)`
  from it, with no ledger read.
- `attention_rows`: the ledger seq of each attention item's record; `attention_page_by_rows`
  serves `list_attention` by reading just those records.
- A state from before: no `occurrence_summary` KEY (not a null) -> `NOT_RECORDED`; the runner's
  `backfill_automation_state` records it once from the ledger, the same value.
"""

from __future__ import annotations

from typing import Any, Dict

import pytest

from automation_harness import Clock, at, create, make_runtime, make_stores
from abstractruntime.automations.attention import attention_page_by_rows, list_attention, normalize_occurrence_output
from abstractruntime.automations.ledger import ATTENTION_ROWS_KEY, OCCURRENCE_SUMMARY_KEY
from abstractruntime.automations.service import (
    NOT_RECORDED,
    backfill_automation_state,
    latest_occurrence,
    recorded_latest_occurrence,
)
from abstractruntime.storage.json_files import JsonlLedgerStore

TIMES = [f"2026-01-01T00:{2 * i:02d}:00+00:00" for i in range(12)]


def _setup(tmp_path, monkeypatch, *, workflow_id: str = "echo", n: int = 6):
    rs, ls = make_stores("json", tmp_path)
    rt = make_runtime(rs, ls)
    clock = Clock(monkeypatch)
    aid = create(rt, clock, workflow_id=workflow_id, input_data={"prompt": "check", "notify": {"title": "t", "body": "b"}})
    for t in TIMES[:n]:
        at(rt, clock, aid, t)
    return rt, clock, aid


def _expected(rt, aid) -> Dict[str, Any]:
    row = latest_occurrence(rt, aid, user_turn=False)
    return {k: v for k, v in row.items() if k != "task"}


def _no_ledger_read(monkeypatch):
    def refuse(*a, **kw):  # pragma: no cover - the assertion is that it never runs
        raise AssertionError("ledger read")

    monkeypatch.setattr(JsonlLedgerStore, "list", refuse)
    import abstractruntime.automations.ledger as L

    monkeypatch.setattr(L, "_reverse_lines", refuse)


def test_the_state_serves_the_latest_occurrence_and_its_answer(tmp_path, monkeypatch) -> None:
    rt, _clock, aid = _setup(tmp_path, monkeypatch)
    controller = rt.run_store.load(aid)
    expected = _expected(rt, aid)
    child = rt.run_store.load(expected["run_id"])
    answer = normalize_occurrence_output(child, artifact_store=rt.artifact_store, lazy=True)["answer"]
    _no_ledger_read(monkeypatch)
    row, facts = recorded_latest_occurrence(rt, controller)
    assert row == expected and row["status"] == "completed" and row["index"] == 6
    assert facts == {"answer": answer, "context_used_tokens": None} and answer.startswith("echo:")


def test_an_occurrence_in_flight_is_served_too(tmp_path, monkeypatch) -> None:
    rt, clock, aid = _setup(tmp_path, monkeypatch, workflow_id="ask", n=1)
    controller = rt.run_store.load(aid)
    row, facts = recorded_latest_occurrence(rt, controller)
    assert row == _expected(rt, aid) and row["status"] == "running" and facts is None


def test_the_attention_page_by_rows_is_list_attention(tmp_path, monkeypatch) -> None:
    rt, _clock, aid = _setup(tmp_path, monkeypatch, n=8)
    state = rt.run_store.load(aid).vars["_runtime"]["automation"]
    latest = int(state["attention_seq"])
    assert latest == 8 and len(state[ATTENTION_ROWS_KEY]) == 8
    for floor in range(0, latest + 1):
        for limit in (1, 3, 20):
            assert attention_page_by_rows(rt.ledger_store, aid, state[ATTENTION_ROWS_KEY], after_seq=floor, latest_seq=latest, limit=limit) \
                == list_attention(rt.ledger_store, aid, after_seq=floor, limit=limit), (floor, limit)
    # A hole (a crash between a record and its save, or an item from before the rows): None.
    holed = {k: v for k, v in state[ATTENTION_ROWS_KEY].items() if k != "3"}
    assert attention_page_by_rows(rt.ledger_store, aid, holed, after_seq=1, latest_seq=latest, limit=20) is None
    assert attention_page_by_rows(rt.ledger_store, aid, holed, after_seq=3, latest_seq=latest, limit=20) is not None


def test_a_state_from_before_is_told_apart_and_backfilled_to_the_same_value(tmp_path, monkeypatch) -> None:
    rt, _clock, aid = _setup(tmp_path, monkeypatch, n=4)
    controller = rt.run_store.load(aid)
    st = controller.vars["_runtime"]["automation"]
    recorded, rows = st[OCCURRENCE_SUMMARY_KEY], st[ATTENTION_ROWS_KEY]
    assert recorded is not None and len(rows) == 4
    del st[OCCURRENCE_SUMMARY_KEY], st[ATTENTION_ROWS_KEY]  # as an older runtime left it
    rt.run_store.save(controller)
    assert recorded_latest_occurrence(rt, rt.run_store.load(aid)) is NOT_RECORDED
    assert backfill_automation_state(rt, aid) is True
    after = rt.run_store.load(aid).vars["_runtime"]["automation"]
    assert after[OCCURRENCE_SUMMARY_KEY] == recorded and after[ATTENTION_ROWS_KEY] == rows
    assert backfill_automation_state(rt, aid) is False  # once


@pytest.mark.parametrize("bad", ["x", {"index": "1"}, {"index": 1, "run_id": "r", "status": "completed", "child": {"answer": 3}}])
def test_a_malformed_summary_is_not_trusted(tmp_path, monkeypatch, bad) -> None:
    rt, _clock, aid = _setup(tmp_path, monkeypatch, n=2)
    controller = rt.run_store.load(aid)
    controller.vars["_runtime"]["automation"][OCCURRENCE_SUMMARY_KEY] = bad
    assert recorded_latest_occurrence(rt, controller) is NOT_RECORDED
    assert attention_page_by_rows(rt.ledger_store, aid, "not a dict", after_seq=0, latest_seq=2) is None


def test_an_automation_that_never_ran_records_none(tmp_path, monkeypatch) -> None:
    rs, ls = make_stores("json", tmp_path)
    rt = make_runtime(rs, ls)
    clock = Clock(monkeypatch)
    aid = create(rt, clock, workflow_id="echo", trigger={"source_id": "manual", "source_version": 1, "config": {}})
    controller = rt.run_store.load(aid)
    # A new automation starts with both records: nothing to backfill, nothing to read.
    assert recorded_latest_occurrence(rt, controller) is None
    assert backfill_automation_state(rt, aid) is False
    assert latest_occurrence(rt, aid) is None
