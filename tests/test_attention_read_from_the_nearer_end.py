"""`list_attention(..., latest_seq=)` reads the automation's ledger from the nearer end
(2026-12-12, AbstractGateway's first load after a restart).

An automation summary lists the oldest unseen attention items. For an automation never seen,
the backwards read went through the whole controller ledger (4 to 5 MB for 150 occurrences) to
reach its oldest items, 30 automations at a time after a restart. With the controller's
`attention_seq` as `latest_seq`, a page that lies nearer the ledger's start is read forwards and
the read stops once the page is full. The answer is the same in every case.
"""

from __future__ import annotations

from pathlib import Path
from typing import List

import pytest

from abstractruntime.automations import ledger as L
from abstractruntime.automations.attention import list_attention
from abstractruntime.core.models import RunState, RunStatus
from abstractruntime.storage.json_files import JsonlLedgerStore


def _ledger(tmp_path: Path, n: int = 200, every: int = 4):
    store = JsonlLedgerStore(tmp_path)
    run = RunState.new(workflow_id="ctl", entry_node="n", vars={})
    run.status = RunStatus.WAITING
    seq = 0
    for i in range(1, n + 1):
        # Bulky records between the completions, as a real controller writes them.
        store.append(L._step_record(run, name="automation.admitted", key=f"automation:admitted:{run.run_id}:{i}",
                                    payload={"index": i, "run_id": f"r{i}", "prepared": {"x": "p" * 3000}}, node_id="admit", at="t"))
        att = None
        if i % every == 0:
            seq += 1
            att = {"kind": "notify", "seq": seq, "title": f"t{i}", "body": "b"}
        store.append(L._step_record(run, name="automation.completed", key=f"automation:completed:{run.run_id}:{i}",
                                    payload={"index": i, "run_id": f"r{i}", "status": "completed", "attention": att, "finished_at": f"f{i}"},
                                    node_id="record_outcome", at="t"))
    return store, run.run_id, seq


@pytest.mark.parametrize("floor", [0, 1, 7, 20, 25, 40, 49, 50])
@pytest.mark.parametrize("limit", [1, 20, 60])
def test_the_same_page_from_either_end(tmp_path: Path, floor: int, limit: int) -> None:
    store, aid, latest = _ledger(tmp_path)
    assert latest == 50
    plain = list_attention(store, aid, after_seq=floor, limit=limit)
    hinted = list_attention(store, aid, after_seq=floor, limit=limit, latest_seq=latest)
    assert hinted == plain
    assert [i["seq"] for i in plain["items"]] == list(range(floor + 1, min(latest, floor + limit) + 1))


def test_an_automation_never_seen_reads_only_the_start_of_its_ledger(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store, aid, latest = _ledger(tmp_path)
    parsed: List[int] = []
    real = L.json.loads

    def counting(s, *a, **kw):
        parsed.append(1)
        return real(s, *a, **kw)

    monkeypatch.setattr(L.json, "loads", counting)
    page = list_attention(store, aid, after_seq=0, limit=20, latest_seq=latest)
    assert [i["seq"] for i in page["items"]] == list(range(1, 21)) and page["next_cursor"] == "att1:20"
    assert len(parsed) <= 90, len(parsed)  # 84 completions read; the backwards read parsed all 200
