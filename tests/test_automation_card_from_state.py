"""An automation's list card from its controller's own records (2026-12-12).

The newest occurrence's card comes from `pending_occurrence` (in flight) or `last_outcome` (the
completing decision now also keeps `fired_at`, `notify`, `not_started` there, in its own delta),
never from a third copy. A `last_outcome` written by an older runtime lacks `fired_at` and is read
as "not recorded": the card is then read from the ledger, so an older runtime's decision can never
leave a stale card. The occurrence's answer is never written to the ledger: its excerpt is kept in
the controller's state after the decision, tied to the run id. (The equality of state and ledger
after every decision of the automation suite is the conftest invariant.)
"""

from __future__ import annotations

import json

from automation_harness import Clock, at, create, make_runtime, make_stores
from abstractruntime.automations import service as S
from abstractruntime.automations.attention import EXCERPT_MAX, context_used_tokens
from abstractruntime.automations.controller import OCCURRENCE_EXCERPT_KEY

TIMES = [f"2026-01-01T00:{2 * i:02d}:00+00:00" for i in range(8)]


def _setup(tmp_path, monkeypatch, n: int, **kw):
    rs, ls = make_stores("json", tmp_path)
    rt = make_runtime(rs, ls)
    clock = Clock(monkeypatch)
    aid = create(rt, clock, input_data={"prompt": "check " + "x" * 400, "notify": {"title": "t", "body": "b"}}, **kw)
    for t in TIMES[:n]:
        at(rt, clock, aid, t)
    return rt, clock, aid


def _ledger_card(rt, aid):
    return S.occurrence_card(S.latest_occurrence(rt, aid, user_turn=False))


def test_the_card_comes_from_the_state_without_reading_the_ledger(tmp_path, monkeypatch) -> None:
    rt, _clock, aid = _setup(tmp_path, monkeypatch, 3)
    want = _ledger_card(rt, aid)
    assert want["index"] == 3 and want["status"] == "completed" and want["notify"] and want["fired_at"]
    monkeypatch.setattr(S, "latest_occurrence", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("ledger read")))
    assert S.latest_occurrence_card(rt, rt.run_store.load(aid)) == want


def test_an_older_runtimes_decision_reads_as_not_recorded_never_stale(tmp_path, monkeypatch) -> None:
    """Two occurrences by this runtime, a third by one that writes `last_outcome` as 0.25.0 did:
    the card is occurrence 3's, read from the ledger (the state's last_outcome lacks fired_at)."""
    rt, clock, aid = _setup(tmp_path, monkeypatch, 2)
    from abstractruntime.automations import controller as C

    real_decide = C.Turn.decide

    def as_0_25_0(self, name, *a, **kw):
        state = kw.get("state") or {}
        if name == "automation.completed" and isinstance(state.get("last_outcome"), dict):
            lo = state["last_outcome"]
            state["last_outcome"] = {k: lo[k] for k in ("run_id", "index", "status", "attempts", "finished_at")}
        return real_decide(self, name, *a, **kw)

    monkeypatch.setattr(C.Turn, "decide", as_0_25_0)
    at(rt, clock, aid, TIMES[2])
    monkeypatch.setattr(C.Turn, "decide", real_decide)
    controller = rt.run_store.load(aid)
    assert S._card_from_state(controller) is ...
    card = S.latest_occurrence_card(rt, controller)
    assert card == _ledger_card(rt, aid) and card["index"] == 3
    at(rt, clock, aid, TIMES[3])  # the next decision by this runtime records the facts again
    assert S._card_from_state(rt.run_store.load(aid)) == _ledger_card(rt, aid)


def test_the_answer_excerpt_is_in_the_state_only_never_in_the_ledger(tmp_path, monkeypatch) -> None:
    rt, _clock, aid = _setup(tmp_path, monkeypatch, 2)
    state = rt.run_store.load(aid).vars["_runtime"]["automation"]
    kept = state[OCCURRENCE_EXCERPT_KEY]
    card = _ledger_card(rt, aid)
    child = rt.run_store.load(card["run_id"])
    assert kept["run_id"] == card["run_id"] and kept["context_used_tokens"] == context_used_tokens(child)
    answer = child.output["response"]
    assert answer.startswith("echo:") and kept["excerpt"] == answer[:EXCERPT_MAX]
    ledger_text = json.dumps(rt.ledger_store.list(aid))
    assert answer[:200] not in ledger_text  # the answer stays the run's own


def test_has_run_without_loading(tmp_path) -> None:
    from abstractruntime.core.models import RunState
    from abstractruntime.storage.artifacts import FileArtifactStore
    from abstractruntime.storage.in_memory import InMemoryRunStore
    from abstractruntime.storage.offloading import OffloadingRunStore

    stores = [make_stores("json", tmp_path / "j")[0], make_stores("sqlite", tmp_path / "s")[0], InMemoryRunStore()]
    stores.append(OffloadingRunStore(make_stores("json", tmp_path / "o")[0], artifact_store=FileArtifactStore(tmp_path / "a")))
    for store in stores:
        run = RunState.new(workflow_id="w", entry_node="n", vars={})
        assert store.has_run(run.run_id) is False
        store.save(run)
        assert store.has_run(run.run_id) is True, type(store).__name__
