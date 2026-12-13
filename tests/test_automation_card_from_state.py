"""An automation's list card from its controller's own records (2026-12-12).

The newest occurrence's card comes from `pending_occurrence` (in flight) or `last_outcome` (the
completing decision now also keeps `fired_at`, `notify`, `not_started` there, in its own delta),
never from a third copy. `last_outcome.notify` is bounded (`card_notify`: `{title}` or None), never
a notification body: with `notify: true` the body is the whole answer. A `last_outcome` written by
an older runtime lacks `fired_at` and is read as "not recorded": the card is then read from the
ledger, so an older runtime's decision can never leave a stale card. The occurrence's answer is
never written to a ledger delta: its excerpt is kept in the controller's state after the decision,
tied to the run id. (The equality of state and ledger after every decision of the automation suite
is the conftest invariant.)
"""

from __future__ import annotations

import json
from typing import Any, Iterator

import pytest

from automation_harness import Clock, at, create, make_runtime, make_stores
from abstractruntime.automations import service as S
from abstractruntime.automations.attention import EXCERPT_MAX, NOTIFY_TITLE_MAX, context_used_tokens
from abstractruntime.automations.controller import OCCURRENCE_EXCERPT_KEY

TIMES = [f"2026-01-01T00:{2 * i:02d}:00+00:00" for i in range(8)]


def _setup(tmp_path, monkeypatch, n: int, *, notify: Any = None, prompt: str = "check " + "x" * 400, **kw):
    rs, ls = make_stores("json", tmp_path)
    rt = make_runtime(rs, ls)
    clock = Clock(monkeypatch)
    aid = create(rt, clock, input_data={"prompt": prompt, "notify": notify if notify is not None else {"title": "t", "body": "b"}}, **kw)
    for t in TIMES[:n]:
        at(rt, clock, aid, t)
    return rt, clock, aid


def _ledger_card(rt, aid):
    return S.occurrence_card(S.latest_occurrence(rt, aid, user_turn=False))


def _strings(value: Any) -> Iterator[str]:
    """Every string value (and key) in a parsed JSON-like value: a text is searched for in the
    values themselves, never in an escaped `json.dumps` text."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for k, v in value.items():
            yield str(k)
            yield from _strings(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from _strings(v)


def _contains(value: Any, text: str) -> bool:
    return any(text in s for s in _strings(value))


def _records(rt, aid):
    """The automation's decision and observation records (`automation.*`), parsed: (name, payload).
    (The controller's ledger also holds the runtime's own step records, among them the
    subworkflow resume that hands the controller its occurrence's output, as before this change.)"""
    out = []
    for rec in rt.ledger_store.list(aid):
        rec = rec if isinstance(rec, dict) else rec.to_dict()
        eff = (rec.get("effect") or {}).get("payload") or {}
        if str(eff.get("name") or "").startswith("automation.") and isinstance(eff.get("payload"), dict):
            out.append((eff["name"], eff["payload"]))
    assert out
    return out


def test_the_card_comes_from_the_state_without_reading_the_ledger(tmp_path, monkeypatch) -> None:
    rt, _clock, aid = _setup(tmp_path, monkeypatch, 3)
    want = _ledger_card(rt, aid)
    assert want["index"] == 3 and want["status"] == "completed" and want["notify"] == {"title": "t"} and want["fired_at"]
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
    assert S._card_from_state(controller) is S.CARD_NOT_IN_STATE
    card = S.latest_occurrence_card(rt, controller)
    assert card == _ledger_card(rt, aid) and card["index"] == 3
    at(rt, clock, aid, TIMES[3])  # the next decision by this runtime records the facts again
    assert S._card_from_state(rt.run_store.load(aid)) == _ledger_card(rt, aid)


def test_a_decision_in_flight_reads_the_ledger_not_the_state(tmp_path, monkeypatch) -> None:
    """A crash between the completed record's append and the state's save: the saved state says
    occurrence 2 is `dispatched` (with the decision's `intent`), the ledger says it completed. The
    card is the ledger's (the `intent` check), never "running"."""
    rt, clock, aid = _setup(tmp_path, monkeypatch, 1)
    real_append = rt.ledger_store.append

    class Crash(Exception):
        pass

    def crash_after_completed(record):
        out = real_append(record)
        if (record.effect or {}).get("payload", {}).get("name") == "automation.completed":
            raise Crash()
        return out

    monkeypatch.setattr(rt.ledger_store, "append", crash_after_completed)
    with pytest.raises(Crash):
        at(rt, clock, aid, TIMES[1])
    monkeypatch.setattr(rt.ledger_store, "append", real_append)
    controller = rt.run_store.load(aid)
    state = controller.vars["_runtime"]["automation"]
    assert state["intent"] and state["pending_occurrence"]["phase"] == "dispatched" and state["pending_occurrence"]["index"] == 2
    want = _ledger_card(rt, aid)
    assert want["index"] == 2 and want["status"] == "completed"
    assert S._card_from_state(controller) is S.CARD_NOT_IN_STATE
    assert S.latest_occurrence_card(rt, controller) == want


def test_the_answer_excerpt_is_in_the_state_only_never_in_a_delta(tmp_path, monkeypatch) -> None:
    rt, _clock, aid = _setup(tmp_path, monkeypatch, 2, prompt="check · the answer\nover lines " + "x" * 400)
    state = rt.run_store.load(aid).vars["_runtime"]["automation"]
    kept = state[OCCURRENCE_EXCERPT_KEY]
    card = _ledger_card(rt, aid)
    child = rt.run_store.load(card["run_id"])
    assert kept["run_id"] == card["run_id"] and kept["context_used_tokens"] == context_used_tokens(child)
    answer = child.output["response"]
    assert answer.startswith("echo:") and "·" in answer[:200] and "\n" in answer[:200]
    assert kept["excerpt"] == answer[:EXCERPT_MAX]
    # The answer is the run's own: in no decision record (this automation's notify body is "b").
    assert not any(_contains(payload, answer[:200]) for _name, payload in _records(rt, aid))


def test_a_long_notified_answer_is_never_copied_into_the_state_or_a_delta(tmp_path, monkeypatch) -> None:
    """`notify: true` makes the notification's body the whole answer. The completed record keeps
    the notification as 0.25.0 did (its `notify` and `attention` fields: two copies); the delta
    and `last_outcome` carry `{title}` only, and the state holds the 280-character excerpt."""
    rt, _clock, aid = _setup(tmp_path, monkeypatch, 3, notify=True, prompt="p" * 3000)
    state = rt.run_store.load(aid).vars["_runtime"]["automation"]
    answer = rt.run_store.load(state["last_outcome"]["run_id"]).output["response"]
    assert len(answer) > 3000
    probe = answer[:300]
    completed = [p for name, p in _records(rt, aid) if name == "automation.completed"]
    assert len(completed) == 3
    for payload in completed:
        answer = rt.run_store.load(payload["run_id"]).output["response"]
        assert not _contains(payload["delta"], answer[:300])
        assert payload["notify"]["body"] == answer and payload["attention"]["body"] == answer  # the notification's own record
        assert payload["delta"]["state"]["last_outcome"]["notify"] == {"title": payload["notify"]["title"]}
        # The record is the 0.25.0 record plus a bounded last_outcome: two copies of the answer, not three.
        assert len(json.dumps(payload)) < 2 * len(json.dumps(answer)) + 2_000
    answer = rt.run_store.load(state["last_outcome"]["run_id"]).output["response"]
    assert not _contains(state["last_outcome"], probe)
    assert state["last_outcome"]["notify"] == {"title": completed[-1]["notify"]["title"]}
    outside_excerpt = {k: v for k, v in state.items() if k != OCCURRENCE_EXCERPT_KEY}
    assert not _contains(outside_excerpt, answer[:EXCERPT_MAX // 2])
    assert state[OCCURRENCE_EXCERPT_KEY]["excerpt"] == answer[:EXCERPT_MAX]
    assert len(json.dumps(state)) < 1_000 + EXCERPT_MAX, len(json.dumps(state))


def test_attempts_during_a_backoff(tmp_path, monkeypatch) -> None:
    """Attempt 1 failed, attempt 2 waits for its retry time: the state's card, the ledger's card
    and the occurrence page all say `backoff` with 1 attempt (the state's own `attempt` is 2)."""
    rs, ls = make_stores("json", tmp_path)
    rt = make_runtime(rs, ls)
    clock = Clock(monkeypatch)
    aid = create(rt, clock, workflow_id="flaky", input_data={"prompt": "p", "fail_until": 2})
    at(rt, clock, aid, TIMES[0])
    pending = rt.run_store.load(aid).vars["_runtime"]["automation"]["pending_occurrence"]
    assert pending["phase"] == "backoff" and pending["attempt"] == 2
    card = S._card_from_state(rt.run_store.load(aid))
    assert (card["status"], card["attempts"]) == ("backoff", 1)
    assert (_ledger_card(rt, aid)["status"], _ledger_card(rt, aid)["attempts"]) == ("backoff", 1)
    row = S.list_occurrences(rt, aid, limit=1)["items"][0]
    assert (row["status"], row["attempts"]) == ("backoff", 1)


def test_card_notify_is_bounded() -> None:
    from abstractruntime.automations.controller import card_notify

    assert card_notify(None) is None
    assert card_notify({"title": "T" * 5000, "body": "B" * 5000}) == {"title": "T" * NOTIFY_TITLE_MAX}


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
