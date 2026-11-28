"""Failed automations (automations wave 2026-11-27; operator ruling 2026-11-28).

"An automation is an automation: it's not because it fails that it's not an automation anymore.
Only a user decides when an automation is started, paused, stopped or archived."

- R1: whatever goes wrong with one run (its workflow not installed or not allowed, its inputs
  unreadable, a dispatch fault, its record missing) fails THAT run with a plain reason; the
  automation stays active and the next scheduled time tries again, with no command from anyone.
- R3: a controller run that nevertheless ENDED failed is brought back by the host
  (`revive_dead_controller`, `recover_stopped_automations`), armed for its NEXT scheduled time:
  never an immediate attempt, at most one attempt per scheduled time. Cancelled (a person's
  `cancel_run`), archived, paused and finished automations keep what a person set.
- A person's Restart (resume) of a failed automation still closes the run it died on, revives it
  from now, and applies an edit made while it was failed.
"""

from __future__ import annotations

import pytest

from automation_harness import Clock, at, automation_state, children, create, drive, make_runtime, make_stores, request
from abstractruntime.automations import apply_automation_command, create_automation, get_automation
from abstractruntime.automations import controller as controller_mod
from abstractruntime.automations.commands import REVIVED_BY_KEY, resumable, stopped_facts
from abstractruntime.automations.ledger import automation_records
from abstractruntime.automations.service import latest_occurrence
from abstractruntime.core.models import RunStatus
from abstractruntime.storage.artifacts import artifact_ref

# The remote CI runs `-m basic` (and a focused list): this file belongs to it.
pytestmark = pytest.mark.basic

STORES = ["json", "sqlite"]
HOURLY = {"source_id": "schedule", "source_version": 1, "config": {"start_at": "2026-01-01T00:00:00Z", "every": "1h"}}
RETRY3 = {"max_attempts": 3, "backoff": {"initial": "30s", "factor": 2, "max": "10m"}}
NOT_INSTALLED = ("This run could not start: its workflow (gone@1.0.0:gone) is no longer installed. "
                 "Edit the automation to choose a workflow that is installed.")
ECHO_TARGET = {"workflow_id": "echo", "bundle_ref": "fixtures@1.0.0", "flow_id": "echo", "input_data": {"prompt": "check memory"}}


@pytest.fixture
def env(tmp_path, monkeypatch, request):
    kind = getattr(request, "param", "json")
    run_store, ledger_store = make_stores(kind, tmp_path)
    return make_runtime(run_store, ledger_store), Clock(monkeypatch)


def cmd(runtime, aid, command_id, type_, now, payload=None):
    return apply_automation_command(runtime, automation_id=aid, command_id=command_id, type=f"automation.{type_}", payload=payload, now=now)


def completed(runtime, aid):
    return [r["payload"] for r in automation_records(runtime.ledger_store, aid, "automation.completed")]


def _create_on_missing_workflow(runtime, clock, **kw):
    return create(runtime, clock, workflow_id="gone@1.0.0:gone", trigger=HOURLY, **kw)


# --------------------------------------------------------------------- a run that cannot start


@pytest.mark.parametrize("env", STORES, indirect=True)
def test_a_missing_workflow_fails_that_run_and_the_next_time_tries_again(env):
    runtime, clock = env
    aid = _create_on_missing_workflow(runtime, clock, retry=RETRY3)  # retries are not used for it
    state = drive(runtime, aid)  # run 1 at 00:00 cannot start
    assert state.status == RunStatus.WAITING and state.waiting.until == "2026-01-01T01:00:00+00:00"  # armed
    assert get_automation(runtime.run_store, aid)["status"] == "active"
    [done] = completed(runtime, aid)
    assert (done["index"], done["status"], done["attempts"]) == (1, "failed", 1)
    assert done["error"] == NOT_INSTALLED  # clean: no "Effect failed after N attempts" wrapper
    assert done["attention"]["kind"] == "failure" and done["attention"]["body"] == NOT_INSTALLED
    assert names(runtime, aid, "automation.retry_scheduled") == []
    st = automation_state(runtime, aid)
    assert st["pending_occurrence"] is None and not st.get("paused") and "pause_cause" not in st
    # The next scheduled time tries again (and fails again: still not installed).
    at(runtime, clock, aid, "2026-01-01T01:00:00+00:00")
    assert [(d["index"], d["status"]) for d in completed(runtime, aid)] == [(1, "failed"), (2, "failed")]
    # The workflow is installed: the next scheduled run succeeds, with no command from anyone.
    from automation_harness import TARGETS

    runtime.workflow_registry.register(type(TARGETS["echo"])(workflow_id="gone@1.0.0:gone", entry_node="answer",
                                                             nodes=TARGETS["echo"].nodes))
    at(runtime, clock, aid, "2026-01-01T02:00:00+00:00")
    assert [d["status"] for d in completed(runtime, aid)] == ["failed", "failed", "completed"]
    assert get_automation(runtime.run_store, aid)["status"] == "active"
    assert names(runtime, aid, "automation.command_result") == []  # nobody did anything


def names(runtime, aid, *only):
    return [r["name"] for r in automation_records(runtime.ledger_store, aid, *only)]


@pytest.mark.parametrize("env", STORES, indirect=True)
def test_unreadable_inputs_fail_one_run_and_the_automation_stays_active(env, monkeypatch):
    """Inputs are frozen per occurrence: a missing input artifact dooms THAT run (no retry can
    heal it) but not the next one, which freezes its own."""
    runtime, clock = env
    dispatch = controller_mod.dispatch

    def dispatch_with_a_missing_input(turn):
        effect = dispatch(turn)
        effect.payload["vars"]["held"] = artifact_ref("gone-artifact")
        effect.payload["resolve_vars"] = ["held"]
        return effect

    monkeypatch.setattr(controller_mod, "dispatch", dispatch_with_a_missing_input)
    aid = create(runtime, clock, trigger=HOURLY, retry=RETRY3)
    state = drive(runtime, aid)
    assert state.status == RunStatus.WAITING and state.waiting.until == "2026-01-01T01:00:00+00:00"
    assert get_automation(runtime.run_store, aid)["status"] == "active"
    [done] = completed(runtime, aid)
    assert (done["status"], done["attempts"]) == ("failed", 1)
    # A plain sentence for the person; the raw text aside (`error_detail`).
    assert done["error"] == "This run's inputs could not be read."
    assert "start_subworkflow could not resolve" in done["error_detail"]
    assert automation_state(runtime, aid).get("pause_cause") is None


@pytest.mark.parametrize("env", STORES, indirect=True)
def test_a_dispatch_fault_fails_that_run_and_the_next_time_tries_again(env):
    """A dispatch that fails without a start-failure code (here: no workflow registry at all) is
    THAT run's failure (its retry setting applies); the automation stays active."""
    runtime, clock = env
    aid = create(runtime, clock, trigger=HOURLY, retry={"max_attempts": 1, "backoff": {"initial": "30s", "factor": 2, "max": "10m"}})
    registry = runtime.workflow_registry
    runtime.set_workflow_registry(None)
    state = drive(runtime, aid)
    assert state.status == RunStatus.WAITING and state.waiting.until == "2026-01-01T01:00:00+00:00"
    [done] = completed(runtime, aid)
    assert (done["status"], done["error"]) == ("failed", "This run could not be started.")
    assert "requires a workflow_registry" in done["error_detail"] and done["attention"]["kind"] == "failure"
    assert get_automation(runtime.run_store, aid)["status"] == "active"
    runtime.set_workflow_registry(registry)  # the host is fixed: the next scheduled run succeeds
    at(runtime, clock, aid, "2026-01-01T01:00:00+00:00")
    assert [d["status"] for d in completed(runtime, aid)] == ["failed", "completed"]


@pytest.mark.parametrize("env", STORES, indirect=True)
def test_a_run_whose_record_is_missing_after_dispatch_fails_that_run(env, monkeypatch):
    runtime, clock = env
    aid = create(runtime, clock, trigger=HOURLY, workflow_id="ask",
                 retry={"max_attempts": 1, "backoff": {"initial": "30s", "factor": 2, "max": "10m"}})
    drive(runtime, aid)  # run 1 waits on a person
    [child] = children(runtime, aid)
    real_load = runtime.run_store.load
    monkeypatch.setattr(runtime.run_store, "load", lambda rid: None if rid == child.run_id else real_load(rid))
    state = runtime.get_state(aid)
    runtime.resume(workflow=controller_mod_spec(), run_id=aid, wait_key=state.waiting.wait_key,
                   payload={"sub_run_id": child.run_id, "output": {}}, max_steps=0)
    state = drive(runtime, aid)
    [done] = completed(runtime, aid)
    assert (done["status"], done["error"]) == ("failed", "This run was started, but its record cannot be found.")
    assert state.status == RunStatus.WAITING and get_automation(runtime.run_store, aid)["status"] == "active"


def controller_mod_spec():
    from abstractruntime.automations.bundle import controller_workflow_spec

    return controller_workflow_spec()


# --------------------------------------------------------------------- a dead controller comes back

_dispatch = controller_mod.dispatch


def _dispatch_before_the_fix(turn):
    effect = _dispatch(turn)
    effect.payload.pop("_absorb_failure")  # fails loudly if the fix's opt-in is gone
    return effect


def _die_like_2026_11_07(runtime, clock, monkeypatch, *, aid=None, **kw):
    """A controller in the state the three automations died in: `failed` at `dispatch`, its
    pending occurrence `dispatched`, no child run (the dispatch effect itself failed)."""
    with monkeypatch.context() as m:
        m.setattr(controller_mod, "dispatch", _dispatch_before_the_fix)
        aid = aid or _create_on_missing_workflow(runtime, clock, **kw)
        state = drive(runtime, aid)
    assert state.status == RunStatus.FAILED and state.current_node == "dispatch"
    assert state.error == "Workflow 'gone@1.0.0:gone' not found in registry"
    pending = automation_state(runtime, aid)["pending_occurrence"]
    assert pending["phase"] == "dispatched" and runtime.run_store.load(pending["run_id"]) is None
    assert get_automation(runtime.run_store, aid)["status"] == "failed"
    return aid


@pytest.mark.parametrize("env", STORES, indirect=True)
def test_the_run_a_dead_controller_died_on_reads_failed_not_running(env, monkeypatch):
    from abstractruntime.automations import list_occurrences

    runtime, clock = env
    aid = _die_like_2026_11_07(runtime, clock, monkeypatch)
    [row] = list_occurrences(runtime, aid)["items"]
    assert (row["status"], row["not_started"]) == ("failed", True)
    assert row["error"] == "This run did not start because its flow is not installed."  # plain, typed cause
    assert row["error_detail"] == "Workflow 'gone@1.0.0:gone' not found in registry"  # the raw text, aside
    dispatched = [r for r in automation_records(runtime.ledger_store, aid, "automation.dispatched")][-1]["payload"]["at"]
    assert row["finished_at"] == dispatched
    latest = latest_occurrence(runtime, aid, user_turn=False)
    assert (latest["status"], latest["not_started"]) == ("failed", True)
    assert runtime.run_store.load(aid).status == RunStatus.FAILED  # a read: nothing written
    assert automation_state(runtime, aid)["pending_occurrence"]["phase"] == "dispatched"


@pytest.mark.parametrize("env", STORES, indirect=True)
def test_a_failed_automation_is_revised_then_resumed_from_now(env, monkeypatch):
    runtime, clock = env
    aid = _die_like_2026_11_07(runtime, clock, monkeypatch)
    # Edit first (choose an installed workflow), then turn it back on, at 05:10.
    clock.set("2026-01-01T05:10:00+00:00")
    assert cmd(runtime, aid, "fix", "revise", clock.now, {"changes": {"target": ECHO_TARGET}})["status"] == "applied"
    assert get_automation(runtime.run_store, aid)["status"] == "failed"  # still stopped until resumed
    assert cmd(runtime, aid, "on", "resume", clock.now) == {"status": "applied", "duplicate": False}

    # The run it died on is closed as failed, with the real reason, quietly (no attention item:
    # nobody is notified or mailed about a weeks-old run); nothing reads "running".
    [done] = completed(runtime, aid)
    assert (done["index"], done["status"]) == (1, "failed")
    assert done["error"] == "This run did not start because its flow is not installed." and done["attention"] is None
    assert done["error_detail"] == "Workflow 'gone@1.0.0:gone' not found in registry"
    assert automation_state(runtime, aid)["attention_seq"] == 0
    assert latest_occurrence(runtime, aid, user_turn=False)["status"] == "failed"
    detail = get_automation(runtime.run_store, aid)
    assert detail["status"] == "active" and detail["current_occurrence"] is None
    revived = runtime.run_store.load(aid)
    assert revived.status == RunStatus.RUNNING and revived.error is None

    # From now: the next tick is 06:00, the five missed ticks are not made up.
    state = drive(runtime, aid)
    assert state.status == RunStatus.WAITING and state.waiting.until == "2026-01-01T06:00:00+00:00"
    assert children(runtime, aid) == []
    assert [r["payload"]["next_fire_at"] for r in automation_records(runtime.ledger_store, aid, "automation.resumed")] == [
        "2026-01-01T06:00:00+00:00"
    ]
    # The revision chosen while failed runs.
    at(runtime, clock, aid, "2026-01-01T06:00:00+00:00")
    [child] = children(runtime, aid)
    assert child.workflow_id == "echo" and child.status == RunStatus.COMPLETED
    assert [d["status"] for d in completed(runtime, aid)] == ["failed", "completed"]
    # A replay of the resume is a duplicate and changes nothing.
    assert cmd(runtime, aid, "on", "resume", clock.now)["duplicate"] is True
    assert len(completed(runtime, aid)) == 2


@pytest.mark.parametrize("env", STORES, indirect=True)
def test_resume_without_an_edit_fails_one_run_and_stays_active(env, monkeypatch):
    runtime, clock = env
    aid = _die_like_2026_11_07(runtime, clock, monkeypatch, retry=RETRY3)
    clock.set("2026-01-01T00:30:00+00:00")
    assert cmd(runtime, aid, "on", "resume", clock.now)["status"] == "applied"
    assert drive(runtime, aid).waiting.until == "2026-01-01T01:00:00+00:00"
    state = at(runtime, clock, aid, "2026-01-01T01:00:00+00:00")  # still not installed: that run fails
    assert [(d["index"], d["status"], d["attempts"]) for d in completed(runtime, aid)] == [(1, "failed", 1), (2, "failed", 1)]
    assert get_automation(runtime.run_store, aid)["status"] == "active"  # never paused by a failure
    assert state.waiting.until == "2026-01-01T02:00:00+00:00"


@pytest.mark.parametrize("env", STORES, indirect=True)
def test_a_cancelled_controller_is_stopped_too(env, monkeypatch):
    runtime, clock = env
    aid = _die_like_2026_11_07(runtime, clock, monkeypatch)
    run = runtime.run_store.load(aid)
    run.status, run.error = RunStatus.CANCELLED, "Cancelled by a person"
    runtime.run_store.save(run)
    assert get_automation(runtime.run_store, aid)["status"] == "failed"
    assert resumable(runtime.run_store.load(aid), now=clock.now) is True
    assert cmd(runtime, aid, "e", "revise", clock.now, {"changes": {"target": ECHO_TARGET}})["status"] == "applied"
    assert cmd(runtime, aid, "on", "resume", clock.now)["status"] == "applied"
    assert runtime.run_store.load(aid).status == RunStatus.RUNNING


@pytest.mark.parametrize("env", STORES, indirect=True)
def test_what_a_failed_and_a_completed_automation_still_refuse(env, monkeypatch):
    runtime, clock = env
    aid = _die_like_2026_11_07(runtime, clock, monkeypatch)
    for type_ in ("pause", "run_now"):
        assert cmd(runtime, aid, f"x-{type_}", type_, clock.now)["status"] == "rejected"
    assert cmd(runtime, aid, "arch", "archive", clock.now)["status"] == "applied"
    assert cmd(runtime, aid, "on", "resume", clock.now)["status"] == "rejected"  # archived: unarchive first
    assert cmd(runtime, aid, "un", "unarchive", clock.now)["status"] == "applied"
    assert get_automation(runtime.run_store, aid)["status"] == "failed"  # the archive mark only
    assert cmd(runtime, aid, "on2", "resume", clock.now)["status"] == "applied"
    assert get_automation(runtime.run_store, aid)["status"] == "active"
    # A completed (exhausted) automation still cannot be revised or resumed.
    once = create(runtime, clock, trigger={"source_id": "schedule", "source_version": 1, "config": {"start_at": "2026-01-01T00:00:00Z"}})
    assert drive(runtime, once).status == RunStatus.COMPLETED
    assert cmd(runtime, once, "r", "resume", clock.now)["status"] == "rejected"
    assert cmd(runtime, once, "e", "revise", clock.now, {"changes": {"title": "x"}})["status"] == "rejected"


@pytest.mark.parametrize("env", STORES, indirect=True)
def test_the_failed_reason_and_what_can_be_resumed(env, monkeypatch):
    runtime, clock = env
    aid = _die_like_2026_11_07(runtime, clock, monkeypatch)
    dead = runtime.run_store.load(aid)
    raw = "Workflow 'gone@1.0.0:gone' not found in registry"
    assert stopped_facts(dead, workflow_registry=runtime.workflow_registry, run_store=runtime.run_store) == {
        "at": dead.updated_at, "run_index": 1, "run_started": False, "cause": "flow_not_installed", "detail": raw}
    assert resumable(dead, now=clock.now) is True
    # No registry to ask: no cause (the error text is never classified).
    assert stopped_facts(dead, workflow_registry=None)["cause"] is None
    # A child run that exists means the run DID start: the missing flow is not blamed.
    pending = automation_state(runtime, aid)["pending_occurrence"]
    child = runtime.run_store.load(aid)
    child.run_id, child.parent_run_id = pending["run_id"], aid
    runtime.run_store.save(child)
    facts = stopped_facts(dead, workflow_registry=runtime.workflow_registry, run_store=runtime.run_store)
    assert (facts["cause"], facts["run_started"]) == (None, True)


@pytest.mark.parametrize("env", STORES, indirect=True)
def test_an_exhausted_one_shot_is_not_resumable(env, monkeypatch):
    runtime, clock = env
    once = {"source_id": "schedule", "source_version": 1, "config": {"start_at": "2026-01-01T00:00:00Z"}}
    with monkeypatch.context() as m:
        m.setattr(controller_mod, "dispatch", _dispatch_before_the_fix)
        one = create(runtime, clock, workflow_id="gone@1.0.0:gone", trigger=once)
        assert drive(runtime, one).status == RunStatus.FAILED
    assert resumable(runtime.run_store.load(one), now=clock.now) is False
    assert cmd(runtime, one, "on", "resume", clock.now)["status"] == "rejected"
    assert get_automation(runtime.run_store, one)["status"] == "failed"


@pytest.mark.parametrize("env", STORES, indirect=True)
def test_a_one_shot_definition_whose_only_run_is_stranded_is_not_resumable(env, monkeypatch):
    """A one-shot (a wake) whose only occurrence was admitted: closing that run ends it, and
    running it again would make up a past run. Not resumable; it can be archived."""
    runtime, clock = env
    req = request(workflow_id="gone@1.0.0:gone", trigger=HOURLY)
    req["one_shot"] = True
    aid, _ = create_automation(runtime, req, now=clock.now)
    _die_like_2026_11_07(runtime, clock, monkeypatch, aid=aid)
    assert resumable(runtime.run_store.load(aid), now=clock.now) is False
    assert cmd(runtime, aid, "on", "resume", clock.now)["status"] == "rejected"
    assert runtime.run_store.load(aid).status == RunStatus.FAILED


@pytest.mark.parametrize("env", STORES, indirect=True)
def test_a_retried_old_resume_never_revives_a_later_failure(env, monkeypatch):
    runtime, clock = env
    aid = _die_like_2026_11_07(runtime, clock, monkeypatch)
    clock.set("2026-01-01T00:30:00+00:00")
    assert cmd(runtime, aid, "fix", "revise", clock.now, {"changes": {"target": ECHO_TARGET}})["status"] == "applied"
    assert cmd(runtime, aid, "on", "resume", clock.now)["status"] == "applied"
    assert automation_state(runtime, aid)[REVIVED_BY_KEY] == ["on"]
    # It dies again with NO decision in between (a host fault before anything is recorded).
    run = runtime.run_store.load(aid)
    run.status, run.error = RunStatus.FAILED, "a later host fault"
    runtime.run_store.save(run)
    assert cmd(runtime, aid, "on", "resume", clock.now)["duplicate"] is True
    assert runtime.run_store.load(aid).status == RunStatus.FAILED  # the old command revived nothing
    # And after decisions in between: still nothing.
    assert cmd(runtime, aid, "on-2", "resume", clock.now)["status"] == "applied"
    drive(runtime, aid)
    with monkeypatch.context() as m:
        m.setattr(controller_mod, "dispatch", _dispatch_before_the_fix)
        runtime.workflow_registry.unregister("echo")
        assert at(runtime, clock, aid, "2026-01-01T01:00:00+00:00").status == RunStatus.FAILED
    for old in ("on", "on-2"):
        assert cmd(runtime, aid, old, "resume", clock.now)["duplicate"] is True
        assert runtime.run_store.load(aid).status == RunStatus.FAILED
    assert cmd(runtime, aid, "on-3", "resume", clock.now)["status"] == "applied"  # a new one does
    assert runtime.run_store.load(aid).status == RunStatus.RUNNING


@pytest.mark.parametrize("env", STORES, indirect=True)
def test_a_crash_between_the_close_and_the_revival_is_finished_by_the_replay(env, monkeypatch, tmp_path):
    runtime, clock = env
    aid = _die_like_2026_11_07(runtime, clock, monkeypatch)
    real_save = runtime.run_store.save

    def crash_on_the_revival(run):
        if run.run_id == aid and run.status == RunStatus.RUNNING:
            raise RuntimeError("crash before the revival is saved")
        return real_save(run)

    with monkeypatch.context() as m:
        m.setattr(runtime.run_store, "save", crash_on_the_revival)
        with pytest.raises(RuntimeError, match="crash before the revival"):
            cmd(runtime, aid, "on", "resume", clock.now)
    # What survives the crash is what the stores hold: read them with fresh store objects.
    kind = "json" if "Json" in type(runtime.run_store).__name__ else "sqlite"
    runtime = make_runtime(*make_stores(kind, tmp_path))
    assert runtime.run_store.load(aid).status == RunStatus.FAILED
    assert [d["status"] for d in completed(runtime, aid)] == ["failed"]  # the close was recorded
    assert cmd(runtime, aid, "on", "resume", clock.now)["duplicate"] is True  # the replay revives
    assert runtime.run_store.load(aid).status == RunStatus.RUNNING
    assert len(completed(runtime, aid)) == 1


# --------------------------------------------------------------------- the run's own task (row `task`)


@pytest.mark.parametrize("env", STORES, indirect=True)
def test_each_run_serves_its_own_task_without_the_trigger_line(env):
    from abstractruntime.automations import list_occurrences

    runtime, clock = env
    aid = create(runtime, clock, trigger=HOURLY, input_data={"prompt": "first task"})
    drive(runtime, aid)  # run 1 under revision 1
    changed = {**ECHO_TARGET, "input_data": {"prompt": "today's task"}}
    assert cmd(runtime, aid, "t", "revise", clock.now, {"changes": {"target": changed}})["status"] == "applied"
    at(runtime, clock, aid, "2026-01-01T01:00:00+00:00")  # run 2 under revision 2
    rows = {r["index"]: r for r in list_occurrences(runtime, aid)["items"]}
    assert rows[1]["task"] == "first task" and rows[2]["task"] == "today's task"
    assert rows[1]["user_turn"].startswith("[Trigger schedule@1 · occurrence 1") and rows[1]["user_turn"].endswith("\nfirst task")
    assert latest_occurrence(runtime, aid)["task"] == "today's task"
    # The newest run predates an edit: still its own task.
    assert cmd(runtime, aid, "t2", "revise", clock.now, {"changes": {"title": "renamed"}})["status"] == "applied"
    assert latest_occurrence(runtime, aid)["task"] == "today's task"


@pytest.mark.parametrize("env", STORES, indirect=True)
def test_a_run_without_a_task_serves_an_empty_task(env):
    from abstractruntime.automations import list_occurrences

    runtime, clock = env
    aid = create(runtime, clock, trigger=HOURLY, input_data={"max_items": 5})  # an event-only target: no prompt
    drive(runtime, aid)
    [row] = list_occurrences(runtime, aid)["items"]
    assert row["task"] == "" and latest_occurrence(runtime, aid)["task"] == ""
