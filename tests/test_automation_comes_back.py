"""A dead automation controller comes back by itself (operator ruling 2026-11-28, R3).

"It's not because it fails that it's not an automation anymore." A controller run that ENDED
failed (a crash, a host fault, an effect that was not absorbed) is brought back by the host, as a
live automation is after downtime: re-armed from its DEATH, so one time missed while it was dead
runs once (missed times coalesce, never a replay of each), then its normal times; at most one
attempt per scheduled time. What it was doing is settled so a person sees it. What a person set
stays: paused, archived, cancelled (`cancel_run`), a finished schedule.

`runner_tick` plays the gateway runner: a tick that raises marks the controller failed (as the
runner's tick-exception handler does) and then calls `revive_dead_controller`.
"""

from __future__ import annotations

import pytest

from automation_harness import TARGETS, Clock, automation_state, children, create, drive, make_runtime, make_stores, wake
from abstractruntime.automations import apply_automation_command, get_automation
from abstractruntime.automations import controller as controller_mod
from abstractruntime.automations.commands import recover_stopped_automations, revive_dead_controller
from abstractruntime.automations.ledger import automation_records
from abstractruntime.automations.service import latest_occurrence
from abstractruntime.core.models import RunStatus

# The remote CI runs `-m basic` (and a focused list): this file belongs to it.
pytestmark = pytest.mark.basic

STORES = ["json", "sqlite"]
HOURLY = {"source_id": "schedule", "source_version": 1, "config": {"start_at": "2026-01-01T00:00:00Z", "every": "1h"}}
ONE_TRY = {"max_attempts": 1, "backoff": {"initial": "30s", "factor": 2, "max": "10m"}}

DAILY = {"source_id": "schedule", "source_version": 1, "config": {"start_at": "2026-01-01T00:00:00Z", "every": "24h"}}
ONCE_AT_2 = {"source_id": "schedule", "source_version": 1, "config": {"start_at": "2026-01-01T02:00:00Z"}}


@pytest.fixture
def env(tmp_path, monkeypatch, request):
    kind = getattr(request, "param", "json")
    run_store, ledger_store = make_stores(kind, tmp_path)
    return make_runtime(run_store, ledger_store), Clock(monkeypatch)


def cmd(runtime, aid, command_id, type_, now, payload=None):
    return apply_automation_command(runtime, automation_id=aid, command_id=command_id, type=f"automation.{type_}", payload=payload, now=now)


def completed(runtime, aid):
    return [r["payload"] for r in automation_records(runtime.ledger_store, aid, "automation.completed")]


def names(runtime, aid, *only):
    return [r["name"] for r in automation_records(runtime.ledger_store, aid, *only)]


def runner_tick(runtime, aid, now):
    """What the gateway runner does with one tick of a controller: a tick that raises is marked
    failed (its tick-exception handler); then, whichever way the controller ended `failed` (that,
    or an effect that failed without raising), it is brought back (`revive_dead_controller`)."""
    try:
        state = drive(runtime, aid)
    except Exception as exc:  # noqa: BLE001 - the runner's tick-exception handler
        run = runtime.run_store.load(aid)
        run.status, run.error, run.updated_at = RunStatus.FAILED, f"{type(exc).__name__}: {exc}", now
        runtime.run_store.save(run)
        state = run
    if state.status == RunStatus.FAILED:
        run = runtime.run_store.load(aid)
        run.updated_at = now  # the death time, on the test's clock (the runtime stamps real time)
        runtime.run_store.save(run)
        revive_dead_controller(runtime, aid, now=now)
        state = runtime.run_store.load(aid)
    return state


_dispatch = controller_mod.dispatch


def _dispatch_before_the_fix(turn):
    effect = _dispatch(turn)
    effect.payload.pop("_absorb_failure")  # fails loudly if the fix's opt-in is gone
    return effect


def _die_like_2026_11_07(runtime, clock, monkeypatch, **kw):
    """The shape of the records that died on 2026-11-07: `failed` at `dispatch`, the pending run
    `dispatched` with no child (its workflow was not installed and the effect was not absorbed)."""
    with monkeypatch.context() as m:
        m.setattr(controller_mod, "dispatch", _dispatch_before_the_fix)
        aid = create(runtime, clock, workflow_id="gone@1.0.0:gone", trigger=kw.pop("trigger", HOURLY), **kw)
        state = drive(runtime, aid)
    state.updated_at = clock.now  # the death time, on the test's clock (the runtime stamps real time)
    runtime.run_store.save(state)
    assert state.status == RunStatus.FAILED and state.current_node == "dispatch"
    assert get_automation(runtime.run_store, aid)["status"] == "failed"
    return aid


def _install_gone(runtime):
    runtime.workflow_registry.register(type(TARGETS["echo"])(workflow_id="gone@1.0.0:gone", entry_node="answer",
                                                             nodes=TARGETS["echo"].nodes))


def _kill(runtime, aid, at, error="RuntimeError: the computer crashed"):
    """A controller that dies while it is only waiting (a host fault at `at`)."""
    run = runtime.run_store.load(aid)
    run.status, run.error, run.updated_at, run.waiting = RunStatus.FAILED, error, at, None
    runtime.run_store.save(run)


@pytest.mark.parametrize("env", STORES, indirect=True)
def test_the_runner_start_brings_back_a_dead_controller_with_one_catch_up_run(env, monkeypatch):
    runtime, clock = env
    aid = _die_like_2026_11_07(runtime, clock, monkeypatch)  # died at 00:00 starting run 1
    admitted_before = len(names(runtime, aid, "automation.admitted"))
    clock.set("2026-01-01T05:10:00+00:00")
    assert recover_stopped_automations(runtime, now=clock.now) == [aid]

    run = runtime.run_store.load(aid)
    # Re-armed from the death: the 01:00 time was missed while dead, so it is due at once (one catch-up).
    assert run.status == RunStatus.WAITING and run.waiting.until == "2026-01-01T01:00:00+00:00"
    detail = get_automation(runtime.run_store, aid)
    assert detail["status"] == "active" and detail["current_occurrence"] is None
    # The run it died on is shown failed, quietly, never started, a plain reason and the raw error aside.
    [done] = completed(runtime, aid)
    assert (done["index"], done["status"], done["attention"], done["not_started"]) == (1, "failed", None, True)
    assert done["error"] == "This run did not start because its flow is not installed."
    assert done["error_detail"].endswith("Workflow 'gone@1.0.0:gone' not found in registry")
    assert latest_occurrence(runtime, aid, user_turn=False)["status"] == "failed"
    # Nothing ran at recovery time itself; calling it again changes nothing.
    assert children(runtime, aid) == [] and len(names(runtime, aid, "automation.admitted")) == admitted_before
    assert recover_stopped_automations(runtime, now=clock.now) == []
    # The runner sees the time is due: ONE catch-up run for 01:00..05:00, then its normal 06:00.
    _install_gone(runtime)
    wake(runtime, aid)
    state = drive(runtime, aid)
    assert [d["status"] for d in completed(runtime, aid)] == ["failed", "completed"] and len(children(runtime, aid)) == 1
    assert state.waiting.until == "2026-01-01T06:00:00+00:00"
    assert names(runtime, aid, "automation.command_result") == []  # nobody did anything


@pytest.mark.parametrize("env", STORES, indirect=True)
def test_a_daily_automation_dead_for_three_weeks_runs_once_then_its_normal_time(env):
    runtime, clock = env
    aid = create(runtime, clock, trigger=DAILY)
    drive(runtime, aid)  # run 1 at 2026-01-01 00:00, parked until the 2nd
    _kill(runtime, aid, "2026-01-01T03:00:00+00:00")
    clock.set("2026-01-22T12:00:00+00:00")
    assert recover_stopped_automations(runtime, now=clock.now) == [aid]
    assert completed(runtime, aid)[-1]["status"] == "completed"  # nothing was due at the death: no failed run
    wake(runtime, aid)
    state = drive(runtime, aid)
    assert [d["status"] for d in completed(runtime, aid)] == ["completed", "completed"]  # ONE catch-up, not 21
    assert len(children(runtime, aid)) == 2 and state.waiting.until == "2026-01-23T00:00:00+00:00"


@pytest.mark.parametrize("env", STORES, indirect=True)
def test_a_one_shot_that_died_before_its_time_still_runs_once(env):
    """Agent wakes and reminders are one-shots: one that died before its time must still fire
    (late, like its live twin after downtime), never end finished without running."""
    runtime, clock = env
    dead = create(runtime, clock, trigger=ONCE_AT_2)
    twin = create(runtime, clock, trigger=ONCE_AT_2)
    for aid in (dead, twin):
        assert drive(runtime, aid).waiting.until == "2026-01-01T02:00:00+00:00"
    _kill(runtime, dead, "2026-01-01T00:30:00+00:00")
    clock.set("2026-01-01T03:00:00+00:00")
    assert recover_stopped_automations(runtime, now=clock.now) == [dead]
    for aid in (dead, twin):
        wake(runtime, aid)
        assert drive(runtime, aid).status == RunStatus.COMPLETED
        assert [d["status"] for d in completed(runtime, aid)] == ["completed"] and len(children(runtime, aid)) == 1


@pytest.mark.parametrize("env", STORES, indirect=True)
def test_a_controller_that_dies_at_every_attempt_makes_one_attempt_per_scheduled_time(env, monkeypatch):
    runtime, clock = env
    attempts = []
    real_admit = controller_mod.admit

    def dying_admit(turn):  # a kept site: a broken controller invariant, every time
        attempts.append(turn.now)
        raise controller_mod.ControllerSeamError("trigger wait kind 'weird' is not supported by the v1 controller")

    aid = create(runtime, clock, trigger=HOURLY, retry=ONE_TRY)
    monkeypatch.setattr(controller_mod, "admit", dying_admit)
    state = runner_tick(runtime, aid, clock.now)  # 00:00: one attempt, it dies, it comes back
    assert attempts == ["2026-01-01T00:00:00+00:00"]
    assert state.status == RunStatus.WAITING and state.waiting.until == "2026-01-01T01:00:00+00:00"
    for hour in (1, 2, 3):
        # Between two scheduled times nothing happens, however often the runner looks.
        clock.set(f"2026-01-01T0{hour - 1}:30:00+00:00")
        runner_tick(runtime, aid, clock.now)
        assert len(attempts) == hour and get_automation(runtime.run_store, aid)["status"] == "active"
        clock.set(f"2026-01-01T0{hour}:00:00+00:00")
        wake(runtime, aid)
        state = runner_tick(runtime, aid, clock.now)
        assert len(attempts) == hour + 1 and state.waiting.until == f"2026-01-01T0{hour + 1}:00:00+00:00"
    assert len(names(runtime, aid, "automation.recovered")) == 4  # one per death
    # A person sees each attempt: one failed run per death, never started, with its attention item.
    runs = completed(runtime, aid)
    assert [(d["index"], d["status"], d["not_started"]) for d in runs] == [(i, "failed", True) for i in (1, 2, 3, 4)]
    assert all(d["attention"]["kind"] == "failure" and d["error"] == "This run could not start because of a problem on this computer."
               and "not supported by the v1 controller" in d["error_detail"] for d in runs)
    assert latest_occurrence(runtime, aid, user_turn=False)["status"] == "failed"
    monkeypatch.setattr(controller_mod, "admit", real_admit)  # healed: the next time runs
    clock.set("2026-01-01T04:00:00+00:00")
    wake(runtime, aid)
    runner_tick(runtime, aid, clock.now)
    assert [d["status"] for d in completed(runtime, aid)][-1] == "completed" and len(children(runtime, aid)) == 1


@pytest.mark.parametrize("env", STORES, indirect=True)
def test_a_controller_whose_dispatch_effect_fails_without_raising_tries_once_per_scheduled_time(env, monkeypatch):
    """The 2026-11-07 shape: the dispatch effect is not absorbed and fails (its workflow is not
    installed): the runtime ends the controller `failed`, no exception. The runner's post-tick
    check brings it back; one attempt per scheduled time (the death at T re-arms after T)."""
    runtime, clock = env
    dispatched = []

    def unabsorbed_dispatch(turn):
        effect = _dispatch_before_the_fix(turn)
        dispatched.append(turn.now)
        return effect

    monkeypatch.setattr(controller_mod, "dispatch", unabsorbed_dispatch)
    aid = create(runtime, clock, workflow_id="gone@1.0.0:gone", trigger=HOURLY)
    state = runner_tick(runtime, aid, clock.now)
    assert len(dispatched) == 1 and state.status == RunStatus.WAITING and state.waiting.until == "2026-01-01T01:00:00+00:00"
    for hour in (1, 2):
        clock.set(f"2026-01-01T0{hour - 1}:30:00+00:00")
        runner_tick(runtime, aid, clock.now)
        assert len(dispatched) == hour and get_automation(runtime.run_store, aid)["status"] == "active"
        clock.set(f"2026-01-01T0{hour}:00:00+00:00")
        wake(runtime, aid)
        state = runner_tick(runtime, aid, clock.now)
        assert len(dispatched) == hour + 1 and state.waiting.until == f"2026-01-01T0{hour + 1}:00:00+00:00"
    assert [(d["index"], d["status"]) for d in completed(runtime, aid)] == [(1, "failed"), (2, "failed"), (3, "failed")]
    assert children(runtime, aid) == []


@pytest.mark.parametrize("env", STORES, indirect=True)
def test_a_run_still_going_when_the_controller_died_is_followed_to_its_end(env):
    runtime, clock = env
    aid = create(runtime, clock, workflow_id="ask", trigger=HOURLY)
    drive(runtime, aid)  # run 1 waits on a person: the controller waits on that run
    [child] = children(runtime, aid)
    _kill(runtime, aid, "2026-01-01T00:10:00+00:00")
    clock.set("2026-01-01T00:20:00+00:00")
    assert recover_stopped_automations(runtime, now=clock.now) == [aid]
    run = runtime.run_store.load(aid)
    assert run.status == RunStatus.WAITING and run.waiting.wait_key == f"subworkflow:{child.run_id}"  # waits for it again
    assert get_automation(runtime.run_store, aid)["current_occurrence"]["status"] == "running" and completed(runtime, aid) == []
    # The run ends (the person answers): the host resumes the waiting parent, as for any sub-workflow.
    child_state = runtime.get_state(child.run_id)
    runtime.resume(workflow=TARGETS["ask"], run_id=child.run_id, wait_key=child_state.waiting.wait_key, payload={"answer": "yes"})
    runtime.tick(workflow=TARGETS["ask"], run_id=child.run_id)
    done_child = runtime.get_state(child.run_id)
    assert done_child.status == RunStatus.COMPLETED
    from abstractruntime.automations.bundle import controller_workflow_spec

    runtime.resume(workflow=controller_workflow_spec(), run_id=aid, wait_key=f"subworkflow:{child.run_id}",
                   payload={"sub_run_id": child.run_id, "output": done_child.output}, max_steps=0)
    state = drive(runtime, aid)
    assert [d["status"] for d in completed(runtime, aid)] == ["completed"]
    assert get_automation(runtime.run_store, aid)["current_occurrence"] is None and state.waiting.until == "2026-01-01T01:00:00+00:00"


@pytest.mark.parametrize("env", STORES, indirect=True)
def test_a_run_that_finished_while_the_controller_was_dead_is_closed_from_its_real_outcome(env):
    runtime, clock = env
    aid = create(runtime, clock, workflow_id="ask", trigger=HOURLY)
    drive(runtime, aid)
    [child] = children(runtime, aid)
    _kill(runtime, aid, "2026-01-01T00:10:00+00:00")
    child_state = runtime.get_state(child.run_id)
    runtime.resume(workflow=TARGETS["ask"], run_id=child.run_id, wait_key=child_state.waiting.wait_key, payload={"answer": "yes"})
    runtime.tick(workflow=TARGETS["ask"], run_id=child.run_id)  # it finishes while the controller is dead
    clock.set("2026-01-01T00:20:00+00:00")
    assert recover_stopped_automations(runtime, now=clock.now) == [aid]
    [done] = completed(runtime, aid)
    assert (done["index"], done["status"]) == (1, "completed")
    run = runtime.run_store.load(aid)
    assert run.status == RunStatus.WAITING and run.waiting.until == "2026-01-01T01:00:00+00:00"


@pytest.mark.parametrize("env", STORES, indirect=True)
def test_the_recovery_is_keyed_by_the_death_so_a_replay_re_arms_once(env):
    runtime, clock = env
    aid = create(runtime, clock, trigger=HOURLY)
    drive(runtime, aid)
    _kill(runtime, aid, "2026-01-01T00:10:00+00:00")
    assert revive_dead_controller(runtime, aid, now="2026-01-01T00:20:00+00:00") is True
    # A crash right after the decision, before the revival was saved: the same death is seen again.
    _kill(runtime, aid, "2026-01-01T00:10:00+00:00")
    assert revive_dead_controller(runtime, aid, now="2026-01-01T00:40:00+00:00") is True
    assert len(names(runtime, aid, "automation.recovered")) == 1
    # A NEW death is a new recovery.
    _kill(runtime, aid, "2026-01-01T00:50:00+00:00")
    assert revive_dead_controller(runtime, aid, now="2026-01-01T00:55:00+00:00") is True
    assert len(names(runtime, aid, "automation.recovered")) == 2


@pytest.mark.parametrize("env", STORES, indirect=True)
def test_the_revival_reads_the_trigger_like_the_wait_node(env, monkeypatch):
    """`exhausted` ends the automation (completed); an unknown wait kind is a broken controller
    invariant: it raises (never a silent wait with no deadline)."""
    from abstractruntime.triggers.registry import get_trigger_adapter

    runtime, clock = env
    finished = create(runtime, clock, trigger=HOURLY)
    drive(runtime, finished)
    weird = create(runtime, clock, trigger=HOURLY)
    drive(runtime, weird)
    adapter_type = type(get_trigger_adapter("schedule", 1))
    real_prepare = adapter_type.prepare
    _kill(runtime, finished, "2026-01-01T00:10:00+00:00")
    _kill(runtime, weird, "2026-01-01T00:10:00+00:00")
    monkeypatch.setattr(adapter_type, "prepare", lambda self, *a, **k: {"kind": "exhausted"})
    assert revive_dead_controller(runtime, finished, now="2026-01-01T00:20:00+00:00") is True
    assert runtime.run_store.load(finished).status == RunStatus.COMPLETED
    monkeypatch.setattr(adapter_type, "prepare", lambda self, *a, **k: {"kind": "weird"})
    with pytest.raises(controller_mod.ControllerSeamError, match="'weird' is not supported"):
        revive_dead_controller(runtime, weird, now="2026-01-01T00:20:00+00:00")
    monkeypatch.setattr(adapter_type, "prepare", real_prepare)


@pytest.mark.parametrize("env", STORES, indirect=True)
def test_what_a_person_set_stays(env, monkeypatch):
    runtime, clock = env
    # Paused and alive: untouched.
    paused = create(runtime, clock, trigger=HOURLY)
    drive(runtime, paused)
    assert cmd(runtime, paused, "p", "pause", clock.now)["status"] == "applied"
    drive(runtime, paused)
    before = runtime.run_store.load(paused)
    # Cancelled by a person (`cancel_run`): never brought back.
    stopped = create(runtime, clock, trigger=HOURLY)
    drive(runtime, stopped)
    runtime.cancel_run(stopped, reason="stopped by me", cancelled_by="command")
    # Dead, then archived by a person: stays archived (not revived).
    archived = _die_like_2026_11_07(runtime, clock, monkeypatch)
    assert cmd(runtime, archived, "a", "archive", clock.now)["status"] == "applied"
    # Dead while paused: brought back, still paused (parked without a deadline).
    dead_paused = create(runtime, clock, workflow_id="gone@1.0.0:gone", trigger=HOURLY)
    drive(runtime, dead_paused)
    assert cmd(runtime, dead_paused, "p2", "pause", clock.now)["status"] == "applied"
    with monkeypatch.context() as m:
        m.setattr(controller_mod, "dispatch", _dispatch_before_the_fix)
        assert cmd(runtime, dead_paused, "r", "run_now", clock.now)["status"] == "applied"
        assert drive(runtime, dead_paused).status == RunStatus.FAILED
    # Dead on the only time of a one-shot schedule: it ends finished, never re-run.
    once = _die_like_2026_11_07(runtime, clock, monkeypatch,
                                trigger={"source_id": "schedule", "source_version": 1, "config": {"start_at": "2026-01-01T00:00:00Z"}})

    clock.set("2026-01-01T00:20:00+00:00")
    assert sorted(recover_stopped_automations(runtime, now=clock.now)) == sorted([dead_paused, once])
    after = runtime.run_store.load(paused)
    assert (after.status, after.waiting.until, after.updated_at) == (before.status, before.waiting.until, before.updated_at)
    assert runtime.run_store.load(stopped).status == RunStatus.CANCELLED
    assert revive_dead_controller(runtime, stopped, now=clock.now) is False  # even when asked directly
    assert runtime.run_store.load(stopped).status == RunStatus.CANCELLED
    assert runtime.run_store.load(archived).status == RunStatus.FAILED
    assert revive_dead_controller(runtime, archived, now=clock.now) is False
    assert get_automation(runtime.run_store, archived)["status"] == "archived"
    revived = runtime.run_store.load(dead_paused)
    assert revived.status == RunStatus.WAITING and revived.waiting.until is None
    assert get_automation(runtime.run_store, dead_paused)["status"] == "paused"
    assert runtime.run_store.load(once).status == RunStatus.COMPLETED
    assert [d["status"] for d in completed(runtime, once)] == ["failed"] and children(runtime, once) == []
    assert automation_state(runtime, once)["exhausted"] is True


def _die_at_a_due_time(runtime, clock, monkeypatch, aid):
    """Its admit raises at the due time (a broken invariant): the runner marks it failed."""
    def dying_admit(turn):
        raise controller_mod.ControllerSeamError("trigger wait kind 'weird' is not supported by the v1 controller")

    with monkeypatch.context() as m:
        m.setattr(controller_mod, "admit", dying_admit)
        with pytest.raises(controller_mod.ControllerSeamError):
            drive(runtime, aid)
    _kill(runtime, aid, clock.now, error="ControllerSeamError: trigger wait kind 'weird' is not supported by the v1 controller")


@pytest.mark.parametrize("env", STORES, indirect=True)
def test_a_death_found_at_start_up_is_recorded_quietly_one_seen_while_running_notifies(env, monkeypatch):
    runtime, clock = env
    at_start = create(runtime, clock, trigger=HOURLY)
    _die_at_a_due_time(runtime, clock, monkeypatch, at_start)
    running = create(runtime, clock, trigger=HOURLY)
    _die_at_a_due_time(runtime, clock, monkeypatch, running)
    # (b) found when the runner starts (maybe weeks old): the failed run raises no attention item.
    assert sorted(recover_stopped_automations(runtime, now="2026-01-03T00:00:00+00:00")) == sorted([at_start, running])
    [quiet] = completed(runtime, at_start)
    assert (quiet["status"], quiet["not_started"], quiet["attention"]) == ("failed", True, None)
    # (a) seen by the runner right after the tick: it notifies like any failed run.
    other = create(runtime, clock, trigger=HOURLY)
    _die_at_a_due_time(runtime, clock, monkeypatch, other)
    assert revive_dead_controller(runtime, other, now=clock.now) is True
    [loud] = completed(runtime, other)
    assert loud["attention"]["kind"] == "failure" and loud["not_started"] is True


@pytest.mark.parametrize("env", STORES, indirect=True)
def test_a_crash_between_the_failed_run_and_the_recovery_records_one_run(env, monkeypatch):
    from abstractruntime.automations import commands as commands_mod

    runtime, clock = env
    aid = create(runtime, clock, trigger=HOURLY)
    _die_at_a_due_time(runtime, clock, monkeypatch, aid)
    real_commit = commands_mod.commit_decision

    def crash_before_the_recovery(run, **kw):
        if kw.get("name") == "automation.recovered":
            raise RuntimeError("crash after the failed run, before the recovery")
        return real_commit(run, **kw)

    with monkeypatch.context() as m:
        m.setattr(commands_mod, "commit_decision", crash_before_the_recovery)
        with pytest.raises(RuntimeError, match="crash after the failed run"):
            revive_dead_controller(runtime, aid, now=clock.now)
    assert [d["status"] for d in completed(runtime, aid)] == ["failed"]
    # The next start sees the same death again: no second failed run for it.
    assert revive_dead_controller(runtime, aid, now="2026-01-01T00:05:00+00:00") is True
    assert [(d["index"], d["status"]) for d in completed(runtime, aid)] == [(1, "failed")]
    assert len(names(runtime, aid, "automation.recovered")) == 1
