"""JsonFileRunStore scan memo (2026-07-15, entity's measured incident).

The gateway runner polls `list_runs(status=...)` ~3x per 0.25s; at 3,241 run
files the 512-entry RunState LRU could not cover the directory, so every
poll re-parsed ~2.7k multi-MB, mostly TERMINAL files — one worker thread
pegged ~98% CPU in json.loads, taxing every endpoint through the GIL
(commons c2394/c2431). The memo holds only the small index fields scans
filter on (never vars), covers the whole directory, and is mtime-validated
per use. These pins hold:

- warm scans parse NOTHING for unchanged files (the incident's fix);
- external writes (mtime change) are seen — cross-process freshness intact;
- unparseable files are tombstoned by mtime, not re-parsed every poll;
- delete purges the memo; filters behave identically through the memo;
- list_run_index rows keep their exact shape without full loads;
- the scheduler's due-scan stays correct through the memo.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from abstractruntime.core.models import RunState, RunStatus, WaitReason, WaitState
from abstractruntime.storage.json_files import JsonFileRunStore


def _mk_run(store: JsonFileRunStore, *, status: RunStatus = RunStatus.COMPLETED, waiting: Any = None, workflow_id: str = "wf", fat: bool = False) -> RunState:
    run = RunState.new(workflow_id=workflow_id, entry_node="n", vars={"blob": "x" * 50_000} if fat else {})
    run.status = status
    run.waiting = waiting
    store.save(run)
    return run


def _count_loads(store: JsonFileRunStore, monkeypatch) -> dict:
    counter = {"n": 0}
    original = store._load_from_path

    def counting(p: Path):
        counter["n"] += 1
        return original(p)

    monkeypatch.setattr(store, "_load_from_path", counting)
    return counter


def test_warm_scans_never_reparse_unchanged_files(tmp_path: Path, monkeypatch) -> None:
    store = JsonFileRunStore(tmp_path, run_cache_max=4)  # LRU far smaller than the dir — the incident shape
    for _ in range(20):
        _mk_run(store, status=RunStatus.COMPLETED, fat=True)
    running = _mk_run(store, status=RunStatus.RUNNING)

    # Cold store (fresh instance = empty memo, like a process restart).
    cold = JsonFileRunStore(tmp_path, run_cache_max=4)
    counter = _count_loads(cold, monkeypatch)
    first = cold.list_runs(status=RunStatus.RUNNING, limit=100)
    assert [r.run_id for r in first] == [running.run_id]
    warmup_loads = counter["n"]
    assert warmup_loads >= 21, "cold scan must parse to learn the fields"

    # Warm scans: the runner-poll shape. Only the MATCH loads (LRU-cached).
    counter["n"] = 0
    for _ in range(5):
        got = cold.list_runs(status=RunStatus.RUNNING, limit=100)
        assert [r.run_id for r in got] == [running.run_id]
    assert counter["n"] == 5, (
        "five warm polls load exactly the five matches — terminal files cost a stat, never a parse"
    )

    # A filter matching NOTHING parses NOTHING warm.
    counter["n"] = 0
    assert cold.list_runs(status=RunStatus.CANCELLED, limit=100) == []
    assert counter["n"] == 0


def test_external_write_is_seen_by_the_memo(tmp_path: Path) -> None:
    writer_a = JsonFileRunStore(tmp_path)
    run = _mk_run(writer_a, status=RunStatus.RUNNING)
    reader = JsonFileRunStore(tmp_path)
    assert [r.run_id for r in reader.list_runs(status=RunStatus.RUNNING)] == [run.run_id]

    # A SECOND instance (another process, in effect) completes the run.
    import os
    import time

    writer_b = JsonFileRunStore(tmp_path)
    loaded = writer_b.load(run.run_id)
    loaded.status = RunStatus.COMPLETED
    writer_b.save(loaded)
    # Guard against filesystems with coarse mtime granularity.
    os.utime(tmp_path / f"run_{run.run_id}.json")

    assert reader.list_runs(status=RunStatus.RUNNING) == [], "stale memo entries must re-validate by mtime"
    assert [r.run_id for r in reader.list_runs(status=RunStatus.COMPLETED)] == [run.run_id]


def test_unparseable_file_is_tombstoned_not_reparsed(tmp_path: Path, monkeypatch) -> None:
    store = JsonFileRunStore(tmp_path)
    _mk_run(store, status=RunStatus.RUNNING)
    torn = tmp_path / "run_torn.json"
    torn.write_text("{this is not json", encoding="utf-8")

    fresh = JsonFileRunStore(tmp_path)
    counter = _count_loads(fresh, monkeypatch)
    fresh.list_runs(status=RunStatus.RUNNING)
    loads_first = counter["n"]
    counter["n"] = 0
    for _ in range(3):
        fresh.list_runs(status=RunStatus.CANCELLED)
    assert counter["n"] == 0, "the torn file is tombstoned by mtime — never re-parsed per poll"
    assert loads_first >= 2


def test_delete_purges_the_memo(tmp_path: Path) -> None:
    store = JsonFileRunStore(tmp_path)
    run = _mk_run(store, status=RunStatus.RUNNING)
    assert store.list_runs(status=RunStatus.RUNNING)
    store.delete(run.run_id)
    assert store.list_runs(status=RunStatus.RUNNING) == []
    assert run.run_id not in store._scan_memo


def test_list_run_index_rows_keep_their_shape_without_full_loads(tmp_path: Path, monkeypatch) -> None:
    store = JsonFileRunStore(tmp_path)
    wait = WaitState(reason=WaitReason.EVENT, wait_key="k", until="2026-08-01T00:00:00+00:00", resume_to_node="n", result_key="r")
    run = _mk_run(store, status=RunStatus.WAITING, waiting=wait, workflow_id="wf-idx")

    fresh = JsonFileRunStore(tmp_path)
    rows = fresh.list_run_index(status=RunStatus.WAITING, limit=10)
    assert len(rows) == 1
    row = rows[0]
    assert row["run_id"] == run.run_id
    assert row["workflow_id"] == "wf-idx"
    assert row["status"] == "waiting"
    assert row["wait_reason"] == "event"
    assert row["wait_until"] == "2026-08-01T00:00:00+00:00"
    assert "run_lifecycle" in row
    assert not any(k.startswith("__") for k in row)

    # Warm: an index page over unchanged files parses nothing at all.
    counter = _count_loads(fresh, monkeypatch)
    fresh.list_run_index(status=RunStatus.WAITING, limit=10)
    assert counter["n"] == 0


def test_due_scan_stays_correct_through_the_memo(tmp_path: Path) -> None:
    store = JsonFileRunStore(tmp_path)
    due = _mk_run(
        store,
        status=RunStatus.WAITING,
        waiting=WaitState(reason=WaitReason.UNTIL, wait_key=None, until="2020-01-01T00:00:00+00:00", resume_to_node="n", result_key=None),
    )
    _mk_run(
        store,
        status=RunStatus.WAITING,
        waiting=WaitState(reason=WaitReason.UNTIL, wait_key=None, until="2099-01-01T00:00:00+00:00", resume_to_node="n", result_key=None),
    )
    _mk_run(store, status=RunStatus.RUNNING)

    fresh = JsonFileRunStore(tmp_path)
    hits = fresh.list_due_wait_until(now_iso="2026-07-15T00:00:00+00:00", limit=10)
    assert [r.run_id for r in hits] == [due.run_id]


# ---------------------------------------------------------------------------
# 2026-07-15 scan-memo adversary fold (P1-1, P2-1..P2-4)
# ---------------------------------------------------------------------------


def test_same_mtime_rewrite_is_seen_via_inode(tmp_path: Path) -> None:
    """P1-1: a rewrite that lands with an IDENTICAL mtime (1s-granularity
    filesystems, rsync -a restores) must still refresh the memo — the
    identity token includes the inode, and save() mints a new inode on
    every tmp.replace()."""
    import os

    store_a = JsonFileRunStore(tmp_path)
    run = _mk_run(store_a, status=RunStatus.COMPLETED)
    p = tmp_path / f"run_{run.run_id}.json"
    st_before = p.stat()

    # Warm A's memo, then rewrite through a SECOND instance with the mtime
    # pinned back to the original (coarse-fs simulation).
    assert store_a.list_runs(status=RunStatus.RUNNING, limit=10) == []
    store_b = JsonFileRunStore(tmp_path)
    flipped = store_b.load(run.run_id)
    assert flipped is not None
    flipped.status = RunStatus.RUNNING
    store_b.save(flipped)
    os.utime(p, ns=(st_before.st_atime_ns, st_before.st_mtime_ns))

    got = store_a.list_runs(status=RunStatus.RUNNING, limit=10)
    assert [r.run_id for r in got] == [run.run_id], "same-mtime rewrite must be visible (inode changed)"
    # Coherence: the filter's verdict and the returned object must agree.
    assert all(r.status == RunStatus.RUNNING for r in got)


def test_glob_matching_copy_is_memoized_not_reparsed(tmp_path: Path, monkeypatch) -> None:
    """P2-1: a stray operator backup (run_<id>_backup.json) memoizes under
    its FILENAME-derived id — warm scans parse neither file, and the copy
    never poisons the original's entry."""
    import shutil

    store = JsonFileRunStore(tmp_path)
    run = _mk_run(store, status=RunStatus.COMPLETED)
    p = tmp_path / f"run_{run.run_id}.json"
    shutil.copy2(p, tmp_path / f"run_{run.run_id}_backup.json")

    cold = JsonFileRunStore(tmp_path)
    counter = _count_loads(cold, monkeypatch)
    cold.list_runs(status=RunStatus.RUNNING, limit=10)
    warmup = counter["n"]
    for _ in range(5):
        cold.list_runs(status=RunStatus.RUNNING, limit=10)
    assert counter["n"] == warmup, "warm scans must not re-parse the copy (ping-pong class)"


def test_returned_index_rows_do_not_alias_the_memo(tmp_path: Path) -> None:
    """P2-2: mutating a returned row's nested dict must not poison what
    future list_run_index calls see."""
    store = JsonFileRunStore(tmp_path)
    run = RunState.new(workflow_id="wf", entry_node="n", vars={"_runtime": {"lifecycle": {"phase": "work"}}})
    run.status = RunStatus.COMPLETED
    store.save(run)

    rows = store.list_run_index(limit=10)
    assert rows
    for row in rows:
        for v in row.values():
            if isinstance(v, dict):
                v.clear()
        row["status"] = "poisoned"

    fresh = store.list_run_index(limit=10)
    assert fresh[0]["status"] == RunStatus.COMPLETED.value
    for v in fresh[0].values():
        assert v != {}, "nested dicts must be copies, not memo aliases"


def test_bogus_status_enum_is_tombstoned_for_scans(tmp_path: Path) -> None:
    """P2-3: a valid-JSON file with an invalid status enum must not kill
    every scan API — it tombstones for scans; direct load() stays loud."""
    import pytest

    store = JsonFileRunStore(tmp_path)
    good = _mk_run(store, status=RunStatus.RUNNING)
    bad = tmp_path / "run_badenum.json"
    payload = json.loads((tmp_path / f"run_{good.run_id}.json").read_text())
    payload["run_id"] = "badenum"
    payload["status"] = "runnning"
    bad.write_text(json.dumps(payload))

    fresh = JsonFileRunStore(tmp_path)
    got = fresh.list_runs(status=RunStatus.RUNNING, limit=10)
    assert [r.run_id for r in got] == [good.run_id], "scans survive the poison file"
    assert fresh.list_run_index(limit=10), "index survives too"
    fresh.list_due_wait_until(now_iso="2999-01-01T00:00:00+00:00")
    with pytest.raises(ValueError):
        fresh.load("badenum")  # repairs must see the real error


def test_externally_removed_runs_are_pruned_from_the_memo(tmp_path: Path) -> None:
    """P2-4: external pruning (the class's own recommended maintenance)
    must not leave memo entries behind for the process lifetime."""
    # The scan contract (the active index's reference path): a scan prunes.
    store = JsonFileRunStore(tmp_path, use_active_index=False)
    runs = [_mk_run(store, status=RunStatus.COMPLETED) for _ in range(5)]
    keep = _mk_run(store, status=RunStatus.RUNNING)
    store.list_runs(status=RunStatus.RUNNING, limit=10)  # memo warm
    for r in runs:
        (tmp_path / f"run_{r.run_id}.json").unlink()

    store.list_runs(status=RunStatus.RUNNING, limit=10)
    with store._scan_memo_lock:
        remaining = set(store._scan_memo)
    assert remaining == {keep.run_id}, "vanished files must leave the memo"

    # With the ACTIVE index (2026-10-16) an active listing visits only its candidates, so the
    # memo is pruned by the full scans the index itself runs: the build and the periodic rescan.
    indexed = JsonFileRunStore(tmp_path)
    more = [_mk_run(indexed, status=RunStatus.COMPLETED) for _ in range(3)]
    indexed.list_runs(status=RunStatus.RUNNING, limit=10)  # builds the index: one full scan
    for r in more:
        (tmp_path / f"run_{r.run_id}.json").unlink()
    indexed.list_runs(status=RunStatus.RUNNING, limit=10)  # candidates only: no prune yet
    with indexed._scan_memo_lock:
        assert {r.run_id for r in more} <= set(indexed._scan_memo)
    indexed.rescan_active_index()  # what the rescan thread runs
    with indexed._scan_memo_lock:
        assert set(indexed._scan_memo) == {keep.run_id}, "the rescan prunes vanished files"


# --- Persistent sidecar (2026-08-19, operator's session-reload investigation) ---
# The memo died with the process, so every gateway restart re-paid a full-JSON
# parse of the whole store on the first scan (6.3s measured on the live
# 7.9k-run / 1.8GB directory) and AGAIN on the first list_children (7.3s).
# The sidecar persists the memo's (token, fields) rows; entries stay
# identity-validated per use, so staleness/corruption cost re-parses, never
# correctness.


def test_sidecar_makes_a_fresh_store_scan_without_parses(tmp_path: Path, monkeypatch) -> None:
    store = JsonFileRunStore(tmp_path, run_cache_max=4)
    runs = [_mk_run(store, status=RunStatus.COMPLETED, fat=True) for _ in range(40)]
    running = _mk_run(store, status=RunStatus.RUNNING)
    # A scan populates the memo; 40+ new entries cross the persist threshold.
    store.list_run_index(limit=100)
    assert (tmp_path / ".runs_scan_cache.json").exists(), "cold build persists the sidecar"

    # A FRESH instance (process restart) scans from the sidecar: only the
    # actual matches are parsed, never the unchanged terminal files.
    cold = JsonFileRunStore(tmp_path, run_cache_max=4)
    counter = _count_loads(cold, monkeypatch)
    got = cold.list_runs(status=RunStatus.RUNNING, limit=100)
    assert [r.run_id for r in got] == [running.run_id]
    assert counter["n"] == 1, f"sidecar-warm scan parses only the match, got {counter['n']}"

    # Index rows come straight from sidecar fields — zero parses.
    counter["n"] = 0
    rows = cold.list_run_index(limit=100)
    assert len(rows) == 41
    assert counter["n"] == 0
    assert all(not k.startswith("__") for row in rows for k in row if k != "run_id"), (
        "dunder memo fields never leak into index rows"
    )
    # The children index builds from the same fields — zero parses.
    counter["n"] = 0
    cold._ensure_children_index()
    assert counter["n"] == 0, "children index builds from memoized fields"
    assert set(cold._run_parent_index) == {r.run_id for r in runs} | {running.run_id}


def test_sidecar_staleness_is_caught_by_the_stat_token(tmp_path: Path, monkeypatch) -> None:
    store = JsonFileRunStore(tmp_path)
    run = _mk_run(store, status=RunStatus.RUNNING)
    for _ in range(40):
        _mk_run(store, status=RunStatus.COMPLETED)
    store.list_run_index(limit=100)  # persists the sidecar

    # An EXTERNAL writer completes the run AFTER the sidecar was written.
    import time as _time

    writer = JsonFileRunStore(tmp_path)
    run2 = writer.load(run.run_id)
    assert run2 is not None
    run2.status = RunStatus.COMPLETED
    _time.sleep(0.02)  # ensure a distinct mtime tick
    writer.save(run2)

    cold = JsonFileRunStore(tmp_path)
    got = cold.list_runs(status=RunStatus.RUNNING, limit=100)
    assert got == [], "the stale sidecar row must not resurrect a finished run"
    rows = cold.list_run_index(status=RunStatus.COMPLETED, limit=100)
    assert run.run_id in {r["run_id"] for r in rows}


def test_corrupt_sidecar_degrades_to_a_cold_scan(tmp_path: Path) -> None:
    store = JsonFileRunStore(tmp_path)
    running = _mk_run(store, status=RunStatus.RUNNING)
    (tmp_path / ".runs_scan_cache.json").write_text("{not json", encoding="utf-8")
    cold = JsonFileRunStore(tmp_path)
    got = cold.list_runs(status=RunStatus.RUNNING, limit=100)
    assert [r.run_id for r in got] == [running.run_id]


def test_sidecar_never_matches_the_run_glob(tmp_path: Path) -> None:
    store = JsonFileRunStore(tmp_path)
    for _ in range(40):
        _mk_run(store)
    store.list_run_index(limit=100)
    rows = store.list_run_index(limit=200)
    assert all(".runs_scan_cache" not in str(r.get("run_id")) for r in rows)


def test_deleted_runs_leave_the_sidecar(tmp_path: Path) -> None:
    store = JsonFileRunStore(tmp_path)
    victim = _mk_run(store)
    for _ in range(40):
        _mk_run(store)
    store.list_run_index(limit=100)  # persist with victim present
    store.delete(victim.run_id)
    # Enough churn to cross the threshold again, then re-persist.
    for _ in range(40):
        _mk_run(store)
    store.list_run_index(limit=100)
    cold = JsonFileRunStore(tmp_path)
    rows = cold.list_run_index(limit=200)
    assert victim.run_id not in {r["run_id"] for r in rows}


# --- A copied, restored or moved store (2026-12-12, the gateway's startup measurements) ---
# Only NEW run ids counted as dirt, so a store whose files all got new inodes (a data folder
# copied, restored from a backup or moved to another disk: same ids) parsed every file again at
# EVERY open and never saved the memo it had just rebuilt (15,600 runs: 3.1 s instead of 1.1 s
# per start, forever). A file parsed again because its saved signature no longer matches is dirt
# like a new id; a store's own saves of a run it already knows stay free (F3).

import shutil

import pytest


@pytest.mark.parametrize("copy_function", [shutil.copy2, shutil.copy], ids=["mtimes-kept", "new-mtimes"])
def test_a_copied_store_is_parsed_again_once_then_never(tmp_path: Path, monkeypatch, copy_function) -> None:
    src = tmp_path / "src"
    store = JsonFileRunStore(src)
    done = [_mk_run(store, status=RunStatus.COMPLETED) for _ in range(40)]
    running = _mk_run(store, status=RunStatus.RUNNING)
    JsonFileRunStore(src).warm_session_index()  # the source folder's sidecar, valid in place
    assert (src / ".runs_scan_cache.json").exists()

    dst = tmp_path / "dst"
    shutil.copytree(src, dst, copy_function=copy_function)  # new inodes: no sidecar row matches

    first = JsonFileRunStore(dst)
    loads = _count_loads(first, monkeypatch)
    first.warm_session_index()
    assert loads["n"] == 41, "the first open parses every copied file again"

    second = JsonFileRunStore(dst)
    loads = _count_loads(second, monkeypatch)
    second.warm_session_index()
    assert loads["n"] == 0, "the first open saved what it parsed: the second parses nothing"
    # The memo answers listings; load() still reads the file.
    assert [r.run_id for r in second.list_runs(status=RunStatus.RUNNING, limit=100)] == [running.run_id]
    assert {r["run_id"] for r in second.list_run_index(limit=100)} == {r.run_id for r in done} | {running.run_id}
    assert loads["n"] == 1, "only the RUNNING match is loaded (disk truth)"


def test_own_saves_of_known_runs_are_not_dirt(tmp_path: Path) -> None:
    store = JsonFileRunStore(tmp_path)
    run = _mk_run(store, status=RunStatus.RUNNING)
    for _ in range(40):
        _mk_run(store)
    store.list_run_index(limit=100)  # persists; dirt back to 0
    assert store._scan_dirty == 0
    for i in range(40):  # a run ticking: its own saves never re-save the sidecar
        run.current_node = f"n{i}"
        store.save(run)
    assert store._scan_dirty == 0
    finished = store.load(run.run_id)
    finished.status = RunStatus.COMPLETED
    store.save(finished)
    for i in range(40):  # saves of a run that is no longer active: still this store's own, still free
        finished.current_node = f"m{i}"
        store.save(finished)
    assert store._scan_dirty == 0


def test_rereads_of_an_active_run_another_process_ticks_are_not_dirt(tmp_path: Path) -> None:
    reader = JsonFileRunStore(tmp_path)
    run = _mk_run(reader, status=RunStatus.RUNNING)
    for _ in range(40):
        _mk_run(reader)
    reader.list_run_index(limit=100)  # persists; dirt back to 0
    ticker = JsonFileRunStore(tmp_path)  # the process that ticks the run
    for i in range(5):
        ticked = ticker.load(run.run_id)
        ticked.current_node = f"n{i}"
        ticker.save(ticked)
        assert [r.run_id for r in reader.list_runs(status=RunStatus.RUNNING, limit=10)] == [run.run_id]
    assert reader._scan_dirty == 0, "an active row is stale at the next start anyway"
    done = ticker.load(run.run_id)
    done.status = RunStatus.COMPLETED
    ticker.save(done)
    assert reader.list_runs(status=RunStatus.RUNNING, limit=10) == []
    reader.list_run_index(limit=100)
    assert reader._scan_dirty == 1, "its finished row stays valid: worth saving"


def test_saving_an_unchanged_memo_again_writes_nothing(tmp_path: Path) -> None:
    """A caller that forces a save right after the store saved (the gateway's warm did, before
    the store saved re-parsed files itself) does not write the same sidecar twice; a sidecar
    removed or replaced behind the store's back is written again."""
    src = tmp_path / "src"
    store = JsonFileRunStore(src)
    for _ in range(40):
        _mk_run(store)
    JsonFileRunStore(src).warm_session_index()
    dst = tmp_path / "dst"
    shutil.copytree(src, dst)

    warm = JsonFileRunStore(dst)
    warm.warm_session_index()  # parses all again and saves the memo
    sidecar = dst / ".runs_scan_cache.json"
    stamp = (sidecar.stat().st_mtime_ns, sidecar.stat().st_ino)
    warm._persist_scan_memo()
    assert (sidecar.stat().st_mtime_ns, sidecar.stat().st_ino) == stamp, "same memo: not written again"

    sidecar.unlink()
    warm._persist_scan_memo()
    assert sidecar.exists(), "a removed sidecar is written again"
    sidecar.write_text("{not json", encoding="utf-8")
    warm._persist_scan_memo()
    assert json.loads(sidecar.read_text(encoding="utf-8"))["entries"], "a replaced sidecar is written again"


def test_a_memo_changed_after_the_last_write_is_written_again(tmp_path: Path) -> None:
    store = JsonFileRunStore(tmp_path)
    for _ in range(40):
        _mk_run(store)
    store.list_run_index(limit=100)  # writes the sidecar
    sidecar = tmp_path / ".runs_scan_cache.json"
    late = _mk_run(store)  # the memo changes; the sidecar file is still the one this store wrote
    store._persist_scan_memo()
    assert late.run_id in json.loads(sidecar.read_text(encoding="utf-8"))["entries"]


def test_a_skipped_write_clears_the_dirt(tmp_path: Path) -> None:
    store = JsonFileRunStore(tmp_path)
    for _ in range(40):
        _mk_run(store)
    store.list_run_index(limit=100)
    sidecar = tmp_path / ".runs_scan_cache.json"
    stamp = sidecar.stat().st_mtime_ns
    store._scan_dirty = 5  # nothing new in the memo: the next scan end must not try again
    store._persist_scan_memo()
    assert store._scan_dirty == 0
    assert sidecar.stat().st_mtime_ns == stamp
