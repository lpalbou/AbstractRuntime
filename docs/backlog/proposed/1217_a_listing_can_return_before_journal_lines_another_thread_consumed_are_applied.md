# 1217 — A run listing can return before the journal lines another thread consumed are applied

> Package: AbstractRuntime (`storage/json_files.py` `JsonFileRunStore._sync_indexes`)
> Type: bug
> Status: proposed
> Created: 2026-12-04
> Priority: P2
> Labels: storage, run-index, trusted-index, concurrency, honest-status

## Summary

Found while fixing the flaky `tests/test_trusted_run_index.py::test_a_reconciliation_running_beside_the_writers_changes_nothing`
(failed 2 of 8 runs alone on 2026-12-04). It is a real race in the store, not a timing bound.

`_sync_indexes` reads the journal chunk and ADVANCES `_journal_offset` under `_journal_lock`, then applies the
entries (`_apply_journal_entries`) AFTER releasing the lock. A second thread that syncs in between sees
`size == offset`, returns at once and serves its listing from the memo, before the first thread has applied the
lines it consumed. Interleaving (instrumented run, scratch `flaky_index_probe.py`):

1. another store instance (`other`) re-saves run X (`workflow_id` wf-a -> wf-b) and appends its journal line;
2. the reconciliation pass on `cand` (`rescan_active_index` -> `_scan_active_ids` -> `_sync_indexes`) takes the
   journal lock, reads the line, sets the offset to the end, releases the lock;
3. `cand.list_run_index(...)` syncs: offset == size, nothing to do; the trusted rows still say X is wf-a
   (or, for a run `other` just created, X is absent);
4. the pass applies the line; a listing 0.3 s later is correct.

So a listing taken right after a write completed (by this process or another) can return a stale or missing
row while a reconciliation (or any other sync) runs on another thread.

## Scope

A sync must not return while lines read from the journal are still being applied by another thread: apply the
consumed entries before the offset becomes visible (or hold a "consumed, not yet applied" state that a concurrent
sync waits on). Keep the lock order and the no-blocking-behind-a-scan property of `_build_active_index`.

## Validation

`test_a_reconciliation_running_beside_the_writers_changes_nothing` passes 50 runs out of 50 on a loaded machine
(remove its `xfail` mark), plus a deterministic test that pauses one sync between advancing the offset and
applying, runs a listing in another thread, and asserts it sees the write.
