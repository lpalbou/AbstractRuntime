### Added

- **An automation's list card from its controller's own records** (`automations/service.py`
  `latest_occurrence_card`, `controller.py`). The newest occurrence is `pending_occurrence` while one is in flight,
  else `last_outcome`, which the completing decision now also gives `fired_at`, `notify` and `not_started`, in its
  own delta. The ledger's tail is read only when the state cannot say it exactly: a decision in flight, a stopped
  controller with an occurrence pending, or a `last_outcome` written by an older runtime (no `fired_at`), so a
  decision by an older runtime reads as "not recorded", never as a stale card; the next decision by this runtime
  records the facts again. The tests check, after every decision of the automation suite, that the card from the
  state equals the card from the ledger.
- **`occurrence_excerpt`** (`controller.py` `record_occurrence_excerpt`): `{run_id, excerpt, context_used_tokens}`
  of the run that just completed, saved in the controller's state after the decision, never in a ledger record
  (the answer stays the run's own). `EXCERPT_MAX` (280) and `context_used_tokens(run)` are the one rule
  (`automations/attention.py`).
- **`RunStore.has_run(run_id)`**: whether a run exists without loading it (one stat on the JSON-file store).

### Changed

- **A JSON-file event inbox no longer rewrites its whole receipt index on every append** (`email/inbox.py`). The
  event file (written and fsynced first, as before) is the durable record of an append; `index.json` is rewritten
  every 64 appends and before a prune, and a load completes it from the event files past its `next_seq` (the
  existing crash repair, which also brings in another process's appends). The parsed index is kept while
  `index.json` is the file it was parsed from. On a 22,000-receipt stream (1.4 MB index): an append 0.76 ms instead
  of 22.9 ms (median), the head 0.05 ms instead of 7.2 ms. A reader of the previous release (parse `index.json`,
  then repair from the event files) reads the same state. `event_ids()` returns the receipts, unsaved ones included.
