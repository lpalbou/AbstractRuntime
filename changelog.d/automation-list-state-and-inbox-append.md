### Added

- **An automation's controller keeps what its list card shows** (`automations/ledger.py`, `controller.py`,
  `service.py`, `attention.py`, `models.py`). `occurrence_summary`: the newest occurrence's row (the fold of its
  admitted / dispatched / retry / completed records), updated by each of those decisions in its own delta (a crash
  between the record and the save replays it), with what the completing decision read from the occurrence's run
  (`child: {answer, context_used_tokens}`). `attention_rows`: the ledger seq of each attention item's record, set
  after its append (a crash in between leaves a hole, and a reader reads the ledger for that range). New automations
  start with both (`null`, `{}`). `recorded_latest_occurrence` serves `latest_occurrence(user_turn=False)` from the
  state; `attention_page_by_rows` serves `list_attention` by reading just the page's records; both answer
  `NOT_RECORDED` / None for a missing or malformed record, and the caller reads the ledger.
  `backfill_automation_state` is the one fallback for automations created before: run by the process that runs the
  controllers, under the run's mutation lock, it records both from the ledger (the same values; checked on real
  controllers).

### Changed

- **A JSON-file event inbox no longer rewrites its whole receipt index on every append** (`email/inbox.py`). The
  event file (written and fsynced first, as before) is the durable record of an append; `index.json` is rewritten
  every 64 appends and before a prune, and a load completes it from the event files past its `next_seq` (the
  existing crash repair, which also brings in another process's appends). The parsed index is kept while
  `index.json` is the file it was parsed from. On a 22,000-receipt stream (1.4 MB index): an append 0.76 ms instead
  of 22.9 ms (median), the head 0.05 ms instead of 7.2 ms. A reader of the previous release (parse `index.json`,
  then repair from the event files) reads the same state. `event_ids()` returns the receipts, unsaved ones
  included (read it, never `index.json`).
