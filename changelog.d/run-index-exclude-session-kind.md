### Added

- **`list_run_index(exclude_session_kind=..., row_filter=..., row_filter_key=...)`** (`storage/json_files.py`,
  `storage/sqlite.py`, `storage/in_memory.py`, `storage/offloading.py`, `storage/base.py`).
  `exclude_session_kind` leaves out the rows of the named session kinds (a row without one is kept); `row_filter`
  keeps the rows a caller's predicate accepts, applied to the index fields before a row is built. With `root_only`,
  a trusted JSON-file listing walks a cut of the ranked index made once per index change (an unnamed filter is
  applied row by row, never kept); SQLite reads matching rows in bounded chunks until the page is full. On a store
  of 120 automations x 100 to 200 occurrences (35,655 run files) and ten conversations, AbstractGateway's
  conversation list took 11 ms instead of 0.3 to 0.4 s, its Docs and Notes lists 18 to 30 ms instead of about 1 s.
- **`JsonFileRunStore.index_build_in_progress()`**: a host serving listings from a bounded pool waits for the
  boot build before taking a thread.
- **`list_attention(..., latest_seq=)`** (`automations/attention.py`, `automations/ledger.py`
  `automation_records_oldest_first`): with the controller's `attention_seq`, a page nearer the ledger's start is
  read forwards and the read stops once it is full (an automation never seen read its whole ledger backwards);
  the same items either way.

### Fixed

- **A restarted JSON-file run store reads its folder once** (`storage/json_files.py`): `warm_session_index` built
  the session, children and active indexes with three scans (1.9 s + 1.0 s + 1.1 s on 35,655 files); now the active
  index's pass checks every file against the scan memo and the two others are built from it (0.9 to 1.1 s in all),
  with the same content. A trusted listing that arrives while that pass runs waits for it instead of scanning the
  folder beside it. The memo file the pass writes no longer makes the next reconciliation due by itself.
- **A trusted listing filtered by automation attribution** (`role`, `automation_id`, `session_kind`) parses its
  filters once, not once per index entry: 38 ms instead of 0.56 s for the controller rows of 35,655 entries.
- **A verify-mode run listing stats each run file once** (`storage/json_files.py`): 35,700 stats instead of
  71,300 on 35,655 files.
- **A read from the start of a pruned JSON-file event inbox starts at the first stored event**
  (`email/inbox.py`): it probed every pruned sequence first, under the inbox lock (12,087 missing files, 118 ms);
  now one directory listing.
