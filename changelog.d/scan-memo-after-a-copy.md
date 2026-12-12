### Fixed

- **A copied, restored or moved run folder is parsed again once, not at every start**
  (`storage/json_files.py`). The run store keeps the index fields of every run file in a memo saved next to the
  runs (`.runs_scan_cache.json`), each row checked against the file's (mtime, inode, size). It saved the memo again
  only after 32 NEW run ids: a file parsed again because its row no longer matched did not count. A data folder
  copied, restored from a backup or moved to another disk has new inodes and the same ids, so every start parsed
  every run file again and never saved what it had parsed, forever. Now a file read again because its row no
  longer matched counts like a new id when the run is not active, and the memo is saved at the end of the scan
  that read it. The store's own saves of a run it already knows still do not count (a running run's row is
  stale at the next start anyway), nor do re-reads of active runs another process is ticking. Rows are still
  checked against each file at every use, and `load()` still reads the file: at worst a stale row, never a lost
  run. Measured on a fresh copy of a seed with 26,000 runs in 9 folders (macOS, other work running on the
  machine): the warm (`warm_session_index`, the gateway's `verify` mode) took 4.1-4.4 s at every start before;
  now 4.2-4.5 s at the first start (which saves 9 memos) and 1.24-1.36 s at every later one.
  Known cost: a store that only observes runs another store writes (a reader process beside the one that runs
  them) now also counts the finished runs it reads again, so it writes the sidecar about twice as often as
  before (18 writes against 9 over 300 runs in a review run), still at most once per 32 changed rows or 120 s.
- **Saving the scan memo again when nothing changed writes nothing** (`JsonFileRunStore._persist_scan_memo`).
  When the memo did not change since this store last wrote it and the sidecar on disk is still that file, the
  call returns without writing; a sidecar removed or replaced since is written again. A host that forces a save
  right after a scan (AbstractGateway's warm does, to work around the rule above) no longer writes the same file twice
  (8.6 MB for 15,600 runs).
