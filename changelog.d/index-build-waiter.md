### Fixed

- **A caller that waits for another thread's index build no longer waits 300 s when that build ends without
  an index** (`storage/json_files.py`, `JsonFileRunStore._ensure_active_index`). When two threads need the
  active-run index at once, the second waits for the first one's pass. If the creation log was rewritten while
  that pass ran, the pass ends with no index built ("rebuild on the next call"), and the waiting thread went on
  polling for a built index that nobody was going to build, until its 300 s deadline. It now builds the index
  itself as soon as the other pass has ended without one. A host that warms the indexes on its own thread beside
  its first listings (AbstractGateway 0.28.0 does) makes two callers at once the normal case at every start; the
  thread left waiting could be a person's request. Found by AbstractGateway's CI, where one test in about three
  runs left a warm thread in that loop.
