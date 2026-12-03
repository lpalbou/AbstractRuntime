### Added

- **Music backends and models come from AbstractCore's registry** (`integrations/abstractcore/discovery_queries.py`).
  `list_music_providers(...)` adds `registered_backends` (every registered music backend: `backend_id`, `name`,
  `priority`) and `declared_models` (`backend_id`, `provider_id`, `model_id`, `remote`, `downloaded`: every model a
  backend declares, on this machine or not); `provider_details` now lists every provider, usable or not.
  `list_music_models(provider=...)` takes a full id (`abstractmusic:minimax-music3`) or a short name
  (`minimax-music3`) and answers the `backend_id`. A backend or model a plugin adds needs no runtime release.
- **A failed capability call says what kind of failure it is** (`capability_failures.py`, `core/models.py`). A
  failed `LLM_CALL` with a non-text output carries `error_details`: `failure_kind` (`request_refused` or
  `generation_failed`), `message` (the sentence from below, unchanged), `exception`, `capability`, `named_by`
  (`request`, `host`, `stored_route`), `named_by_source` and `details`. It is on the effect outcome, the ledger
  step (`result.error_details`) and the failed run (new `RunState.error_details`, kept by the JSON and SQLite run
  stores). A refused request is never retried; a generation failure keeps the retry policy.
- **`abstractruntime.visualflow_compiler.LLM_CALL_NODE_TYPES` and `MODEL_CALL_NODE_TYPES`**: the node types the
  compiler lowers to `LLM_CALL`, and those plus `agent` and `model_residency` (every node type that needs the
  AbstractCore effect handlers). The compiler reads the same set.

### Changed

- **AbstractCore 2.42.0 or newer is required** (`pyproject.toml`: base, `[apple]`, `[gpu]`), for music backend and
  model selection, `refusal_attributes` and the server's music result headers.
- **A music request names its backend and/or model from every entry point** (`LLM_CALL` `output.provider` /
  `output.model`, run facade `generate_music`, VisualFlow `generate_music` `music_provider` / `music_model`,
  remote runtimes) and reaches exactly them, or the run fails with an error naming the value and the registered
  backends (an unknown backend, a model the named backend does not run, a stale `music_backend` setting or stored
  `output.music` route). The VisualFlow node and a remote request send no `format` unless one is named.
- **Music is no longer configured from the environment.** Local discovery no longer reads
  `ABSTRACTCORE_MUSIC_BACKEND`, `ABSTRACTMUSIC_BACKEND`, `ABSTRACTMUSIC_MODEL_ID`, `ABSTRACTMUSIC_BASE_URL` or
  `ACEMUSIC_BASE_URL` (`ABSTRACTMUSIC_API_KEY` / `ACEMUSIC_API_KEY` are still read, as credentials).
  - **Migration**: pass the endpoint as `base_url` and the key as `provider_api_key` to the discovery calls; name
    the backend in the request (`output.provider`) or in AbstractCore's configuration (`music_backend`).
- **A generated item's `model` is the model the backend reported** (`llm_client.py`), never the request's model
  echoed or the runtime's text model (`producer.runtime_model`); the artifact keeps the backend's report
  (`model_id`, `model_id_source`, `runtime` ...) in `capability_metadata`.
  - **Migration**: read the model the request asked for from `metadata.requested_model`.

### Fixed

- **A remote music request keeps what the AbstractCore server says** (`llm_client.py`): `backend_id`, `model` and
  `metadata` from its `X-AbstractCore-Music-*` headers; a refusal (`error.request_refused: true`, HTTP 400 or 409)
  fails the run as `request_refused` with the server's sentence, `named_by` and `named_by_source`, never retried.
- **The VisualFlow `generate_music` node sends a backend's own options as request fields**: each key of its
  `extra` object (MiniMax-Music3's `allow_early_end`, `fade_out_s` ...) is a field of its own; nested under
  `extra` the backend refused them. A key that selects the backend or model, or contradicts a node input, is
  refused.
