### Changed

- **Music discovery lists every registered music backend and reads none from the environment**
  (`integrations/abstractcore/discovery_queries.py`). `local_list_music_providers(...)` and
  `local_list_music_models(...)` (and so `list_music_providers` / `list_music_models` of the discovery facade on a
  local runtime) add `registered_backends`: every music backend AbstractCore's registry holds (`backend_id`,
  `name`, `priority`), usable or not, so a backend a plugin registers (AbstractMusic 0.2.1's
  `abstractmusic:minimax-music3`, for example) is listed with no runtime change. `list_music_models(provider=...)`
  resolves the name through the registry: a full id (`abstractmusic:minimax-music3`) and a short name
  (`minimax-music3`) give the same models and the response names the `backend_id`; a name that selects no
  registered backend answers `available: false` with an `error` that lists the registered backends, where it
  used to answer an empty list. Up to 0.22.1 a full id answered no models at all (locally and from a remote
  AbstractCore server). Local discovery no longer reads `ABSTRACTCORE_MUSIC_BACKEND`, `ABSTRACTMUSIC_BACKEND`,
  `ABSTRACTMUSIC_MODEL_ID`, `ABSTRACTMUSIC_BASE_URL` or `ACEMUSIC_BASE_URL` (AbstractMusic 0.2 retired these
  itself; a stale backend name there made every music lookup fail once AbstractCore refuses an unknown
  preference). `ABSTRACTMUSIC_API_KEY` / `ACEMUSIC_API_KEY` are still read, as credentials.
  - **Migration**: pass the music endpoint as `base_url` (and the key as `provider_api_key`) to the discovery
    calls; name the backend per request (`output.provider`).

### Fixed

- **A generated artifact records the model that produced it** (`integrations/abstractcore/llm_client.py`). The
  stored artifact's `capability_metadata` keeps what the capability reported, also when a plugin stored the bytes
  itself and returned its report on the artifact ref (it was dropped). `producer.model` and the output item's
  `model` are the model the backend reported (`model_id`); a music result used to record the capability host's
  placeholder `media-only` as its model. The runtime's text model is recorded as `producer.runtime_model` only.
- **The VisualFlow `generate_music` node sends a backend's own options as request fields**
  (`visualflow_compiler/visual/executor.py`). The keys of its `extra` object (MiniMax-Music3's
  `allow_early_end`, `fade_out_s`, `ar_temperature` ...) are sent as fields of their own; nested under `extra`
  they reached the backend as one unknown field, which AbstractMusic refuses. A key that would select the
  backend or the model, or that sets a field the node already set to another value, is refused. The node and
  a remote runtime's music request no longer send `format: "wav"` when no format is named: AbstractCore decides
  (ElevenLabs Music writes MP3 only; AbstractCore's local music lane itself still defaults to WAV).
