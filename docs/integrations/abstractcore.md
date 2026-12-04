# AbstractCore integration

This integration wires AbstractRuntime effects to AbstractCore so workflows can execute:
- `EffectType.LLM_CALL`
- `EffectType.TOOL_CALLS`

Implementation pointers (this repo):
- factories: `src/abstractruntime/integrations/abstractcore/factory.py`
- effect handlers: `src/abstractruntime/integrations/abstractcore/effect_handlers.py`
- tool executors: `src/abstractruntime/integrations/abstractcore/tool_executor.py`
- default toolsets (incl. comms gating): `src/abstractruntime/integrations/abstractcore/default_tools.py`

## Install

```bash
pip install abstractruntime
```

The base install includes AbstractCore 2.43.0 or newer. That is the supported baseline for music backend and model selection with typed refusals (2.42.0), download plans in a backend's model declaration and `usable` / `cached` on listed models (2.43.0), structured shell results (`shell_exec` and `shell_write_stdin` return a dict and a failed or timed-out command is a failed tool result, see *Command results* below), the endpoint wait (the typed `EndpointUnreachableError`: an unreachable endpoint parks the run), the idle unload (`set_model_idle_unload`, residency rows with `last_used_at`, `in_use`, `locked_by`, `idle_unload_at`), the `decision` output modality (the `output.decision` route and `/v1/decisions`), the current server auth split (`Authorization` for server auth, `X-AbstractCore-Provider-API-Key` for provider overrides), generated-media contracts, image upscaling, capability catalog, prompt-cache control-plane endpoints (including session attribution via `/acore/prompt_cache/key_meta`), host memory snapshots, the host-wide loaded-model sweep used by residency listings, the process-wide MLX residency report and eject used by model unload, durable bloc prompt-cache helpers, bindings and lifecycle operations, task-aware model residency for text/image/video/TTS/STT, current tool catalog, AbstractCore's public output-selector contract, async/sync text-generation output-selector parity, video generation endpoints, the public local vision-cache catalog helper used by Runtime discovery, vision adapter discovery plus batch/LoRA media controls, and the released shared workspace/file-filter utility surface used by Runtime packaging and integration checks.

The base install also includes the remote-light media/capability plugins needed
for AbstractCore's multimodal `generate(..., output=...)` path. Local
image/video/voice/music generation still depends on configured AbstractCore
capability backends and hardware profiles:

```bash
pip install "abstractruntime[apple]"
pip install "abstractruntime[gpu]"
```

With `abstractmusic>=0.3.0`, the music listings carry every declared model of the listed task with `usable`, `downloaded` and its download plan; earlier versions list only the models that can run now. The MCP worker entrypoint is included in the base Runtime install.

## Execution modes

The factories implement three execution modes (ADR-0002):
- **Local**: in-process AbstractCore providers + local tool execution
- **Remote**: HTTP to an AbstractCore server (`/v1/chat/completions`) + tool passthrough
- **Hybrid**: remote LLM + local tool execution

Local mode currently uses `MultiLocalAbstractCoreLLMClient` as the built-in LLM router. Despite the name, it is not a
local+remote combo client: it routes among multiple in-process local `(provider, model)` clients and keeps them warm in
the current process. Remote model execution is a separate topology exposed through `create_remote_runtime(...)` and
`create_hybrid_runtime(...)`.

Factory functions (exported from `abstractruntime.integrations.abstractcore`):
- `create_local_runtime(...)`
- `create_remote_runtime(...)`
- `create_hybrid_runtime(...)`

Runtime stays explicit at the boundary: Gateway/hosts construct these clients with the Core server URL, Core server auth headers, provider/model defaults, retry policy, tool executor, and artifact store they intend to use. Runtime does not read `ABSTRACTGATEWAY_*` environment variables directly and does not reinterpret Gateway bearer tokens as Core server tokens or provider keys. Gateway-owned config should be consumed by Gateway, then passed to Runtime through explicit run state, effect payloads, constructor arguments, or Runtime-owned environment variables.

## Minimal LLM workflow

```python
from abstractruntime import Effect, EffectType, StepPlan, WorkflowSpec
from abstractruntime.integrations.abstractcore import create_local_runtime


def ask_model(run, ctx):
    return StepPlan(
        node_id="ask_model",
        effect=Effect(
            type=EffectType.LLM_CALL,
            payload={
                "prompt": "Answer in one sentence: what is durable workflow state?",
                "params": {"temperature": 0.0, "max_tokens": 128},
            },
            result_key="llm",
        ),
        next_node="done",
    )


def done(run, ctx):
    llm = run.vars.get("llm") or {}
    return StepPlan(node_id="done", complete_output={"answer": llm.get("content")})


workflow = WorkflowSpec(
    workflow_id="abstractcore_llm_demo",
    entry_node="ask_model",
    nodes={"ask_model": ask_model, "done": done},
)

rt = create_local_runtime(provider="ollama", model="qwen3:4b")
run_id = rt.start(workflow=workflow)
state = rt.tick(workflow=workflow, run_id=run_id)
print(state.output)
```

## `LLM_CALL` payload (recommended shape)

`Effect(type=EffectType.LLM_CALL, payload=...)`

```json
{
  "prompt": "...",
  "request": {
    "text": "...",
    "messages": [{"role": "user", "content": "..."}],
    "media": ["path/or/artifact-ref"]
  },
  "text": "optional text alias, useful for TTS",
  "messages": [{"role": "user", "content": "..."}],
  "system_prompt": "...",
  "media": ["path/or/artifact-ref"],
  "output": {"modality": "text|image|video|voice|sound|music|decision", "task": "optional"},
  "tools": [{"name": "...", "description": "...", "parameters": {...}}],
  "params": {
    "temperature": 0.0,
    "max_tokens": 256,
    "base_url": null
  }
}
```

Notes:
- `request` is the lower-level Core semantic request shape. Legacy top-level `prompt`, `text`,
  `messages`, and `media` fields still work and normalize to the same Core request contract.
- Remote mode supports per-request dynamic routing by forwarding `params.base_url` to the AbstractCore server request body (`src/abstractruntime/integrations/abstractcore/llm_client.py`).
- Remote mode sends per-request provider key overrides from `params.api_key` / `params.provider_api_key` as `X-AbstractCore-Provider-API-Key` headers. Server/master auth should be supplied separately through the client's configured headers, usually `Authorization: Bearer <ABSTRACTCORE_SERVER_API_KEY>`.
- Local mode treats `base_url` and provider API keys as provider-construction concerns. `MultiLocalAbstractCoreLLMClient` can construct a per-call client when a host injects `params.base_url` plus `params.api_key` or `params.provider_api_key` (for example from a Gateway provider endpoint profile), then strips those fields before calling the provider.
- `media` accepts one item or a list. Durable artifact refs such as `{"$artifact": "...", "filename": "speech.wav"}` are materialized to temporary files for AbstractCore and never stored as raw bytes in `RunState`.
- `output` may be top-level or inside `params`; top-level `outputs` is accepted as a runtime alias for AbstractCore's `output`.
- `output.tags`, when present, are merged into the generated artifact metadata. Runtime metadata such as `run_id` and `tags` is used by AbstractRuntime's ArtifactStore boundary and is not forwarded as provider-specific generation kwargs.
- Host-supplied run defaults such as `run.vars["_runtime"]["provider"]` and `run.vars["_runtime"]["model"]` are persisted as JSON-safe routing metadata; provider clients, auth objects, downloaded model handles, and server sessions are not durable runtime state.

## Structured responses

For a durable structured request, put the JSON schema and its name on the
`LLM_CALL` payload:

```json
{
  "prompt": "Choose chat or tool, and explain your choice.",
  "response_schema_name": "RouteChoice",
  "response_schema": {
    "type": "object",
    "properties": {
      "choice": {"type": "string", "enum": ["chat", "tool"]},
      "reason": {"type": "string"}
    },
    "required": ["choice", "reason"]
  },
  "structured_output_fallback": false
}
```

The original normalized schema and name remain data through execution-client
boundaries. The local execution client builds Core's Pydantic response class in
the process calling the provider; the effect handler also validates the result.
Successful structured results expose the object as `result.data`. The local
conversion supports object properties, nested objects, arrays, enums, nullable
types and defaults, with Pydantic's type coercion. It is a best-effort schema
conversion, not an implementation of every JSON Schema keyword.

Structured calls run without token streaming even when `params.stream` is true;
the live channel reports `unavailable` with detail `structured_output`. Schema
conversion errors and conflicting structured inputs fail without inference or
retries. Do not combine `response_schema` with an explicit `response_model` or a
different `response_format`. An identical source OpenAI schema wrapper is
consumed during normalization. The `structured_output_fallback` option controls
the handler's optional repair path; set it to false when an invalid structured
response must fail directly.

Remote and hybrid clients send schema data to Core as an OpenAI `response_format`
of type `json_schema`. The remote server's validation rules apply, so do not
assume the same coercion behavior as local Pydantic conversion. A raw
`params.response_format` is preserved for Core. Python validator classes are
supported only in direct local Python client calls; they are not durable JSON
state and the remote HTTP client refuses them before sending a request.

See [structured-output host checks](#structured-output-checks-for-hosts-structured-facade)
for validating an incoming OpenAI response format, and
[troubleshooting](../troubleshooting.md#structured-generation-is-refused-before-inference)
for request errors.

## Execution controls and local concurrency

For text/chat calls, pass `params.thinking` as a boolean or reasoning level and
`params.speculation` as `False`, `True`, or a Core speculation object, for example
`{"mode": "native_mtp", "num_draft_tokens": 3, "require_acceleration": true}`.
Explicit `False` overrides the loaded provider's default; omission leaves that
default available. Core owns support validation and actual inference behavior.
For native MLX, configure the head and `mlx_batching=True` when constructing/loading
the provider; a per-call parameter alone does not enable an unloaded head/scheduler.

Local Runtime clients allow concurrent submission only when the loaded MLX instance
explicitly advertises safe scheduling. Ordinary instances retain serialization
through completion, including streamed iteration. Scheduler admission is not a
promise that every request batches: MTP uses fixed cohorts, and separate prefix-cache
managers remain separate scheduling groups. Token callbacks on one client can
interleave; use request results for attribution.

Remote text/chat clients forward these controls and expose Core's returned
`execution`, `speculation`, `performance`, and `prompt_cache` fields in result
`metadata`, without replacing Runtime-owned request/trace provenance. Remote chat
still returns an aggregated response. These controls require a compatible Core
backend; they do not implement HF/GGUF native MTP by themselves.

Set `_runtime.speculation` for a run-wide preference. Subworkflows, Agent loops,
delegated children and structured-output follow-up calls inherit it unless an
explicit call/node/child setting overrides it. Missing or `None` inherits; `False`
means Off and survives every boundary. Dictionaries are copied between scopes.

Core owns the configured default at `input.text.options.speculation` in capability
routes (`output.text` is the same route). Fresh Core configurations use depth 2
where native MTP is supported; existing configurations are preserved. Applications
should leave the control unset to follow that default. Scoped Core configuration
is supplied before local provider construction, so cached head preparation uses
the correct policy. Remote discovery queries the actual Core execution host and
does not substitute local model-registry assumptions.

## Runtime grounding

AbstractRuntime records per-call grounding as structured response metadata under `metadata.runtime_grounding`. The current fields include local datetime, timezone when detectable, country, source, whether prompt injection occurred, and an optional user identity when supplied by trace metadata or local environment.

For text/chat LLM calls only, the same grounding is rendered into the current user turn as a tagged runtime envelope:

```text
<runtime_metadata>{"country":"FR","local_datetime":"2026-05-13T18:00:00+02:00"}</runtime_metadata>
hello
```

This makes time/location/user context visible to the LLM without mutating the durable human message into a natural-language prefix. If a model echoes the runtime-owned envelope, AbstractRuntime removes that envelope from user-facing response text while preserving `metadata.runtime_grounding` for audit.

Direct media requests, including image generation, TTS, and transcription, do not receive prompt-injected grounding. They still receive trace headers/tags for observability and artifact ownership, but TTS `input` and image prompts remain the literal text supplied by the workflow.

## Multimodal generation

AbstractRuntime forwards AbstractCore's unified `generate(..., output=...)` selector and normalizes multimodal responses into JSON-safe, artifact-backed results.

Generate an image:

```python
Effect(
    type=EffectType.LLM_CALL,
    payload={
        "prompt": "A red ceramic mug on a white table.",
        "output": {"modality": "image", "format": "png", "width": 1024, "height": 1024},
    },
    result_key="image_result",
)
```

Generate speech:

```python
Effect(
    type=EffectType.LLM_CALL,
    payload={
        "text": "Hello from AbstractRuntime.",
        "output": {"modality": "voice", "voice": "coral", "format": "wav"},
    },
    result_key="speech_result",
)
```

Generate music:

```python
Effect(
    type=EffectType.LLM_CALL,
    payload={
        "text": "An upbeat pop song with a bright synth hook.",
        "output": {
            "modality": "music",
            "provider": "minimax-music3",  # or "abstractmusic:minimax-music3"; omit for the default
            "lyrics": "[verse]\nCity lights are calling\n[chorus]\nWe run into the night",
            "duration_s": 10,
            "seed": 7,
        },
    },
    result_key="music_result",
)
```

### Music backends and models

The runtime keeps no list of music backends or models: they are the ones AbstractCore's capability
registry holds. A plugin registers its backends and declares their models (`declare_models`); AbstractMusic
registers `abstractmusic:acestep`, `abstractmusic:minimax-music3`, `abstractmusic:stable-audio-3`,
`abstractmusic:stable-audio`, `abstractmusic:diffusers`, `abstractmusic:elevenlabs-music` and
`abstractmusic:acemusic`. A plugin that registers another backend needs no runtime release.

- **Naming the backend and the model**: `output.provider` names the backend, by full id
  (`abstractmusic:minimax-music3`) or short name (`minimax-music3`); `output.model` names the model. The
  VisualFlow `generate_music` node takes them as `music_provider` / `music_model`; the run facade's
  `generate_music(output=...)`, an `LLM_CALL` effect and a remote runtime as `provider` / `model`. The runtime
  sends both as named; AbstractCore decides (`CapabilityRegistry.select`): the request's backend, else the
  backend that declares the request's model, else the host's setting (`music_backend`, `music_model_id`), else
  the stored `output.music` route, else the highest-priority backend. A model from a lower level that the
  selected backend does not run is not handed to it.
- **No substitution**: a backend name that selects no registered backend, a model the named backend does not
  run, and a host setting or stored route that no longer resolves fail the run with an error naming the value
  and the registered backends.
- **Request fields pass through unchanged**: `lyrics`, `duration_s`, `seed` and a backend's own options
  (MiniMax-Music3's `allow_early_end`, `fade_out_s`, `ar_temperature`, `memory_mode` ...). The node and a
  remote runtime send no `format` unless one is named.
- **The VisualFlow `generate_music` node reads every key it carries**, from a wired pin, a pin default or its
  config, and sends each value that is set as the field of the same name. A key it neither reads nor ignores
  (below) fails the node when it runs, naming it (see below). A value is read as
  AbstractRuntime 0.23.0 read it (a number as text `"45"`, an empty string for "not set", `7.0` for a whole
  number, any non-zero number as true), except a value 0.23.0 dropped or changed (a seed `7.5` or `"abc"`, an
  `instrumental` of `"maybe"`, a `lyrics` that is not text). Such a value fails the RUN, not the tick: the run
  ends `failed`, its `error` names the input and the value, and `error_details` is a refusal
  (`failure_kind: "request_refused"`, `named_by: "request"`, `named_by_source`: the input), recorded once on the
  ledger, never retried. (The runtime does this for any node whose exception carries the refusal contract,
  `request_refused = True`; any other exception from a node propagates out of `tick()` as before.) A key the node
  does not read never stops the flow from compiling (a host that loads saved flows keeps it listed): when that
  node runs, it fails the run the same way, the error naming the key and the keys the node reads
  (`generate_music does not read 'music_providr'. Its inputs: ...`, `named_by_source`: the key); the nodes
  before it run as usual. The keys and their types:
  - text (trimmed at its ends; inner lines, section tags and spacing kept): `prompt` (alias `text`), `format`
    (alias `response_format`), `music_provider` (aliases `musicProvider`, `provider_music`), `music_model`
    (aliases `musicModel`, `model_music`), `lyrics`, `text_planner_mode`, `vocal_language`, `negative_prompt`,
    `keyscale`, `timesignature`;
  - number (sent as a float: `10`, `"10"`, `"12.5"`): `duration_s` (aliases `duration`, `durationS`), `bpm`,
    `guidance_scale` (alias `guidanceScale`), `fade_out_s`;
  - whole number (exact: a large seed keeps every digit, `7.0` and `"7.0"` are `7`, `7.5` fails): `seed`,
    `sample_rate` (alias `sampleRate`), `num_inference_steps` (alias `numInferenceSteps`);
  - true / false (a bool, a number: `0` false, any other true, or `true` `false` `yes` `no` `on` `off` `1` `0`
    in any case): `instrumental`,
    `enhance_prompt`, `structure_prompt`, `auto_lyrics`, `planning`, `allow_early_end`, `structure_fill`,
    `silence_after_song_end`;
  - object or list: `composition_plan`, `positive_styles`, `negative_styles`;
  - `extra` (an object): a backend's own options that have no key above (MiniMax-Music3's `ar_temperature`,
    `memory_mode` ...), each sent as a field of its own; one that would select the backend or model, or set a
    field the node already set differently, is refused;
  - `music_backend` (aliases `musicBackend`, `backend_music`) is refused, naming `music_provider`.
  - `provider` / `model` in the node's own config, pin defaults or pins are the music backend and model under
    their older names, as AbstractFlow's editor has read them since its first `generate_music` node (0.3.13):
    sent as the music `provider` / `model` when `music_provider` / `music_model` is not set; when it is, it
    wins and the older key is named in the node's `meta.ignored_keys`. A `provider` the previous node passed
    along (not the node's own) is never read. (AbstractRuntime 0.23.0 dropped them.)
  - ignored (accepted, never sent, named in `meta.ignored_keys`): `runtime_provider` / `runtime_model`, the text
    route of a legacy `llm_call` music node, written by AbstractFlow's conversion of it and read by no runtime.
  A config key the compiler reads for every effect node (`continueOnError`) is allowed. Every `generate_music`
  node the gateway ships (`flows/bundles/*.flow`) compiles and sends what it sent with 0.23.0. The node's output
  carries what ran: `backend_id`, `model` (the model the backend reported) and `model_id_source`, also in
  `meta`.
- **What ran is stored with the artifact**: the output item's `backend_id` is the backend AbstractCore
  selected and `model` the model the backend reported; the model it was handed, if any, is
  `metadata.requested_model`. The artifact's `capability_metadata` keeps the backend's report (`model_id`,
  `model_id_source`, `runtime`, settings ...); `producer.backend` is the selected backend, `producer.model` the
  reported model and `producer.model_id_source` how the backend chose it; the runtime's own text model is
  `producer.runtime_model`. The request's fields are in `generation.params`. The stored type is the one the
  backend reports (MiniMax-Music3 `audio/wav`, ElevenLabs Music `audio/mpeg`). A remote runtime reads the same from the server's
  `X-AbstractCore-Music-Backend`, `X-AbstractCore-Music-Model` and `X-AbstractCore-Music-Metadata` headers.
- **Discovery**: `list_music_providers(...)` returns `registered_backends` (`backend_id`, `name`, `priority`
  of every registered music backend), the usable `providers`, `provider_details` (every provider record of
  every registered backend, usable or not: `usable`, `metadata.models`, `metadata.cached_models`,
  `metadata.reason`) and `declared_models`: one row per model a registered backend runs, downloaded or not.
  A row (both listings, local and remote):
  `{backend_id, provider_id, model_id, remote, declared, usable, downloaded, download}`.
  A row describes the model FOR THE LISTED TASK (`task`, `text_to_music` by default), and the plugin's task
  listing decides which models belong to it: a backend whose listed records carry the plugin's flags (`usable`:
  the plugin lists every model of the task, runnable or not) has exactly its listed models as rows, joined with
  its declaration (`declared`, `remote`, `download`); a model it declares but does not list for the task (a
  sound-effects model in the music listing) is not a row. A backend whose records carry no flag (AbstractMusic
  0.2.2, or nothing listed for the task) has the models it DECLARES to AbstractCore's registry as rows
  (`declared: true`: what a request's `model` selects); a backend that declares an empty list runs any
  checkpoint, and its rows are the models its plugin lists (`declared: false`). `downloaded` is never false for
  weights the plugin says are on disk: a listed record's own `cached` comes first. `usable`: the model can run on this machine now (the record's `usable`).
  `downloaded`: the plugin's verdict (`cached_models`, else the record's `cached`): true / false for a local model, null
  for a remote service or when the plugin gives none (AbstractMusic 0.2.2 in `list_music_models`: true for a
  runnable model, null otherwise). `download`: what an explicit download fetches, from the backend's one
  declaration (`declared_models(...)[backend]["downloads"][model]`, or the server's `GET /v1/capabilities`):
  `{repo_id, allow_patterns, revision, size_bytes, requires}`, null when none is stated (always with
  an AbstractCore server before 2.43.0); `config_facade.start_model_download_job(provider, artifact)` runs that download.
  `providers` are the providers with a model that can run now.
  `list_music_models(provider=...)` answers its `backend_id`; `models` (and `models_by_provider`,
  `provider_models`, `providers`, `available`) hold ONLY the models that can run now (records whose `usable`
  is true: AbstractCore's field of the record, else the plugin's `metadata.usable`; a record without either,
  from a plugin that lists only runnable models, counts as usable), so `available` is false when no model of
  the backend can run; every declared model, runnable or not, is a `declared_models` row, from the same single discovery
  round (the plugin's `provider_details` is not asked: it probes remote services). A name that
  selects nothing answers `available: false` with an `error` naming the registered backends and
  `error_details` (below). Local discovery reads no music backend, model or endpoint from the environment
  (credentials excepted).
- **A listing's failure is typed like a run's**: a music listing that fails carries `error_details`, the record
  a failed run carries (below): `failure_kind` `request_refused` when the names it was given select nothing
  (`named_by: "request"`, `named_by_source: "provider"`), else `generation_failed`; `error` stays the sentence
  from below. A listing that succeeds has `error_details: null`.
- **What names select, before a request runs**: `resolve_capability_selection(capability, provider=, model=,
  route_backend=, route_model=)` on the discovery facade answers what AbstractCore's registry
  (`CapabilityRegistry.select`) selects for a request's `provider` / `model`, or for a stored
  `output.<capability>` route's `route_backend` / `route_model` (judged as the route a request inherits). It
  reads the registered backends and their model declarations only: no backend is built, no plugin discovery
  runs, no remote service is probed, no model is loaded. It answers `backend_id`, `selected_model` (the model
  the backend would be handed, in its own spelling; null: its own default), `declaring_backends` (the
  registered backends that declare `model`, else `route_model`), `registered_backends`, and, when the names
  select nothing, `available: false` with the registry's `error` and `error_details` (`request_refused`;
  `named_by` `request` with `provider` / `model`, or `stored_route` with `output.<capability> route`). A host
  preference (`music_backend`) is not consulted. Any capability: `music`, `voice`, `vision` ...
- **Through a remote AbstractCore server** (`RemoteAbstractCoreLLMClient`), the answers carry the local
  fields: `list_music_providers` reads `providers` from `GET /v1/audio/music/providers`, `provider_details`
  and `declared_models` from `GET /v1/audio/music/provider-details`, and `registered_backends` from
  `GET /v1/capabilities` (sent without the caller's provider key: that route names no provider);
  `list_music_models` reads `GET /v1/capabilities` and `GET /v1/audio/music/models` (one discovery round). A
  backend name is resolved against the server's registered backends by AbstractCore's own rule, with the same
  refusal as locally (AbstractCore 2.42.0's `/v1/audio/music/models` answers an empty list for a name it does
  not register). `resolve_capability_selection` asks the server's own registry
  (`GET /v1/capabilities/{capability}/selection`): a model name resolves remotely too, and a refusal is the
  server's sentence with `named_by` / `named_by_source` (its refusal body carries no `declaring_backends`).
  A server that reports its declarations in `GET /v1/capabilities` (`declared_models`) gives the same
  `declared_models` rows as locally. An AbstractCore 2.42.0 server has neither: its rows are the models its
  plugins list (`declared: null`; `list_music_models` answers `declared_models: null`), and
  `resolve_capability_selection` (its route answers 404) resolves backend names from the registered backends
  and answers a `model` or `route_model` with `available: false`, `supported: false` (not a refusal: the run
  resolves the model on the server). A route that fails (for example `GET /v1/capabilities` answering 401 to an
  unauthenticated request while the server holds an OpenAI key) makes the answer `available: false`, naming the
  route.
- **A failure says what kind it is**: a failed `LLM_CALL` with a non-text output (music, image, voice ...)
  carries `error_details` on the effect outcome, the ledger step (`result.error_details`) and the failed run
  (`RunState.error_details`): `failure_kind` is `request_refused` or `generation_failed`, with `message` (the
  sentence from below, unchanged, = `RunState.error`), `exception` (the raised type), `capability`,
  `named_by` (`request`, `host` or `stored_route`), `named_by_source` (the argument or setting, e.g.
  `provider`, `music_backend`, `output.music route`) and `details`. A refusal is read with AbstractCore's
  `refusal_attributes` (an exception on the explicit cause chain with `request_refused = True`; the runtime
  names no exception class); from a remote server, it is the error body's `error.request_refused: true` (HTTP
  400, or 409 when the host or a stored route named the refused value). A refused request is never retried and
  an HTTP host answers it with 4xx; a generation failure keeps the retry policy (5xx).
- **Which flow nodes need the AbstractCore handlers**: `abstractruntime.visualflow_compiler.LLM_CALL_NODE_TYPES`
  (the node types the compiler lowers to `LLM_CALL`) and `MODEL_CALL_NODE_TYPES` (those plus `agent` and
  `model_residency`). The compiler reads the same set, so a host cannot drift from it.

Generate video:

```python
Effect(
    type=EffectType.LLM_CALL,
    payload={
        "prompt": "Glowing data streams converge into a geometric logo.",
        "output": {
            "modality": "video",
            "task": "text_to_video",
            "provider": "mlx-gen",
            "model": "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
            "format": "mp4",
            "num_frames": 41,
            "fps": 24,
            "steps": 10,
        },
    },
    result_key="video_result",
)
```

Image to video:

```python
Effect(
    type=EffectType.LLM_CALL,
    payload={
        "prompt": "Add a slow camera orbit.",
        "media": {"$artifact": "source_image_artifact_id", "type": "image", "role": "source"},
        "output": {
            "modality": "video",
            "task": "image_to_video",
            "provider": "mlx-gen",
            "model": "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
            "format": "mp4",
        },
    },
    result_key="video_result",
)
```

Transcribe/analyze audio:

```python
Effect(
    type=EffectType.LLM_CALL,
    payload={
        "media": {"$artifact": "audio_artifact_id", "filename": "speech.wav"},
        "output": "text",
    },
    result_key="transcript",
)
```

Generated binary media requires a runtime `ArtifactStore` and is stored there. The persisted result contains artifact references:

```json
{
  "outputs": {
    "image": [
      {
        "modality": "image",
        "task": "image_generation",
        "artifact_id": "...",
        "artifact_ref": {"$artifact": "...", "content_type": "image/png"}
      }
    ]
  }
}
```

LLM-call results that flow through the Core request/output path also expose a replay-safe
`metadata._runtime_resolved_action` summary. `history_bundle` collects those into top-level
`resolved_actions`, so another client can replay which capability family, task, normalized
request/output summary, and effective route actually ran.

Media-only normalized results distinguish orchestration identity from the actual media backend:

- `runtime_provider` / `runtime_model`: the runtime-side orchestration identity, when relevant
- `media_provider` / `media_model`: the actual image/video/voice/music backend identity surfaced from the generated output

Local image and video generation runs in a one-shot subprocess by default: a native backend failure (a Metal abort, a CUDA crash) ends the worker, not the Gateway/Runtime process, and the worker's memory is returned when it exits. The price is a full model load per request. Runtime metadata records `execution_mode="local_one_shot_subprocess"`.

A model you load explicitly (`load_model_residency(task="image_generation", provider=..., model=...)`, the Gateway's `POST /models/load`, the console Load button, a flow's model residency node) is the exception: when every media output of a request names a model resident in the client's capability residency core, the request runs in-process on that loaded pipeline, with no subprocess and no second copy of the weights. The metadata then records `execution_mode="resident_in_process"` and `resident_load_ids`. A pooled client of `create_local_runtime(...)` uses its pool's residency core. Unloading the model (`unload_model_residency`, `POST /models/unload`) returns generation to the subprocess. Requests for a model that is not resident keep the subprocess, so an explicit load is how you opt into in-process execution for that model.

Long-running generated media may expose provider progress callbacks. Runtime offers a transient `on_progress` callback during `LLM_CALL` execution and persists each callback as an `EMIT_EVENT` ledger record named `abstract.progress`. The callback itself is never stored in the effect payload or run vars.

**It is not carried in the payload either.** `Effect.payload` is JSON to every consumer downstream (ledger, SSE stream, host handlers that `json.dumps` it), so the callback travels BESIDE the effect: `Runtime._execute_effect_with_retry` installs it on the `contextvars.ContextVar` in `abstractruntime/core/progress_channel.py` for the duration of the handler call, and `make_llm_call_handler` reads it there into its own params dict — which is what becomes provider kwargs. An explicit `params["on_progress"]` from the caller always wins; an effect with no progress channel is offered `None`, never the previous effect's callback. A handler that hands work to a bare thread must carry the callback object (it does — `params` holds it), not re-read the ContextVar.

### Decisions

A decision is text in, calibrated typed answers out: an `LLM_CALL` whose output spec is `{"modality": "decision", "questions": {...}}`, with the state (the document the questions are about) as the prompt. Optional spec keys: `truncate` (bool), `provider` and `model` (the decision model). `model` may be a `provider/model` handle such as `mlx/jaredpalmer/kev-4b`, `huggingface/ggml-org/Kev-4B-GGUF:Q4_K_M` or `typesafe/jev-latest`; AbstractCore splits it. Without a model the call takes the `output.decision` capability default, so a text runtime on any provider answers decisions once that default is set, and AbstractCore runs the configured decision model. Each question is a `choice`, `noul` or `score` object (`{"type": ..., "instructions": ..., "criteria": ...}`), or AbstractCore's shorthand: a string is a yes/no (`noul`) question, a list is a `choice`. See AbstractCore's [decision models guide](https://github.com/lpalbou/abstractcore/blob/main/docs/decision-models.md) for the question and answer shapes and the available models.

```python
Effect(
    type=EffectType.LLM_CALL,
    payload={
        "prompt": "Shoes arrived two weeks late and in the wrong size.",
        "output": {
            "modality": "decision",
            "model": "mlx/jaredpalmer/kev-4b",
            "questions": {
                "department": {
                    "type": "choice",
                    "instructions": "Which team should handle this?",
                    "criteria": ["returns", "billing", "shipping"],
                },
                "urgent": "Is the customer asking for urgent help?",
            },
        },
    },
    result_key="triage",
)
```

A decision produces no bytes: it needs no `ArtifactStore`, and `outputs` / `resources` are empty. The result carries the answers as JSON in `content`, the System One body in `decision` (`model`, `answers`, `usage`, `latency_ms`, and `truncated` when the state was cut to fit the model), `answers` (= `decision.answers`), and `provider` / `model` naming the decision model that answered. The resolved action id is `decision`. A decision spec receives no derived session prompt-cache key.

```json
{
  "content": "{\"department\": {...}, \"urgent\": {...}}",
  "decision": {"model": "...", "answers": {...}, "usage": {"input_tokens": 212, "output_tokens": 0}, "latency_ms": 41},
  "answers": {
    "department": {"type": "choice", "choice": "returns", "confidence": 0.91, "probabilities": {"returns": 0.91, "billing": 0.07, "shipping": 0.02}},
    "urgent": {"type": "noul", "noul": 0.12}
  },
  "provider": "mlx",
  "model": "jaredpalmer/kev-4b",
  "outputs": {},
  "resources": {}
}
```

Remote and hybrid runtimes post `POST /v1/decisions` on the AbstractCore server (`model` as `provider/model`, `state`, `questions`, `truncate`) and map the server's body to the same result. For a durable child run on an existing run use `decide(...)` on the [run facade](#durable-run-scoped-media-and-comms-execution); in VisualFlow use the `decide` node.

### Text phase feedback (prefill vs generation)

The callback is injected for **every** `LLM_CALL`, not only generated-media ones. AbstractCore decides per PROVIDER whether it has an honest signal (`BaseProvider.supports_text_progress_events()`, default `False`); a provider that has none never calls back, and that run's ledger gains no progress records at all. Providers that do (today: every MLX lane) report the prefill→generation boundary, so a client can replace "Thinking…" with what the call is actually doing.

Text phase payloads carry `kind: "llm"` — the discriminator that separates them from the media shapes on the same event name — plus `phase` (`prefill` | `generate` | `complete`), `prompt_tokens`, `cached_tokens`, `fed_tokens`, `generated_tokens`, `ttft_s`, `tokens_per_second` and `elapsed_s`, on top of the runtime identity (`run_id`, `workflow_id`, `node_id`, `step_id`, `idempotency_key`, `attempt`) every progress payload gets. Keys with no measured value are absent, never zero.

One real record, from a `basic-agent` chat turn on `mlx/Qwen3.5-4B-4bit`:

```json
{"run_id": "6ef69750-…", "node_id": "reason", "status": "completed",
 "effect": {"type": "emit_event", "payload": {"name": "abstract.progress", "scope": "run",
   "payload": {"run_id": "6ef69750-…", "workflow_id": "visual_react_agent_basic-agent_0_0_4_81795ea9_node-2",
               "node_id": "reason", "step_id": "1cdb2c55-…", "attempt": 1,
               "kind": "llm", "phase": "prefill", "event_index": 0, "elapsed_s": 0.045,
               "provider": "mlx", "model": "mlx-community/Qwen3.5-4B-4bit",
               "prompt_tokens": 808, "cached_tokens": 690, "fed_tokens": 118,
               "generated_tokens": 0}}},
 "idempotency_key": "system:progress:1cdb2c55-…:c9c572d067aa"}
```

**Cost.** AbstractCore, not Runtime, bounds the volume: `prefill`, the first-token event and the terminal `complete` always fire, cadence events no closer than 0.5 s apart, for the whole call, never capped by count (ADR-0026). A 3.7 s answer produced 9 records. Runtime appends each already-completed with a uuid suffix, so no progress tick re-parses the ledger.

**Scope.** These records are `scope: "run"` and land in the ledger of the run that made the call. In a chat bundle the `llm_call` runs inside the Agent node's SUBWORKFLOW, so a client sees them only once it follows child ledgers — the same requirement that already applies to the `abstract.status` "Thinking…" event (`result.wait.details.sub_run_id` on the parent's waiting record).

Remote runtimes support chat media by sending OpenAI-compatible data URL content arrays to AbstractCore Server. They also support image generation (`/v1/images/generations`), image edits (`/v1/images/edits` or `/{provider}/v1/images/edits`), image upscaling (`/v1/images/upscale` or `/{provider}/v1/images/upscale`), text-to-video (`/v1/videos/generations`), image-to-video (`/v1/videos/edits` or `/{provider}/v1/videos/edits`), TTS (`/v1/audio/speech`), music generation (`/v1/audio/music`), and STT (`/v1/audio/transcriptions`) with the same artifact-backed result shape, and decisions (`/v1/decisions`) with the typed-answer result shape described under [Decisions](#decisions). The Runtime/Core request surface forwards task-specific media controls including `count`/`n`, `seeds`, ordered `lora_adapters`, and video `flow_shift`. Remote media endpoint calls do not inherit the chat model by default; pass an output-specific `model` only when you want a remote provider/model instead of the server's configured capability default. Remote STT requires exactly one audio media item that resolves to a local file path or artifact-backed temporary file. Remote image edits, image upscaling, and image-to-video require one source image media item resolving to a local path or artifact-backed temporary file. For voice clone/register or reference-guided TTS, use local execution so AbstractCore can use its in-process capability dispatcher. Runtime does not import `abstractmusic` directly; local music support comes through the configured AbstractCore capability stack.

Remote multimodal generation currently supports one `output` selector per `LLM_CALL`. Hybrid runtimes use the same remote LLM/media path as remote mode while executing tools locally. Local runtimes can use AbstractCore's in-process multimodal dispatcher for richer capability plugin behavior.

Local media residency goes through the installed AbstractCore capability plugins (AbstractVision for image/upscale/video, AbstractVoice for TTS/STT, AbstractMusic for music): `load_model_residency` preloads the model in-process and `list_model_residency` lists it. In a pool (`MultiLocalAbstractCoreLLMClient`, what the gateway runs) residency acts on the SAME AbstractCore capabilities the pool's media-only requests run on (its media host): a model a generation loaded and kept resident (AbstractMusic's resident memory mode) is listed and can be unloaded, and a preloaded model is the one the next generation uses (one copy of the weights). A capability-default (route) change is handed to the running media host in place (the next request runs on the new route; nothing is unloaded or rebuilt). Only a change of the pool's provider-agnostic settings (the non-endpoint half of its `llm_kwargs`: timeouts, tracing, a capability plugin's own settings) needs a new media host: every model the host holds is unloaded first, each unload's outcome read, and a media request in flight and the rebuild are mutually exclusive. `set_default_provider_model` / `set_capability_defaults` answer a `DefaultsChange` (truthy when something changed; `to_dict()`: `changed`, `applied` = `now`, `after_running_generation` (saved; requests until the running generation ends still run on the old media host, rebuilt when it ends: `applies_after: "the running generation"`) or `refused` (a model would not unload: nothing was changed, `error` names the model and why), and the `media_host` retire report). A residency `load` answers `loaded_new: true` when it loaded the model now: the plugin's own flag, else its listing (not held before, loaded after). A single `LocalAbstractCoreLLMClient` keeps a residency core of its own (its resident images run there). When no plugin can serve the task, the result is explicit rather than a pretend success:

- `code="model_residency_unsupported"`
- `requires_long_lived_server=true`
- `config_hint` pointing to `ABSTRACTCORE_SERVER_BASE_URL`

Image/video-generation unsupported responses also include `execution_mode="local_one_shot_subprocess"`, the path those requests then take.

When the workflow marks residency as optional (`required=false`), the effect still completes durably but includes `status_hint="warning"` and `degraded=true` so hosts can render the no-op honestly.

Remote auth example:

```python
from abstractruntime.integrations.abstractcore import create_remote_runtime

rt = create_remote_runtime(
    server_base_url="http://127.0.0.1:8000",
    model="openai/gpt-4o-mini",
    headers={"Authorization": "Bearer server-master-key"},
)
```

Then pass a per-request upstream provider key through `params.provider_api_key` only when the AbstractCore server is acting as a provider proxy for that request:

```python
payload = {
    "prompt": "Summarize this in one sentence.",
    "params": {
        "provider_api_key": "sk-provider-key",
        "base_url": "http://127.0.0.1:1234/v1",
    },
}
```

## Live token streaming

A host can show an answer while it is being generated. Streaming is opt-in per run and needs two things:

1. The run asks for it: `run.vars["_runtime"]["stream"] = True`. The value must be a boolean (`False` is an explicit off); `Runtime.start` refuses anything else, such as the string `"true"`, with a `ValueError`.
2. The host registers a sink on the runtime: `runtime.set_live_delta_sink(sink)`.

When both hold, every `LLM_CALL` of the run streams from the provider and the runtime calls `sink(event)` with plain dicts:

```python
{"kind": "llm.delta", "run_id": "…", "parent_run_id": None, "node_id": "reason",
 "call_id": "<step_id>", "seq": 0, "text": "Hello", "channel": "content"}
{"kind": "llm.delta_end", "run_id": "…", "parent_run_id": None, "node_id": "reason",
 "call_id": "<step_id>", "seq": 5, "reason": "completed"}
```

- `parent_run_id` is the emitting run's parent (`None` for a root run), so a host can show a child run's text in its root conversation.
- `call_id` is the `step_id` of the `LLM_CALL` ledger record that later holds the final answer, so a client can replace its live text with the durable result.
- `seq` counts the events of one call from 0, `llm.delta_end` included.
- `channel` is `content` (the answer) or `reasoning` (the model's thinking). Reasoning arrives from the provider's reasoning stream, and inline `<think>…</think>` markup is split out of the content live, so clients can hide or fold it. The markup itself is never sent.
- `reason` is `completed`, `failed`, `cancelled` or `unavailable`. Every live fragment of a call is sent before the call's durable record is written (the last batch is flushed first, and later fragments are dropped); every call then ends with exactly one `llm.delta_end`, sent after that record is in the ledger. Each retry attempt is its own call with its own `call_id`; so is the rare re-run of an attempt interrupted by a stray kill (`<step_id>:reinvoke`), whose interrupted first run ends `cancelled` with `detail: "reinvoked"` (the run goes on; a client can say "reply restarted" rather than "stopped"). A call interrupted because its host stopped on purpose (`EffectInterrupted`) ends `cancelled` with `detail: "interrupted"`: the run is suspended, not stopped, and the call is sent again when the host is back.
- Tool-call markup a local model writes as text (`<tool_call>`, `<|tool_call|>`, `<function_call>`, …) never reaches the live text. AbstractCore already removes it from streamed content; the runtime also stops the live content of a call at the first such marker. The final record carries the tool calls.
- Harmony transcripts (gpt-oss) are split live: the `final` channel streams as content, `analysis` as reasoning, and a tool call (`commentary to=functions.…`) is held back. The framing tokens are never sent.
- Text is coalesced: the first fragment is sent immediately, later fragments are grouped over about 40 ms.

```python
events = []
runtime.set_live_delta_sink(events.append)
run_id = runtime.start(workflow=wf, vars={"_runtime": {"stream": True}})
runtime.tick(workflow=wf, run_id=run_id)
```

**The ledger is unchanged.** Deltas are never persisted. A streamed run records the same `LLM_CALL` result as a non-streamed one (`content`, `reasoning`, `tool_calls`, `usage`, `raw_response`), apart from the `stream` flag in the recorded provider request and the timings the stream measures (`gen_time`, `ttft_ms`). In streaming mode `raw_response` is the provider's terminal chunk.

**Child runs inherit the switch.** Subworkflows, and the delegated children of AbstractAgent loops, receive the parent's `_runtime.stream` unless they set their own value.

**When a call does not stream, it says why.** The call runs non-streamed with the same complete answer, its `llm.delta_end` has `reason: "unavailable"` and a `detail`, and the same detail is recorded on the `LLM_CALL` record as `metadata._runtime_observability.stream_unavailable`:

| `detail` | Meaning |
| --- | --- |
| `usage_unavailable` | The provider cannot report token usage when streaming (for example an OpenAI-compatible server that rejects `stream_options`). The call that lacked usage is reported on its `LLM_CALL` record; if its text had already streamed, its `llm.delta_end` still says `completed` (the reply did stream). Such a record carries `metadata.usage_estimated: true`: without usage, the aborted-generation check judges a streamed answer from its `finish_reason` and text (no terminal reason, or a short reply ending with ":" and no tool call). Later calls on that model run non-streamed only when the provider also reports that its server rejects usage in streams; they stream again as soon as a streamed answer brings usage back (one call in ten streams to re-check). A server that rejects the option but sends usage anyway (LM Studio) keeps streaming. |
| `prompt_cache_unavailable` | Reserved for a provider whose streamed answers do not carry `metadata.prompt_cache` while its non-streamed answers do. No provider is in this case with a current AbstractCore. |
| `structured_output` | Structured or media-output calls are never streamed. |
| `provider_cannot_stream` | The provider answered in one piece. |
| `remote_core` | Remote mode: the AbstractCore server call is not streamed. |
| `node_stream_off` | The `LLM_CALL` payload sets `params.stream: False`. |
| `sink_error` | The host sink raised; the rest of the call was not delivered live. |
| `reinvoked` (with `reason: "cancelled"`) | A stray kill interrupted the call and the runtime re-runs it under a new `call_id`; the run continues and answers. |
| `tool_envelope_holdback` | The whole answer was a tool call (or a channel that is not shown), so no answer text was streamed. |

A streamed call records the same `usage`, `raw_response` and `metadata.prompt_cache` as a non-streamed one; where it cannot, the call does not stream.

**AbstractCore dependency for MLX.** MLX calls with a prompt-cache key stream with a complete record only on an AbstractCore release that puts the prompt-cache record, usage and finish reason on the last streamed chunk. With an older AbstractCore these calls still stream, but their record has no `metadata.prompt_cache`; upgrade AbstractCore to keep streamed and non-streamed records identical.

**Harmony output on raw lanes.** On a provider lane where AbstractCore itself buffers harmony (gpt-oss) output until the end of the answer, the text reaches the sink in one piece when the call ends. Lanes that separate reasoning on the server side (for example LM Studio) stream normally.

**Writing a sink.** The sink is called from the provider's thread, in `seq` order for a given call. Keep it fast: put the event on a queue and return. A sink that raises is switched off for the rest of that call and the call itself continues normally.

## `TOOL_CALLS` payload

```json
{
  "tool_calls": [
    {
      "name": "tool_name",
      "arguments": {"x": 1},
      "call_id": "optional (provider id)",
      "runtime_call_id": "optional (stable; runtime-generated)"
    }
  ],
  "allowed_tools": ["optional allowlist (order-insensitive)"]
}
```

Notes:
- `runtime_call_id` is generated/normalized by the runtime for durability (`src/abstractruntime/core/runtime.py`).
- In remote/passthrough mode, a host/worker boundary can use `runtime_call_id` as an idempotency key.

## Tool execution modes

Tool execution is controlled by the configured `ToolExecutor` (`src/abstractruntime/integrations/abstractcore/tool_executor.py`):

- **Executed (trusted local)**: use `MappingToolExecutor` (recommended) or `AbstractCoreToolExecutor`.
- **Passthrough (untrusted/server/edge)**: use `PassthroughToolExecutor`.
  - The `TOOL_CALLS` handler returns a durable `WAITING` run state.
  - The host executes the tool calls externally and resumes the run with results (`Runtime.resume(...)` / `Scheduler.resume_event(...)`).
- **Approval-gated local execution**: wrap a trusted executor with `ApprovalToolExecutor`.
  - Safe read-only/default bridge tools can run immediately.
  - Riskier or unknown tools return a durable `approval_required` wait.
  - A thin client can resume with `{"approved": true}` to execute the approved calls in-runtime, or `{"approved": false, "reason": "..."}` to return structured tool errors.

Approval example:

```python
from abstractruntime.integrations.abstractcore import (
    ApprovalToolExecutor,
    MappingToolExecutor,
    ToolApprovalPolicy,
    create_local_runtime,
)


def write_file(*, path: str, content: str):
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return {"path": path, "bytes": len(content.encode("utf-8"))}


tools = ApprovalToolExecutor(
    delegate=MappingToolExecutor({"write_file": write_file}),
    policy=ToolApprovalPolicy(),
)
rt = create_local_runtime(provider="ollama", model="qwen3:4b", tool_executor=tools)
```

## Workspace-scoped tools

When a run sets `workspace_root` in its vars, file tools (`read_file`, `write_file`, `edit_file`, `list_files`, `search_files`, `skim_files`, `skim_folders`, …) resolve paths against that folder, and the shell tools (`execute_command`, `shell_exec`, `local_helper_start`) start there. The policy is read from run vars (`src/abstractruntime/integrations/abstractcore/workspace_scoped_tools.py`):

| Run var | Meaning |
| --- | --- |
| `workspace_root` | Base folder for relative paths and the shell's starting folder. Relative roots resolve against `ABSTRACT_WORKSPACE_BASE_DIR` when set. |
| `workspace_access_mode` | `workspace_only` (default: paths stay under the root), `workspace_or_allowed` (also under `workspace_allowed_paths`), or `all_except_ignored` (anywhere except `workspace_ignored_paths`). |
| `workspace_allowed_paths` | Additional workspaces a `workspace_or_allowed` run may use. |
| `workspace_ignored_paths` | Refused workspaces. A more specific allowed workspace inside one stays reachable (see *Nesting* below). |
| `workspace_builtin_deny_prefixes` | The host's own protected folders (for example a gateway's data folder and credential folders), as path prefixes. Anything under one is refused. |
| `workspace_builtin_allow` | Exceptions inside the host's protected folders (for example the run's own folder inside the data folder). The operator's `workspace_ignored_paths` still win over them. |
| `workspace_read_only_paths` / `workspace_writable_paths` | Read-only roots and the writable exceptions inside them (`"/"` = a read-only default). The more specific rule wins. |

Lists accept a JSON array, a JSON array pasted as a string, or newline-separated entries.

- When an `LLM_CALL` offers tools and the run has a workspace scope, the runtime appends a short description of the scope to the system prompt: the root (the run's default working directory); each allowed workspace outside the root with its mode (`(read-only)` or `(read & write)`, from `workspace_read_only_paths` and `workspace_writable_paths`); under `all_except_ignored` the mode of everything else (`Everything else: (read-only)`); the access mode; the authorized roots and the operator's `workspace_ignored_paths`. The host's built-in deny prefixes and allow entries are enforced but never described to the model, so the system prompt stays identical from turn to turn while the host's folders change, and the prompt cache stays warm. A refused path is reported as `Path is not accessible (protected by the host)` without listing the host's rules.
- Child runs (subworkflows and agent delegation) inherit the workspace vars unless they set their own; VisualFlow file and document nodes (`read_file`, `write_file`, `read_pdf`, `write_pdf`, `write_docx`, `write_chart`) apply the same scope.
- **Nesting (most specific row wins).** For a path P (symlinks resolved), the candidates are `workspace_root` (read & write), `workspace_allowed_paths` (not under `workspace_only`) and `workspace_ignored_paths`. The longest candidate that contains P decides: a refused entry refuses, the root or an allowed entry allows; a tie between a refused entry and an allowed one (or the root) at the same path refuses; no candidate falls back to the access mode (`all_except_ignored` allows, the others refuse). The host's built-in protection is absolute: under a `workspace_builtin_deny_prefixes` entry and not under a `workspace_builtin_allow` entry is refused whatever the rows say. So refusing `/Users/me` and allowing `/Users/me/project` makes the project reachable and the rest of `/Users/me` refused; a refused folder inside an allowed one refuses that subtree. AbstractGateway applies the same rule when it validates and computes a run's workspaces.
- **Command sandbox.** `execute_command`, `shell_exec` (the whole persistent session), `local_helper_start` and AbstractAgent's `execute_python` (0.3.18 or newer) start in the workspace and run inside an OS sandbox built from the SAME scope (`sandbox_stamp(scope)`, stamped on every call as the hidden `_sandbox` argument; a model- or payload-supplied value is always replaced). AbstractCore (`abstractcore.tools.sandbox`) applies it: macOS `sandbox-exec`, Linux `bwrap`, Linux Landlock for "Deny everything, allow listed workspaces", or a Windows restricted token for every posture and default mode (AbstractCore 2.39.0 or newer; 2.38.0 sandboxes "Allow everything, refuse listed workspaces" with read & write by default only). Mapping: `all_except_ignored` → "Allow everything, refuse listed workspaces" (`any_except_denied`), otherwise "Deny everything, allow listed workspaces" (`allowed_only`); a `"/"` read-only root → read-only default (`"/"` means everything on every platform, Windows included); each allowed workspace with its mode; refused paths and the built-in protection as they are. The command string is never parsed — `cd ..`, absolute paths, `$(…)`, symlinks and scripts are stopped by the kernel. Where the host cannot sandbox the command (no sandbox, a posture its sandbox cannot express, or an AbstractCore without `abstractcore.tools.sandbox`), the command is refused with one sentence that says why, and the run continues. The entity exec tool runs inside a sandbox limited to the entity's workspace and its whitelisted mounts. The tool result carries `sandbox: {kind, …}` and a `Sandbox: …` line; the stamp rides the tool call in the run's evidence. Hosts set the host policy (the scrubbed environment commands start from, and whether unsandboxed commands are allowed on a host with no sandbox) once at boot through `abstractruntime.integrations.abstractcore.command_sandbox_host` (`configure_host`, `host_policy`, `host_sandbox_kind`, and `host_unprotected_volumes`: the drives the Windows sandbox cannot protect, each with AbstractCore's sentence, `{}` elsewhere and with an AbstractCore before 2.39.0), never by importing AbstractCore.
- **Command results.** `execute_command`, `shell_exec` and `shell_write_stdin` return a dict (the two shell tools since AbstractCore 2.41.0; before, they returned text). `shell_exec` gives `success`, `error`, `command`, `session_id`, `exit_code` / `return_code` (null after a timeout), `pipefail`, `timed_out`, `session_ended`, `not_run`, `output_truncated`, `rendered`, and `sandbox` under a sandbox; `shell_write_stdin` gives `success`, `error`, `session_id`, `exit_code` / `return_code`, `session_ended`, `output_truncated`, `rendered`. For `shell_exec`, `success` is false when the command exits with a non-zero code, when a stage of a pipeline fails (where the shell has pipefail: `pipefail` says so), when the call times out, or when the command ends the session's shell; for `shell_write_stdin`, when its input ends the shell or no session is active. `error` is then one sentence (`Command failed (exit code 1)`, `Command timed out after 120s; ...`). The runtime records that call as a failed tool result, `{"success": false, "error": <that sentence>, "output": <the tool's dict>}`, in the run's vars and in the ledger; the dict is stored as an object (`execute_command`'s large `stdout` / `stderr` go to attachments, as before). `rendered` is the text a model reads: the new-session notice when a session starts, `exit_code: N`, what the command printed and the failure line; after a timeout, a timed-out notice and what was printed so far. AbstractCore bounds that text (a long failing output keeps its start and its end), so a shell result stays inline in the ledger. Every place that turns a tool result into text uses one rule (`abstractruntime.rendering.tool_results.tool_result_text`): a result whose output has `rendered` reads as that text, for a success and for a failure; otherwise a failure reads as its error sentence followed by its output (JSON for an object or a list) and a success as its output. AbstractAgent's loops show `rendered` the same way. In the Runtime that rule gives the Agent node's transcript (what the model reads on its next turn), the MCP worker's text (`docs/mcp-worker.md`; a call that failed on an MCP worker has no `output` here, its `error` is that text), the Format Tool Results line, the agent trace report, and the `result` of a VisualFlow Call Tool node for a failed call (`success` is false, `raw` keeps the whole outcome; for a success `result` is the tool's output). Code that read `shell_exec`'s result as text reads `output["rendered"]`.
- **Browser probe.** A local `browser_probe` target (a path or a `file://` URL) is walled like `read_file`'s path and carries the same `_sandbox` stamp: AbstractCore 2.25.1 serves the page to the browser from a loopback origin that answers only for files this scope can read (never `file://`). Remote `http(s)://` targets carry no stamp.

## Prompt-cache control plane and durable blocs

AbstractRuntime's AbstractCore integration exposes a public host-control facade for prompt-cache, durable bloc/KV prompt-cache operations, and model-residency operations:

- `get_abstractcore_host_facade(runtime)`
- `AbstractCoreHostFacade`
- `get_prompt_cache_capabilities(...)`
- `get_prompt_cache_stats(...)`
- `prompt_cache_set(...)`
- `prompt_cache_update(...)`
- `prompt_cache_fork(...)`
- `prompt_cache_clear(...)`
- `prompt_cache_prepare_modules(...)`
- `list_prompt_cache_exports(...)`
- `prompt_cache_export(...)`
- `prompt_cache_import(...)`
- `upsert_text_bloc(...)`
- `get_bloc_record(...)`
- `list_blocs(...)`
- `get_bloc_kv_manifest(...)`
- `ensure_bloc_kv_artifact(...)`
- `load_bloc_kv_artifact(...)`
- `list_bloc_kv_artifacts(...)`
- `delete_bloc_kv_artifact(...)`
- `prune_bloc_kv_artifacts(...)`
- `delete_bloc(...)`
- `get_model_residency_capabilities(...)`
- `list_model_residency(...)`
- `load_model_residency(...)`
- `unload_model_residency(...)`
- `lock_model_residency(...)`
- `unlock_model_residency(...)`
- `get_context_estimate(...)`
- `get_memory_snapshot(...)`
- `list_session_prompt_caches(...)`
- `clear_session_prompt_caches(...)`

Behavior by execution mode:

- **Local** (`MultiLocalAbstractCoreLLMClient` / `LocalAbstractCoreLLMClient`): delegates to the in-process AbstractCore provider and normalizes responses into the same JSON-safe shape used by the endpoint.
- **Remote / Hybrid** (`RemoteAbstractCoreLLMClient`): proxies `/acore/prompt_cache/*`, `/acore/models/*`, and `/acore/memory` on the configured AbstractCore server.
  - When the remote target is the multi-provider AbstractCore server proxy rather than a direct AbstractEndpoint, callers can forward upstream `base_url` through these prompt-cache methods. Per-request provider key overrides supplied as `api_key` / `provider_api_key` are converted to `X-AbstractCore-Provider-API-Key` headers, not request bodies or query strings.
  - For durable bloc/KV methods, `base_url` takes precedence over local loaded-runtime selectors. Runtime omits `provider`, `model`, and `runtime_id` when `base_url` is supplied so Core takes the upstream endpoint branch cleanly.

Contract notes:

- Capability discovery is explicit: callers can branch on `capabilities.mode` (`none`, `keyed`, `local_control_plane`) and `supports_*` flags.
- Unsupported operations return structured payloads with `supported=false`, `operation`, `code`, and `capabilities`.
- When a provider reports `mode=local_control_plane` (for example MLX, or GGUF models whose llama.cpp chat format has an exact cached renderer), the runtime can maintain a compartmentalized `system | tools | history` cache path automatically.
- When a provider reports `mode=keyed`, the runtime still forwards stable `prompt_cache_key`s but skips module preparation/fork/update orchestration.
- This surface is intentionally host-oriented; the runtime effect handlers still only use prompt caching during LLM execution, and gateway/CLI hosts manage prompt caches and durable bloc/KV artifacts through the public facade instead of reaching through to provider internals.
- Automatic per-session prompt-cache keys are enabled by `run.vars["_runtime"]["prompt_cache"]`, `LLM_CALL.params.prompt_cache_key`, or the Runtime-owned `ABSTRACTRUNTIME_PROMPT_CACHE` process default. Gateway-specific prompt-cache env vars should be translated by Gateway into `_runtime.prompt_cache`.
- Durable exact reuse uses `LLM_CALL.params.prompt_cache_binding`. If a binding includes `key`, Runtime adopts it as the effective cache key, rejects mismatches before provider execution, and skips auto-derived session-key injection for that call.
- Automatic prompt-cache key derivation is text/chat-only. Non-text output selectors such as image, voice, music, decision, and transcription may carry an explicit `prompt_cache_binding`, but Runtime does not derive a session cache key for them.
- Local Runtime owns the bloc store root policy:
  - default local root: `~/.abstractruntime/blocs`
  - default file-runtime root: `<base_dir>/blocs`
  - explicit `bloc_root_dir=...` overrides are allowed when hosts need a different root
- The three prompt-cache tracks are distinct:
  - session prompt cache: best-effort volatile reuse
  - durable bloc prompt cache: exact reuse through bloc/KV/binding
  - host-local prompt-cache export/import admin: optional operator tooling
    around live local provider cache state, separate from durable workflow
    memory
- `get_memory_snapshot(...)`, `list_session_prompt_caches(...)`, `clear_session_prompt_caches(...)`, `lock_model_residency(...)`, `unlock_model_residency(...)`, and `get_context_estimate(...)` are optional in the LLM-client contract. A configured client that does not implement one still binds to the facade; the facade answers `{"ok": false, "supported": false, "operation": ...}` for that call instead of failing at construction time.
- `lock_model_residency(...)`, `unlock_model_residency(...)`, and `get_context_estimate(...)` accept an optional payload mapping and/or keyword arguments. Keyword arguments merge over a copy of the payload and win on key conflicts; the first positional argument is only ever the payload mapping, and a non-mapping positional raises `TypeError`.

Host-side prompt-cache example:

```python
from abstractruntime.integrations.abstractcore import (
    create_local_runtime,
    get_abstractcore_host_facade,
)

rt = create_local_runtime(provider="mlx", model="mlx-community/Qwen3-4B-4bit")
facade = get_abstractcore_host_facade(rt)

caps = facade.get_prompt_cache_capabilities()
if caps.get("capabilities", {}).get("supports_prepare_modules"):
    facade.prompt_cache_prepare_modules(
        namespace="assistant",
        modules=[
            {"module_id": "system", "system_prompt": "You are concise."},
            {"module_id": "tools", "tools": [{"name": "read_file", "parameters": {"type": "object"}}]},
        ],
    )
```

Host-side durable bloc example:

```python
from abstractruntime.integrations.abstractcore import (
    create_local_file_runtime,
    get_abstractcore_host_facade,
)

rt = create_local_file_runtime(
    base_dir="./runtime-data",
    provider="mlx",
    model="mlx-community/Qwen3-4B-4bit",
)
facade = get_abstractcore_host_facade(rt)

record = facade.upsert_text_bloc(
    path="assistant/system.txt",
    content="Long-lived system prompt or memory text",
)
artifact = facade.ensure_bloc_kv_artifact(
    provider="mlx",
    model="mlx-community/Qwen3-4B-4bit",
    sha256=record["sha256"],
)
loaded = facade.load_bloc_kv_artifact(
    provider="mlx",
    model="mlx-community/Qwen3-4B-4bit",
    sha256=record["sha256"],
)

binding = loaded["artifact"]["prompt_cache_binding"]
```

Host-local prompt-cache export/import example:

```python
saved = facade.prompt_cache_export(
    name="orbit-cache",
    key="sess:orbit",
    q8=True,
)
listed = facade.list_prompt_cache_exports()
loaded_cache = facade.prompt_cache_import(
    name="orbit-cache",
    key="loaded:orbit",
    clear_existing=True,
)
```

Host-local export/import contract:

- This surface is **local-only**. Remote and hybrid runtimes return structured
  `prompt_cache_local_only` payloads instead of proxying host filesystem state
  through Core Server.
- Runtime owns the export root policy:
  - default local root: `~/.abstractruntime/prompt_cache_exports`
  - default file-runtime root: `<base_dir>/prompt_cache_exports`
  - explicit `prompt_cache_export_root_dir=...` overrides are allowed when a
    host needs a different local catalog root
- Exports stay partitioned by provider/model under that root, so the same
  logical export name can coexist safely across different local backends.
- This is a **secondary operator/admin feature**, not the primary durable app
  contract. For replay-safe exact reuse inside workflows, prefer
  `prompt_cache_binding` from durable bloc/KV artifacts instead.

Host-side durable bloc lifecycle example:

```python
records = facade.list_blocs()
artifacts = facade.list_bloc_kv_artifacts(bloc_id=record["record"]["bloc_id"])

# Preview a safe delete first.
preview = facade.delete_bloc_kv_artifact(
    bloc_id=record["record"]["bloc_id"],
    artifact_path=artifacts["artifacts"][0]["artifact_path"],
    dry_run=True,
)

# Remove one derived KV artifact but keep the durable text bloc.
facade.delete_bloc_kv_artifact(
    bloc_id=record["record"]["bloc_id"],
    artifact_path=artifacts["artifacts"][0]["artifact_path"],
    clear_loaded=True,
)

# Remove the whole bloc and all derived artifacts under it.
facade.delete_bloc(
    bloc_id=record["record"]["bloc_id"],
    clear_loaded=True,
)
```

Then use the binding in a normal runtime `LLM_CALL`:

```python
Effect(
    type=EffectType.LLM_CALL,
    payload={
        "prompt": "Use the durable cached prefix.",
        "params": {"prompt_cache_binding": binding},
    },
    result_key="llm",
)
```

### Storage semantics

- For **local** and **local-file** runtimes, `upsert_text_bloc(...)` persists one durable text snapshot under the Runtime-owned bloc root. Runtime chooses the root (`~/.abstractruntime/blocs` by default, or `<base_dir>/blocs` for `create_local_file_runtime(...)`), while AbstractCore's `FileBlocStore` defines the on-disk layout under that root.
- Within one bloc root, the durable source of truth is **content-addressed by SHA256**. Re-upserting the same text/file hash reuses or updates the same bloc record; it does not intentionally create several independent bloc copies under that same root.
- Deduplication is therefore **per bloc root**, not global across every Runtime instance. If several runtimes should share one durable bloc store, point them at the same `bloc_root_dir`. Separate roots intentionally isolate storage and can hold separate copies of the same text.
- The durable text bloc and the provider/model cache are different layers:
  - one bloc: durable extracted text plus metadata
  - zero or more derived KV artifacts: one per `(provider, model)` pair, stored under that bloc's `kv/` area
- Derived KV artifacts are **not portable** across providers or models. The same text bloc can legitimately have several provider/model-native artifacts, but each artifact remains tied to one provider/backend/model rendering path.
- `prompt_cache_binding` is a request-time proof that a specific runtime cache key still points at the exact loaded bloc artifact. It is not the durable text itself.
- For **remote** and **hybrid** runtimes using `base_url`, Runtime does not create its own local bloc copy; it proxies the bloc/KV operation to the configured AbstractCore server or upstream endpoint, and that remote side owns the store.

### Lifecycle operations

- Runtime exposes public host methods for:
  - listing durable bloc records
  - listing provider/model KV artifacts under those blocs
  - deleting one derived KV artifact while keeping the bloc text
  - pruning matching KV artifacts by filter
  - deleting one durable bloc and, by default, its derived KV artifacts
- Safety behavior mirrors the public AbstractCore contract:
  - `dry_run=True` previews the delete/prune result without mutating storage
  - `clear_loaded=True` clears matching live prompt-cache keys before deletion when the relevant provider/model is resident in the current runtime or the remote Core server
  - `force=True` bypasses that safety check and should be treated as an explicit operator choice
- `delete_bloc_kv_artifact(...)` deletes exactly one artifact. If the selector matches several provider/model artifacts, Runtime returns a structured error rather than guessing.
- `delete_bloc(...)` removes the durable text bloc itself. By default it also removes derived KV artifacts under that bloc; pass `delete_kv=False` only if you intentionally want to leave those artifacts behind.

### Session prompt-cache attribution and lifecycle

When Runtime derives the session-scoped prompt-cache key for a text/chat `LLM_CALL`, the LLM client stamps session attribution — `session_id`, `run_id`, `workflow_id`, `node_id`, and `namespace` — into the cache entry's metadata after each generate that used the derived key. Local clients stamp through the provider's public key-meta contract; remote clients post `POST /acore/prompt_cache/key_meta` to the configured AbstractCore server, and skip the stamp when the server does not expose that route. Stamping is best-effort and never affects the LLM call result.

Caller-owned keys are deliberately never stamped: an explicit `LLM_CALL.params.prompt_cache_key`, a `prompt_cache_binding` key, or a `_runtime.prompt_cache.key` override may be shared across sessions, so session-scoped clearing never touches them.

Hosts inspect and manage session caches through the facade:

- `list_session_prompt_caches(session_id=None)` returns `{"ok": true, "caches": [...]}` with one row per live cache key: `key`, `provider`, `model`, `runtime_id`, `session_id`, `token_count`, `bytes`, `created_at_s`, `last_used_at_s`, and the raw `meta`. Fields the backend does not report are `null` (`last_used_at_s` currently is). Without a filter, all live keys are listed; keys without attribution carry `session_id: null`.
- `clear_session_prompt_caches(session_id)` enumerates the session's keys and clears them one by one. It returns `{"ok": true, "cleared": [...], "count": <successes>}` with a per-row `cleared` flag; per-key failures are reported in the rows rather than raised. A `session_id` is required.
- `get_memory_snapshot()` returns the Core-owned host memory snapshot: `ram` (total/available/used), `process` (`rss_bytes`), and `device` (backend, allocated/total/free bytes; `null` where the backend has no query). To confirm that an unload released memory, compare `device.allocated_bytes`; process RSS is not a reliable release signal because freed device buffers can return to the process heap.

Session caches outlive runs by design: completing a run does not clear the session's caches, so later runs in the same session keep their warm prefixes. Caches go away when a host clears them explicitly, when the owning model is unloaded (`unload_model_residency` clears the provider's cache stores and Runtime's client-side mirrors), or when the provider evicts them.

```python
snapshot = facade.get_memory_snapshot()
caches = facade.list_session_prompt_caches(session_id="support-session-1")
result = facade.clear_session_prompt_caches("support-session-1")
```

## Models, engines and host jobs (config facade)

AbstractCore implements the model browser, the local-engine installer and a
host job registry. These passthroughs need AbstractCore 2.20.0 or newer;
the current Runtime base install requires AbstractCore 2.43.0 or newer.
AbstractCore 2.15.1 is the first release that records who cancelled a job.
`abstractruntime.integrations.abstractcore.config_facade`
passes them through unchanged, so a host such as AbstractGateway serves the same
payloads as `abstractcore models|engines … --json` and the `/acore/*` routes
without importing AbstractCore itself.

| Function | Returns |
|---|---|
| `host_profile(refresh=False)` | `host_profile_v1`: OS, accelerator, memory ceiling, free disk per model store |
| `engine_inventory(probe=False)` | `engines_status_v1`: Ollama, LM Studio, MLX, llama.cpp, vLLM, Hugging Face; installed, running, install plan |
| `engine_status(engine_id, probe=False)` | one engine row |
| `engine_install_plan(engine_id)` | the fixed install command (`argv`), method, download URL and notes for this host |
| `engine_download_url(engine_id)` | the vendor download page |
| `engine_install(engine_id, dry_run=False, force=False, allow=None)` | a `host_job_v1` job of kind `engine_install` |
| `model_catalog(q=None, engine=None, fits_only=False, hub=False)` | `model_catalog_v1`: downloadable models with presence and a fit verdict |
| `list_installed_models(provider=None)` | `models_installed_v1`: installed models per engine, with sizes |
| `model_delete_blockers(provider, artifact)` | what would stop a delete (reads only) |
| `delete_model_artifact(provider, artifact, dry_run=False, force=False)` | a `host_job_v1` job of kind `delete` |
| `start_model_download_job(provider, artifact, dry_run=False)` | a `host_job_v1` job of kind `download` (single-flight per artifact) |
| `host_jobs_list(kind=None, status=None)` | `{"schema": "host_jobs_v1", "jobs": [...]}`, newest first, including jobs started by other processes on the host |
| `host_job(job_id)` / `host_job_cancel(job_id, *, by="api", user=None)` | one job, or `None` when the id is unknown; a cancel records `by` (`api`, `console`) and the signed-in `user` on the job (`cancelled_by`, `cancelled_by_user`, `ended_reason`; AbstractCore 2.15.1+) |
| `console_fragment(kind)` | AbstractCore's embeddable web screen (`models` or `engines`): `{"html", "js", "css"}` |
| `models_engines_support()` | `{"available", "abstractcore_version", "required", "missing"}`; never raises |

Job-starting calls run in the background and return the queued job; a dry run
(and `run_inline=True`) finishes on the calling thread and returns the finished
job.

Errors a host can map to HTTP statuses:

- `AbstractCoreTooOld` (a `NotImplementedError`): the installed AbstractCore
  predates these modules. The message names the installed version and the
  upgrade command. Map it to 501.
- `RuntimeError`: AbstractCore is not installed. Map it to 503.
- `HostActionRefused`: a refusal with `status_code` and `payload()`. Examples:
  403 `not_allowed` (engine installs disabled by the host's policy), 404
  `not_found` / `unknown_engine`, 409 `busy` (an engine install is already
  running), 409 `refused` with `delete_blockers` (the model is loaded or shares
  a cache; pass `force=True` to override).

```python
from abstractruntime.integrations.abstractcore import config_facade as core

core.engine_inventory(probe=True)["engines"][0]["install"]["argv"]  # e.g. ["brew", "install", "ollama"]
job = core.engine_install("ollama", dry_run=True)                    # finished job, nothing runs
try:
    core.delete_model_artifact("ollama", "qwen3:8b", dry_run=True)
except core.HostActionRefused as refused:
    print(refused.status_code, refused.payload())
```

## Model residency listings

`list_model_residency(...)` relays Core-owned residency truth (ADR-0007) and, for text-generation listings, includes the whole host:

- Local and multi-local runtimes merge AbstractCore's host-wide loaded-model sweep into the listing, so models resident on host-local provider servers (for example Ollama or LM Studio) appear even when they were not loaded through this runtime. Sweep-only rows carry `source: "provider_server"` and no `task` label — Runtime relays what the sweep reports and does not invent task assignments. Remote runtimes receive the same host-wide view from the Core server.
- Rows for models this runtime loaded win deduplication against sweep rows and absorb the sweep's `size_bytes` / `size_vram_bytes` when they lack their own.
- Provider-reported size extras are normalized across local and remote listings: `size` is surfaced as `size_bytes` and `size_vram` as `size_vram_bytes`, with the original fields kept.
- Local text rows carry AbstractCore's registry-declared `modalities` (capability route keys such as `input.text`, `input.image`, `output.text`). When the registry has no entry for the model, the field is omitted rather than guessed. When the provider instance reports its vision lane unusable, `input.image` is removed and `modalities_note: "vision_unusable"` records the divergence.
- Local rows also carry the serving host's identity (`host_id`, `host_name`) from AbstractCore's host-info utility; rows already carrying another host's attribution — for example sweep rows — are not overwritten. Remote listings relay the Core server's rows verbatim, including the server's host identity; Runtime never re-stamps them with the client's identity.
- Rows report lock truth: rows for models this runtime manages carry `locked` and `lockable: true`, while sweep-only provider-server rows carry `lockable: false` because this runtime cannot enforce a lock on them. Lock state is runtime-owned — provider claims cannot supply or override `locked`, `lockable`, or `locked_at`. `pinned` is a truthful alias of `locked` (same value, Core parity), never the default-identity flag: `default` alone marks the client's default pair, so a configured capability default is never presented as pinned or loaded.
- Local and multi-local listings also show every model the process itself still holds, even when this runtime's pool no longer references it: MLX and HuggingFace text models (`provider_state: "resident_via_other_holders"`, with `process_holders` and `held_bytes`; HuggingFace holders are full copies of the weights), and in-process embedding models as `task: "embedding"` rows with `runtime_id` `local:embedding:huggingface:<model>`, `backend: "embeddings"`, `process_holders` and `held_bytes`.
- An unload of a capability model (image, voice, music ...) succeeds only on positive evidence from the plugin
  (first match wins): an `error` -> `unloaded: false, ok: false`, `reason` its code (`in_use` while a
  generation holds the model) and `error` its sentence; `state: "failed"` -> `ok: false`, `reason:
  "unload_failed"`; `unloaded: true` or `state: "unloaded"` -> `unloaded: true, ok: true`; `state:
  "not_loaded"` -> `unloaded: false, ok: true, reason: "not_loaded"`; `loaded` / `resident` still true ->
  `ok: false, reason: "still_loaded"`; `unloaded: false` alone -> `ok: false, reason: "not_unloaded"`;
  anything else (an empty or unreadable answer) -> `ok: false, reason: "no_outcome"`.
- Every row the listing serves can be unloaded by its `runtime_id` alone. `unload_model_residency(runtime_id=...)` reads the task, provider and model from any `local:<task>:<provider>:<model>` id (text, TTS, STT, image, music or embedding) and finds a backend's own id (for example an image backend's `diffusers/<model>`) in the current listing.

## Unloading and switching models

- Unloading an in-process model (MLX, HuggingFace, embeddings) frees it from every holder in the process, not only from this runtime's instance, and the result carries a `process_eject` report. The result is `ok: false` when weights remain in memory. An embedding model loads again on the next embedding request.
- Changing the default text model (`set_default_provider_model`, which the gateway calls when the console default changes) unloads the previous in-process model, unless the pool still uses it or it is locked. The previous model is freed before the new default is loaded, so the two are never in memory together. If the previous model is still generating, the switch does not cancel that call; the model is unloaded when the call ends.
- A model is unloaded only when nothing else in the process still uses it: other services and users, entity runtimes and the AbstractCore server's runtimes register the models they pool, override, lock, are loading or use as their default, and the unload skips a model any of them uses. Multi-local clients (the client `create_local_runtime(...)` builds) register these claims; a standalone `LocalAbstractCoreLLMClient` does not, so a host that shares a process between several runtimes should build them with `create_local_runtime(...)`.
- The switch unload and the failed-load cleanup need an AbstractCore release with the process residency claim registry (`abstractcore.providers.process_residency.eject_unclaimed`). With an older AbstractCore the previous model stays loaded and `last_switch_ejects` reports `skipped` with the reason; unload it explicitly or upgrade AbstractCore. `list_model_residency` diagnostics list `pending_ejects` (waiting for a running call to end) and `last_switch_ejects` (unloaded, kept because it is still in use, or failed, with the reason).
- A process that never generates (for example an HTTP front end beside a separate runner process) can skip loading the default model: call `set_default_model_warmup(False)` (`abstractruntime.integrations.abstractcore.llm_client`, process-wide, no environment variable) once before building its runtimes. A `MultiLocalAbstractCoreLLMClient` then builds its default client at the first call instead of at construction and on a default switch. Default on; `default_model_warmup()` reads it.
- Chat compaction summarizes a run with the model the run uses. Only a run with no model of its own is summarized with the current default model; the summarizer does not keep the model that was the default at startup.
- A load with `ttl_s` or `keep_alive` for an in-process model, or for a model that is already loaded, lists them under `unsupported_options` with a warning. A load that fails part-way unloads what it loaded.
- Changing a capability default (image, voice, music) unloads the models the old capability routes had loaded before the new routes take effect.
- An in-process model (MLX, transformers, GGUF) has no per-load TTL: a load with `ttl_s` or `keep_alive` reports them under `unsupported_options`, with a warning. AbstractCore's idle unload applies instead (ADR 0012): a model no call has used for the idle-unload time (60 minutes by default) is unloaded; a locked model never is, and a running call is never interrupted. The next call loads it again.
- `set_model_idle_unload(seconds)` (host facade and both local clients) sets that time for the process; `None` or `0` turns it off. A refused value (negative, not a number) answers `ok: false` and leaves the setting unchanged. Local residency rows of in-process text models carry `idle_unload_s`, `last_used_at` and `idle_unload_at` (epoch seconds; `None` when the setting is off, the model is locked or a call is running), and Core's `in_use` (a call is running on it) and `locked_by` (the owners whose lock keeps it loaded, other accounts included), passed through unchanged.
- `set_model_residency_locks(locks)` makes the locked models exactly `locks` (`[{"provider", "model"}]`): listed models that are resident are locked, missing ones are loaded then locked, the others are unlocked; each pair reports its own outcome. A lock names a provider and a model; the `base_url` of a configured endpoint is not part of the key. A host stores its "Keep loaded" set and calls it at start. Both setters are `set_` names, so a host that rebuilds its client (the gateway's model host after a restart) replays them.

## Model residency locks and context estimates

The host facade and all execution modes expose model-residency lock controls and a context-fit estimate relay:

- `lock_model_residency(payload=None, **kwargs)`
- `unlock_model_residency(payload=None, **kwargs)`
- `get_context_estimate(payload=None, **kwargs)`

Each accepts an optional payload mapping and/or keyword arguments; keyword arguments win on conflicts. Locks apply to text-generation runtimes only — a request naming another task returns a structured `model_residency_unsupported` payload instead of being relayed onto a text runtime.

**Lock rule (all execution modes): lock requires provider-verified residency.** A lock is a promise the model stays in memory, so it only applies to a model the provider verifies as resident (`provider_resident: true`). A warm client or configured default alone is configuration, not memory — locking a non-resident pair refuses with `{"ok": false, "error": "model_not_resident", ...}`; load the model first (load with `lock: true`) to lock it at load time. Unlock never requires residency, so a locked-but-since-evicted pair can always be released.

Lock behavior by execution mode:

- **Local / multi-local**: the lock is enforced client-side per `(provider, model)` pair. `unload_model_residency` refuses a locked pair with a soft `{"ok": false, "error": "model_locked", ...}` payload — never an exception. Passing `force=true` unloads the pair, and the lock is released only after the provider unload succeeds; a failed forced unload leaves the pair resident and locked. For Ollama, lock and unlock also apply the server-side `keep_alive` knob best-effort (`-1` on lock, the `"5m"` default on unlock) and report the outcome under `provider_side` (`supported` / `applied` / optional `detail`); the client-side flag remains the enforcement truth for every provider, so a knob failure does not fail the lock. Because the knob rides Ollama's native load request, unlocking a pair whose model was since evicted skips the keep-alive restore (`applied: false` with a detail) — unlock never loads a model back as a side effect, and the residency-required lock rule prevents the lock-side equivalent.
- **Remote / hybrid**: `lock_model_residency` and `unlock_model_residency` relay `POST /acore/models/lock` and `POST /acore/models/unlock` on the configured AbstractCore server, which owns the lock (and enforces the same residency-required rule). When the server refuses to unload a locked runtime with HTTP 409, `unload_model_residency` converts that refusal into the same structured `{"ok": false, "error": "model_locked", "status_code": 409, ...}` payload instead of raising; a lock refused for a non-resident model (HTTP 409) is likewise converted to `{"ok": false, "error": "model_not_resident", "status_code": 409, ...}`. `force` rides the unload request body only when true. Transport or server errors from these residency operations report `supported: true`; `supported: false` is reserved for a client that does not implement the operation at all.

Request selectors:

- Address the runtime with explicit `provider` / `model` fields or with a `runtime_id`. Local clients accept `local:text_generation:<provider>:<model>` runtime ids; a runtime id that does not address a local text runtime returns a not-found payload rather than acting on a runtime the caller did not name. A request with no selector at all applies to the client's own default identity.
- Locking requires the pair to be warm in the local client or pool AND provider-verified resident (the lock rule above). Unlocking additionally reaches a locked pair whose pooled client is no longer warm, so a lock can always be released.

When a multi-local pool re-points its default provider/model, locked pairs are exempt from the pool eviction so their in-process weights stay resident behind the lock. The one exception is a locked pair that becomes the new default identity itself: its pooled client is rebuilt with the new connection settings and its lock is cleared (logged as a warning); re-lock to pin the rebuilt client.

`get_context_estimate(...)` relays AbstractCore's analytical context-fit estimator. Local and multi-local clients call the estimator in-process, defaulting `provider` / `model` to the client's identity when omitted; remote clients relay `GET /acore/models/context_estimate` with `provider`, `model`, and an optional integer-coerced `context_length`. The estimator response is relayed verbatim — including the tri-state `fits_weights` / `fits_requested_context` split, `predicted_max_context` (the context that fits beside the weights), and `budget_bytes` (real-ceiling budget; basis and reserve stated in `notes`); it is advisory only — no Runtime load path gates on it. When the local estimator utility is unavailable, the call degrades to `{"ok": false, "supported": false, "operation": "context_estimate", ...}`.

Example:

```python
facade = get_abstractcore_host_facade(rt)

locked = facade.lock_model_residency(provider="ollama", model="qwen3:4b")
refused = facade.unload_model_residency(provider="ollama", model="qwen3:4b")  # model_locked payload
unloaded = facade.unload_model_residency(provider="ollama", model="qwen3:4b", force=True)
fit = facade.get_context_estimate(provider="ollama", model="qwen3:4b", context_length=32768)
```

### `MODEL_RESIDENCY` effect operations

The `MODEL_RESIDENCY` effect supports the operations `list_loaded`, `load`, `unload`, `lock`, and `unlock`, so workflows can author residency control durably:

```json
{"operation": "lock", "provider": "ollama", "model": "qwen3:4b"}
{"operation": "unlock", "runtime_id": "local:text_generation:ollama:qwen3:4b"}
{"operation": "unload", "provider": "ollama", "model": "qwen3:4b", "force": true, "required": false}
```

`lock` / `unlock` accept the same selector fields as the client methods (`task`, `provider`, `model`, `runtime_id`, plus `base_url` / `timeout_s` / provider-key overrides for remote relays). On `unload`, `force` is forwarded only when it is authored in the effect payload. All residency operations keep soft-fail semantics: unless the payload sets `required: true`, a refusal such as `model_locked` completes the step with `status_hint: "warning"` and `degraded: true` instead of failing the run.

## Host-local comms and Telegram wrappers

Runtime also exposes the remaining Gateway-facing host/operator wrappers for
email and Telegram:

- `get_abstractcore_host_facade(runtime)` includes:
  - `list_email_accounts(...)`
  - `list_emails(...)`
  - `read_email(...)`
  - `send_email(...)`
- `abstractruntime.integrations.abstractcore.email_facade` re-exports AbstractCore's mail library
  (`abstractcore.comms.email`: accounts, store, vault, `guarded_send`, policy, OAuth2, typed errors,
  `legacy`) for hosts that manage per-user accounts ([email.md](../email.md))
- `abstractruntime.integrations.abstractcore.telegram_facade` exposes:
  - `TelegramTdlibNotAvailable`
  - `bootstrap_telegram_auth_from_env(...)`
  - `get_global_telegram_client(start=False)`
  - `stop_global_telegram_client()`
  - `send_telegram_message(...)`

Contract notes:

- These are **host-local** wrappers over current public AbstractCore tool
  modules. They do not proxy through the remote AbstractCore server.
- The host facade email methods act for the process's own AbstractCore
  account (single-user installs). Once a runtime in the process has an email
  resolver, they answer `email_not_configured`; a multi-user host binds each
  run to its user's account instead ([email.md](../email.md)).
- They are intentionally **nondurable**. They do not write Runtime run history
  on their own.
- Direct `send_email(...)` on the host facade and direct
  `telegram_facade.send_telegram_message(...)` are for operator-owned
  host-local flows only. If the outbound send belongs to a workflow/run, prefer
  the durable run facade methods shown below.
- Even for **remote** and **hybrid** runtimes, they still use the current host
  process env/config, local TDLib installation, and the host's own outbound
  network access.
- The Telegram global client is process-wide, not runtime-instance scoped.

Host-side operator example:

```python
from abstractruntime.integrations.abstractcore import (
    create_local_runtime,
    get_abstractcore_host_facade,
)
from abstractruntime.integrations.abstractcore.telegram_facade import (
    TelegramTdlibNotAvailable,
    bootstrap_telegram_auth_from_env,
    send_telegram_message,
)

rt = create_local_runtime(provider="ollama", model="qwen3:4b")
facade = get_abstractcore_host_facade(rt)

accounts = facade.list_email_accounts()
sent = facade.send_email(
    ["ops@example.com"],
    "Runtime status",
    body_text="All green.",
)

try:
    bootstrap = bootstrap_telegram_auth_from_env(timeout_s=30)
except TelegramTdlibNotAvailable:
    bootstrap = {"success": False, "error": "TDLib is not installed on this host."}

notify = send_telegram_message(chat_id=123456, text="Runtime check complete.")
```

## Discovery snapshots

AbstractRuntime's AbstractCore integration also exposes a public host discovery facade for snapshot/query reads:

- `get_abstractcore_discovery_facade(runtime)`
- `AbstractCoreDiscoveryFacade`
- `list_providers(...)`
- `list_provider_models(...)`
- `get_model_capabilities(...)`
- `get_voice_catalog(...)`
- `list_tts_models(...)`
- `list_stt_models(...)`
- `list_music_providers(...)`
- `list_music_models(...)`
- `resolve_capability_selection(capability, provider=, model=, route_backend=, route_model=)`
- `list_vision_provider_models(...)`
- `list_cached_vision_models(...)`

Behavior by execution mode:

- **Local** (`MultiLocalAbstractCoreLLMClient` / `LocalAbstractCoreLLMClient`): uses public AbstractCore registries,
  capability facades, and local vision cache inspection to return JSON-safe snapshot payloads.
- **Remote / Hybrid** (`RemoteAbstractCoreLLMClient`): proxies `/providers`, `/v1/models`, `/v1/audio/*`, and
  `/v1/vision/*` on the configured AbstractCore server. Per-request provider key overrides supplied as `api_key` /
  `provider_api_key` become `X-AbstractCore-Provider-API-Key` headers.

`list_provider_models(provider, ...)` accepts the legacy `input_type` and
`output_type` filters plus Core's precise `capability_route` filter. Local mode
normalizes route filters before calling AbstractCore's provider registry; remote
mode forwards them to `/v1/models?capability_route=...`:

```python
models = facade.list_provider_models(
    "lmstudio",
    capability_route=["input.image", "output.text"],
)
embeddings = facade.list_provider_models("lmstudio", capability_route="embedding.text")
```

Contract notes:

- This surface is query-oriented. It does not create durable Runtime history on its own.
- Hosts should still ask Runtime for these reads instead of rebuilding Core catalog logic or importing Core server
  helpers directly.
- Model capability lookup is static metadata, not a live server probe. Replay should treat it as a recorded snapshot,
  not as a query to re-run.
- `list_cached_vision_models(...)` may still depend on the current local machine state. It is a Runtime-owned snapshot
  query, not durable run truth.
- Remote discovery methods accept `timeout_s=...` through facade kwargs. Local discovery remains synchronous helper
  code; async hosts should offload it to a worker thread if they do not want to block their event loop.

Host-side discovery example:

```python
from abstractruntime.integrations.abstractcore import (
    create_remote_runtime,
    get_abstractcore_discovery_facade,
)

rt = create_remote_runtime(
    server_base_url="http://127.0.0.1:8000",
    model="openai/gpt-4o-mini",
    headers={"Authorization": "Bearer server-master-key"},
)
facade = get_abstractcore_discovery_facade(rt)

providers = facade.list_providers(include_models=False)
voices = facade.get_voice_catalog(provider="openai", providers_only=True)
music = facade.list_music_providers(task="text_to_music")
vision = facade.list_vision_provider_models(task="text_to_image", providers_only=True)
upscalers = facade.list_vision_provider_models(task="image_upscale")
adapters = facade.list_vision_adapters(
    task="text_to_video",
    model="AbstractFramework/wan2.2-t2v-a14b-diffusers-8bit",
)
```

## Voice library

`get_abstractcore_voice_facade(runtime)` (`AbstractCoreVoiceFacade`) manages the voices AbstractCore can speak with:

- `list_languages(kind=None, provider=None)`: `{"languages": {kind: {provider: {provider, languages, open, declared}}}}`
  for `tts`, `stt` and `cloning`, read without loading a model;
- `list_cloned_voices(provider=None, model=None, language=None)`: `{"voices": [...], "count": n}`, designed and
  built-in voices included (`tags.designed`, `tags.builtin`); `language` keeps the voices that can speak it, native
  speakers first;
- `get_cloned_voice(voice_id)`, `update_cloned_voice(voice_id, name=None, reference_text=None)` (both fields checked
  before either is applied) and `delete_cloned_voice(voice_id)`; built-in voices are read-only;
- `clone_voice(audio_bytes, filename=None, content_type=None, name=None, reference_text=None, provider=None, model=None)`:
  a voice from a reference recording (`provider` = the cloning engine, e.g. `qwen3-tts`, `omnivoice`);
- `design_voice(description, name=None, language=None, text=None)`: a voice from a written description, stored as a
  cloned voice (needs `abstractvoice[qwen3-tts]` and `abstractvoice[stt]` where the voice capability runs);
- `deploy_voice_to_library(voice_id)`: copies one of the runtime's personal voices into its first library (see below);
- `compatibility_catalog()`: per kind, provider, model and surface, the support level of each feature (`native`,
  `emulated`, `conditional`, `unsupported`), e.g. which engines honour `speed` or `one_shot`.

Local clients run these in process on the same AbstractCore capability registry their synthesis uses (same voice
manager, settings and voice stores; a model pool uses its media host), AbstractCore 2.30.0+ and AbstractVoice 0.18.2+.
`clone_voice` answers the stored record, flat, with its `voice_id`, on both sides; `clone_voice(..., language=)` records
the recording's language in process (AbstractVoice 0.19.0). A remote AbstractCore 2.30.0 server does not take the
language yet (its clone form has no such field), so a remotely cloned voice's language is identified from its transcript. The remote client calls the AbstractCore server's `/v1/audio/languages`, `/v1/voice/clones[/{id}]`
(`GET`, `PATCH`, `DELETE`), `/v1/voice/clone` and `/v1/voice/design`, and reads the capability catalog from
`/v1/audio/voices`; the server's changes need its operator token in the runtime's headers. Every refusal is a
`VoiceLibraryError` with `status_code` (404 unknown voice, 422 refused input, 401 server token missing, 501 capability
or engine runtime missing; a remote server's own 400, 403, 409, 413, 429 and 503 pass through; 502 for any other remote
failure) and `detail`, so a host maps it to its own answer.

Cloned voices live in AbstractVoice's store. By default that is one store per machine user, shared by every account a
host serves. A runtime can instead have its own personal voice store in front of read-only libraries: put
`voice_store_dir` (and optionally `voice_library_dirs`, a list of folders) in its AbstractCore client settings, e.g.
`create_local_runtime(llm_kwargs={"voice_store_dir": "/data/alice/voices", "voice_library_dirs": ["/data/voice-library"]})`.
Synthesis, the voice catalog and the voice library facade of that runtime then use the same stores: voices cloned or
designed go to the personal store, library voices (built-in ones included) are listed and spoken but read-only (422), and
`deploy_voice_to_library(voice_id)` copies a personal voice into the first library (local runtimes; 501 remote, where the
AbstractCore server keeps its own store). Who may deploy is the host's decision. Needs AbstractVoice 0.19.0; with an older
AbstractVoice, these settings are not honoured. Records carry `meta.scope` (`personal` | `library`).

The voice catalog takes the same language filter: `get_abstractcore_discovery_facade(rt).get_voice_catalog(language="fr")`.
A remote run's buffered TTS forwards `one_shot` (the whole text as one take, refused beyond an engine's limit); the
streamed lane never sends it, as AbstractCore refuses `one_shot` on a stream.

```python
from abstractruntime.integrations.abstractcore import VoiceLibraryError, get_abstractcore_voice_facade

voices = get_abstractcore_voice_facade(rt)
french = voices.list_cloned_voices(language="fr")["voices"]
designed = voices.design_voice("A calm, warm low female voice", name="Calm", language="en")
voices.update_cloned_voice(designed["voice_id"], name="Calm narrator")
voices.delete_cloned_voice(designed["voice_id"])
try:
    voices.get_cloned_voice(designed["voice_id"])
except VoiceLibraryError as err:
    print(err.status_code, err.detail)  # 404: the voice is gone
```

## Durable run-scoped media and comms execution

Hosts sometimes need to trigger image/TTS/music/STT work, a decision, or outbound comms sends for an existing run. That work should still execute through Runtime so the child run ledger, artifact ownership, and replay surface remain Runtime-authored.

Public durable entry points:

- `get_abstractcore_run_facade(runtime)`
- `AbstractCoreRunFacade`
- `execute_llm_call(...)`
- `execute_tool_calls(...)`
- `resume_tool_calls(...)`
- `generate_image(...)`
- `edit_image(...)`
- `upscale_image(...)`
- `generate_video(...)`
- `image_to_video(...)`
- `generate_voice(...)`
- `stream_voice(...)`
- `generate_music(...)`
- `decide(...)`
- `transcribe_audio(...)`
- `send_email(...)`
- `send_telegram_message(...)`

These helpers create child runs under an existing parent run and execute the real
`LLM_CALL`, `TOOL_CALLS`, or stream finalization through Runtime rather than
doing external work in host/controller code. `stream_voice(...)` yields TTS
stream events for progressive playback; it is never a wait: nothing durable
exists while audio streams, and when the stream ends (done, error, cancel or
the consumer closing it) the child run is created already completed with the
outcome (the final audio artifact on success). The child's id is announced up
front in the `runtime_start` event (`child_run_id`). A host that finds a
streamed-speech wait left by a runtime before this behaviour
(`is_interrupted_voice_stream_wait`) closes it with
`close_interrupted_voice_stream(child_run_id, reason=...)`.

Example:

```python
from abstractruntime.integrations.abstractcore import (
    create_local_runtime,
    get_abstractcore_run_facade,
)

rt = create_local_runtime(provider="mlx", model="qwen-chat")
facade = get_abstractcore_run_facade(rt)

child = facade.generate_image(
    "existing-parent-run-id",
    prompt="A red mug on a white table.",
    output={
        "provider": "mlx-gen",
        "model": "AbstractFramework/qwen-image-2512-8bit",
        "format": "png",
        "count": 2,
        "seeds": [101, 102],
        "lora_adapters": [
            {"id": "pixel-art", "scale": 0.7},
            {"id": "cool-grade", "scale": 0.2},
        ],
    },
)

assert child.status.value == "completed"
result = child.output["result"]
print(child.run_id, result["media_model"], result["outputs"]["image"][0]["artifact_id"])
```

Image upscaling uses the same durable child-run boundary and Core-owned `image_upscale` selector:

```python
child = facade.upscale_image(
    "existing-parent-run-id",
    media={"$artifact": "source-image-artifact-id", "type": "image"},
    output={
        "provider": "mlx-gen",
        "format": "png",
        "scale": 2,
        "resolution": 1024,
    },
)

print(child.run_id, child.output["result"]["outputs"]["image"][0]["artifact_id"])
```

For video, use the same child-run boundary:

```python
child = facade.generate_video(
    "existing-parent-run-id",
    prompt="Glowing data streams converge into a geometric logo.",
    output={
        "provider": "mlx-gen",
        "model": "AbstractFramework/wan2.2-t2v-a14b-diffusers-8bit",
        "format": "mp4",
        "num_frames": 41,
        "count": 2,
        "seeds": [401, 402],
        "flow_shift": 3.0,
        "lora_adapters": [{"id": "documentary-motion", "scale": 0.6}],
    },
)

print(child.run_id, child.output["result"]["outputs"]["video"][0]["artifact_id"])
```

For a calibrated decision (typed answers, no artifact), use the same child-run boundary:

```python
child = facade.decide(
    "existing-parent-run-id",
    state="Shoes arrived two weeks late and in the wrong size.",
    questions={
        "department": {
            "type": "choice",
            "instructions": "Which team should handle this?",
            "criteria": ["returns", "billing", "shipping"],
        },
        "urgent": "Is the customer asking for urgent help?",
    },
    model="mlx/jaredpalmer/kev-4b",
)

result = child.output["result"]
print(child.run_id, result["model"], result["answers"]["department"]["choice"])
```

`decide(run_id, *, state, questions, model=None, truncate=None, params=None, child_vars=None)` starts a child `LLM_CALL` whose output spec is `{"modality": "decision", "questions": ...}` (plus `truncate` and `model` when given) with `state` as the prompt. A `provider/model` handle travels whole and AbstractCore splits it; omit `model` to use the `output.decision` capability default. The child's result carries `answers`, `decision`, `content`, `provider` and `model` as described under [Decisions](#decisions).

Outbound comms sends that belong to a run should use the same durable child-run surface:

```python
email_child = facade.send_email(
    "existing-parent-run-id",
    to=["ops@example.com"],
    subject="Workflow alert",
    body_text="The workflow completed.",
)

telegram_child = facade.send_telegram_message(
    "existing-parent-run-id",
    chat_id=123456,
    text="Workflow completed.",
)
```

Contract notes for durable comms sends:

- Runtime records the send request and the send outcome in the child run ledger.
- Replay should show the recorded result; it should **not** resend the external email or Telegram message.
- Local and hybrid runtimes usually execute those sends immediately when the configured tool executor can run them.
- Remote runtimes may still enter a durable tool wait if the configured tool executor is passthrough/delegated or approval-gated. That wait/resume path is still Runtime-authored truth.
- To resume a waiting durable comms/tool child run through the same public boundary, use `get_abstractcore_run_facade(runtime).resume_tool_calls(child_run_id, payload=...)`.

## Attachment registration limits

When local `read_file` tool outputs are captured as session attachments, Runtime bounds the file bytes it stores. The limit is resolved in this order:

- `TOOL_CALLS.payload.max_attachment_bytes`
- `run.vars["_runtime"]["max_attachment_bytes"]`
- `ABSTRACTRUNTIME_MAX_ATTACHMENT_BYTES`
- the default of 25 MiB

Gateway-specific attachment env vars should be translated by Gateway into one of the explicit Runtime inputs above.

## Default toolsets (incl. comms)

`default_tools.get_default_toolsets()` provides a host-side convenience catalog of common tools:
- file/web/system tools
- optional comms tools behind env-var gating (`docs/tools-comms.md`)

This is useful when building a `MappingToolExecutor` quickly.

## See also

- `../architecture.md` — effect handler boundaries and durability invariants
- `../tools-comms.md` — enabling email/WhatsApp/Telegram tools
- `../adr/0002_execution_modes_local_remote_hybrid.md` — rationale for local/remote/hybrid

## Host-managed serving

Hosts can explicitly start Core's optional independently authenticated listener:

```python
from abstractruntime.integrations.abstractcore.server_facade import start_core_server

server = start_core_server(host="127.0.0.1", port=0)
try:
    assert server.is_running
    print(server.url)
finally:
    server.stop()
```

Omit `host` and `port` to use Core's persisted server configuration (default
`127.0.0.1:8000`); port `0` requests an ephemeral port. The Core-owned handle
provides `url`, `is_running`, `status()` and `stop()`. Startup failures raise to
the caller. Core owns the listener's authentication and bind-sensitive security
policy, including its first-run token handling. Stopping the listener leaves
resident provider resources available to native clients. HTTP requests go to
Core directly and do not enter Runtime's run/ledger pipeline.

This is an explicit lifecycle operation: importing the facade starts no server
and loads no HTTP application. Hosts should keep native execution readiness
independent of optional HTTP readiness. An isolated execution process can hold
the providers and listener together; restarting that process loses its resident
models and in-flight requests. The facade does not create another process.

### Host-admitted ASGI requests

Hosts that expose AbstractCore serving routes use
`abstractruntime.integrations.abstractcore.server_facade.serve_core_request(scope, receive, send, *, token, allow_unauthenticated=False)`.
The facade lazily loads the Core ASGI application and keeps the host's independent
inbound authentication policy scoped to the entire response, including streamed
bodies. Concurrent requests retain separate policies; cancellation and exceptions
restore the previous policy.

The host owns route admission, network exposure, origin checks, and token storage.
Provide a nonempty token even for open access: absent Authorization is allowed when
`allow_unauthenticated=True`, while any supplied Authorization must validate.
Anonymous callers cannot use server-held cloud credentials; explicit provider
keys use `X-AbstractCore-Provider-API-Key`. This serving facade does not create
durable Runtime runs. The AbstractCore server dependencies must be installed.

## Structured-output checks for hosts (structured facade)

A host that accepts an OpenAI `response_format` checks it before any model sees it with
`abstractruntime.integrations.abstractcore.structured_facade` (also exported flat from
`abstractruntime.integrations.abstractcore`):

- `parse_response_format(raw)` returns `(kind, schema, name)`, where kind is `"text"`,
  `"json_object"` or `"json_schema"` and schema is `None` unless kind is `"json_schema"`.
- `ResponseFormatError` is AbstractCore's own error class, so `except ResponseFormatError`
  catches exactly what Core raises; `.param` names the offending field
  (`"response_format"` or a nested name such as `"response_format.type"`).

AbstractCore is imported on first use; it needs AbstractCore 2.25.0 or newer. AbstractGateway's
`/v1/chat/completions` uses this facade, so the gateway never imports AbstractCore itself.
