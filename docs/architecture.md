# AbstractRuntime — Architecture

> Scope: this describes **what is implemented in this repository**.

AbstractRuntime is a **durable workflow runtime**: it executes workflow graphs as a persisted state machine with explicit waits (user, time, events, jobs, subworkflows). A run can pause for hours/days and resume **without** keeping Python stacks/coroutines alive.

## Ecosystem (AbstractFramework)

AbstractRuntime is the durable execution kernel inside the wider AbstractFramework ecosystem:
- AbstractFramework umbrella: [lpalbou/AbstractFramework](https://github.com/lpalbou/AbstractFramework)
- AbstractCore (LLM + tools): [lpalbou/abstractcore](https://github.com/lpalbou/abstractcore)

The runtime stays dependency-light and delegates LLM/tool execution to integrations (notably AbstractCore): `src/abstractruntime/integrations/abstractcore/*`. Runtime also depends on the light AbstractMemory contract so `MEMORY_KG_*` effects always have the TripleStore model types available; hosts still choose the concrete memory backend.

```mermaid
flowchart LR
  Host["Host app / AbstractFlow / service"] -->|"WorkflowSpec"| RT["AbstractRuntime"]
  RT -->|"LLM_CALL / TOOL_CALLS"| AC["AbstractCore"]
  AC -->|"results / waits"| RT
```

Key invariants (enforced by code, not convention):
- **Durable state is JSON-safe**: `RunState.vars` must remain JSON-serializable (`src/abstractruntime/core/models.py`). Large payloads should be stored as artifacts and referenced (`src/abstractruntime/storage/artifacts.py`, `src/abstractruntime/storage/offloading.py`).
- **Append-only observability**: every step is recorded as a `StepRecord` in a `LedgerStore` (`src/abstractruntime/core/models.py`, `src/abstractruntime/storage/base.py`).
- **Side effects are mediated**: nodes request work via `Effect`/`EffectType`; execution happens via effect handlers (`src/abstractruntime/core/runtime.py`).

## AbstractCore capability boundary

AbstractRuntime's job is persistence and orchestration. AbstractCore owns model/provider capability execution: chat, structured output, cached sessions/prompt cache, media input analysis, image generation, video generation, voice/audio generation, music generation, transcription, and calibrated decisions (typed answers from a decision model).

The boundary is intentionally narrow:
- Workflow nodes request model work with `EffectType.LLM_CALL`; the runtime persists the request/result and delegates execution to the configured AbstractCore client.
- `media` inputs remain JSON-safe in the effect payload. Artifact refs are materialized into temporary provider-ready files for the call, then cleaned up.
- Generated binary outputs are written to `ArtifactStore` and returned as `artifact_id` / `artifact_ref`, keeping `RunState.vars` and ledger records bounded and JSON-safe.
- A decision (`output: {"modality": "decision", "questions": {...}}`) is an `LLM_CALL` whose result is typed answers, not bytes: it needs no `ArtifactStore`, and the result carries `answers` and `decision` beside `content`.
- Remote chat media is sent to AbstractCore Server as provider-ready content arrays, but persisted provider-request metadata redacts data URLs so checkpoints and ledgers do not embed media bytes.
- Provider sessions and prompt-cache objects are not runtime state. Runtime may carry stable cache keys, while AbstractCore clients/servers manage warm caches. Runtime stamps session attribution onto the session-derived cache keys it injects so hosts can list and clear caches per session through the host facade; caller-owned keys stay unstamped, and completing a run does not clear session caches.
- Hosts should use Runtime-owned AbstractCore facades for discovery snapshots, prompt-cache/model-residency control operations, and durable run-scoped media/comms child runs instead of reaching through private runtime attachments or importing Core internals directly.
- Local execution can use richer AbstractCore capability plugins. Remote and hybrid execution map the common media cases to AbstractCore Server endpoints and OpenAI-compatible content arrays, while hybrid keeps tool execution local.
- Gateway and other hosts compose Runtime with the desired memory and local-inference profile. Runtime's base package includes the AbstractMemory contract, AbstractCore remote/tool capability integration, Runtime-owned permissive PDF read/write and standard-library DOCX write support, and the MCP worker entry point, but not backend extras such as LanceDB, Core media document stacks, or local inferencer stacks. Hosts choose storage, embeddings, readiness policy, and whether to add `abstractruntime[apple]` or `abstractruntime[gpu]`.
- Remote and hybrid clients use explicit Core server URLs and auth headers supplied by the host. Runtime does not read Gateway auth environment variables for provider/model/auth decisions or treat Gateway bearer tokens as Core server/provider credentials.

### Host-facing facades

Hosts such as AbstractGateway talk to AbstractCore through Runtime-owned facades, so they never import AbstractCore themselves. Durable model work goes through the runtime (effects, ledger, artifacts); host operations (discovery, residency, prompt caches, configuration, models, engines and host jobs) go through the facades, which call AbstractCore in-process or its server.

```mermaid
flowchart LR
  subgraph Host["Host (AbstractGateway, apps)"]
    HostAPI["HTTP routes / UI"]
  end

  subgraph RT["AbstractRuntime"]
    Runtime["Runtime
start / tick / resume"]
    Handlers["effect handlers
LLM_CALL / TOOL_CALLS / MODEL_RESIDENCY"]
    RunFacade["run_facade
durable media + comms child runs"]
    HostFacade["host_facade / discovery_facade
residency, prompt caches, discovery"]
    ConfigFacade["config_facade
capability defaults, models, engines, host jobs"]
    Stores["RunStore / LedgerStore / ArtifactStore"]
  end

  subgraph AC["AbstractCore"]
    Providers["providers + tools
(local or AbstractCore Server)"]
    CoreConfig["config, model catalog,
engine installer, host job registry"]
  end

  HostAPI -->|"WorkflowSpec, resume, cancel"| Runtime
  HostAPI --> RunFacade
  HostAPI --> HostFacade
  HostAPI --> ConfigFacade
  RunFacade --> Runtime
  Runtime --> Handlers
  Runtime --> Stores
  Handlers -->|"generate / tools"| Providers
  HostFacade --> Providers
  ConfigFacade --> CoreConfig
```

This keeps the runtime usable by `../abstractgateway` and application layers such as `../abstractflow`, `../abstractassistant`, `../abstractobserver`, and `../abstractcode` without embedding provider-specific model logic in the durable kernel.

### Structured execution and optional HTTP serving

Durable `LLM_CALL` payloads keep schemas as JSON-safe data. The execution request
carries the normalized original schema and its name. The local execution client
constructs the provider-facing validator where inference runs; the effect handler validates the
returned object as well. Hosts can place that execution client in a supervised
process without transporting generated Python classes. A process boundary does
not turn native execution into a request to the OpenAI-compatible HTTP API.

```mermaid
flowchart LR
  Host["Native host"] --> RT["Runtime effect handler"]
  RT -->|"schema + name as JSON data"| Exec["Local execution client<br/>in the execution process"]
  Exec -->|"provider-facing validator"| Core["AbstractCore providers<br/>and resident resources"]
  Core -->|"result"| RT
  RT -->|"validated result"| Ledger["LedgerStore"]
  HTTPClient["Optional Core HTTP client"] -->|"Core server credentials"| HTTP["Core HTTP application"]
  HTTP --> Core
  Host -.->|"explicit lifecycle only<br/>start_core_server"| HTTP
```

The optional listener is Core-owned and independently authenticated. Starting or
stopping it does not create a Runtime run or unload resident model resources.
Importing Runtime's server facade starts no listener and imports no HTTP
application. Native execution does not require this listener. See
[structured responses](integrations/abstractcore.md#structured-responses) and
[host-managed serving](integrations/abstractcore.md#host-managed-serving).

### Live token streaming (outside the ledger)

Live text travels on a side channel next to the durable path. A run opts in with `_runtime.stream: true`, the host registers one sink with `Runtime.set_live_delta_sink(sink)`, and each `LLM_CALL` hands a per-call emitter (`src/abstractruntime/core/live_deltas.py`) to the AbstractCore client. The emitter batches fragments (about 40 ms), splits reasoning from content, holds back tool-call markup, and always closes the call with one `llm.delta_end` after the durable record is appended. Nothing on the live path is persisted, so replay and the ledger are the same with streaming on or off. See [Live token streaming](integrations/abstractcore.md#live-token-streaming).

```mermaid
flowchart LR
  Provider["AbstractCore provider
(stream=True)"] -->|"chunks"| Client["LLM client
think / harmony split,
tool-markup hold-back"]
  Client -->|"content / reasoning fragments"| Emitter["LiveDeltaEmitter
(per call, ~40 ms batches)"]
  Emitter -->|"llm.delta / llm.delta_end"| Sink["host sink
set_live_delta_sink"]
  Client -->|"final result
(content, usage, raw_response, prompt_cache)"| Handler["LLM_CALL handler"]
  Handler -->|"StepRecord"| Ledger["LedgerStore"]
  Handler -.->|"after the record: delta_end"| Emitter
```

### Model residency in a shared process

Core-managed local loaders reuse compatible resident weights and refuse a
conflicting allocation of the same canonical artifact before loading it again.
Some configurations can share weights with separate KV contexts; configurations
without safe sharing require reuse of the supported profile or an unload first.
This coordination is process-local. Independent external servers and arbitrary
plugin/raw-engine allocations need their own ownership policy; starting another
server process does not join the execution process's resource pool.

In-process models (MLX, HuggingFace, embeddings) belong to the process, not to one runtime. Every multi-local client registers what it still needs (pooled, per-override, locked, being built, default) with AbstractCore's process residency registry. An unload after a default switch or a failed load goes through `eject_unclaimed`, which checks every owner's claims and unloads under one lock, so one service never unloads a model another service, user, entity runtime or the AbstractCore server still uses. A model that is still generating is unloaded when its call ends. See [Unloading and switching models](integrations/abstractcore.md#unloading-and-switching-models).

```mermaid
flowchart TB
  subgraph Process["One host process"]
    ClientA["multi-local client
(service A)"]
    ClientB["multi-local client
(service B / entity runtime)"]
    Server["AbstractCore server
managed runtimes"]
    Registry["process residency registry
claims: pool, override, lock,
building, default"]
    Weights["in-process weights
MLX / HuggingFace / embeddings"]
  end

  ClientA -->|"register claims"| Registry
  ClientB -->|"register claims"| Registry
  Server -->|"register claims"| Registry
  ClientA -->|"default switch:
eject_unclaimed(old model)"| Registry
  Registry -->|"unload only if no owner claims it"| Weights
```

## Component map

```mermaid
flowchart TB
  subgraph Core["core/ (execution kernel)"]
    Models["models.py\nRunState / StepPlan / Effect / WaitState / StepRecord"]
    Runtime["runtime.py\nRuntime.start / tick / resume"]
    Spec["spec.py\nWorkflowSpec"]
    Policy["policy.py\nEffectPolicy + idempotency"]
    Vars["vars.py\nnamespaces + _limits + node_traces"]
    Config["config.py\nRuntimeConfig"]
  end

  subgraph Storage["storage/ (durability)"]
    RunStore["RunStore\nin_memory / json_files / sqlite"]
    LedgerStore["LedgerStore\n(+observable + hash_chain)"]
    Commands["commands.py\nCommandStore / CommandCursorStore"]
    Artifacts["ArtifactStore\nin_memory / file"]
    Offload["Offloading* wrappers\nstore large values by ref"]
    Snapshots["SnapshotStore\nin_memory / json"]
  end

  subgraph Scheduler["scheduler/ (drivers)"]
    Registry["WorkflowRegistry"]
    SchedulerMod["Scheduler\npoll + resume"]
    SR["ScheduledRuntime\nconvenience"]
  end

  subgraph Distribution["workflow_bundle/ + visualflow_compiler/"]
    Bundles["WorkflowBundles (.flow)\nmanifest + flows/*.json"]
    Compiler["VisualFlow compiler\nVisualFlow JSON -> WorkflowSpec"]
  end

  subgraph Integrations["integrations/ (optional wiring)"]
    AC["abstractcore/\nLLM_CALL, TOOL_CALLS, MCP worker,\nhost / run / discovery / config facades"]
    AM["abstractmemory/\nMEMORY_KG_* handlers"]
  end

  Runtime --> RunStore
  Runtime --> LedgerStore
  Runtime --> Artifacts
  Runtime --> Policy
  Runtime --> Vars
  Runtime --> Config

  SR --> SchedulerMod
  SR --> Runtime
  SchedulerMod --> RunStore
  SchedulerMod --> Registry

  Bundles --> Compiler
  AC --> Runtime
  AM --> Runtime
```

## Durable execution model

### WorkflowSpec and node handlers
- A workflow is a `WorkflowSpec` (`src/abstractruntime/core/spec.py`): `workflow_id`, `entry_node`, `nodes: dict[node_id, handler]`.
- A node handler returns a `StepPlan` (`src/abstractruntime/core/models.py`):
  - `effect`: optional side-effect request (`Effect`)
  - `next_node`: move the execution cursor
  - `complete_output`: finish the run

### RunState and the ledger
- `RunState` is the durable checkpoint stored by a `RunStore` (`src/abstractruntime/core/models.py`, `src/abstractruntime/storage/base.py`).
- Each executed step appends a `StepRecord` to a `LedgerStore` (`src/abstractruntime/core/models.py`, `src/abstractruntime/storage/base.py`).

**Invariant:** values stored in `RunState.vars` must be JSON-serializable. Use artifact references for large values (`src/abstractruntime/storage/artifacts.py`) or wrap stores with `OffloadingRunStore` / `OffloadingLedgerStore` (`src/abstractruntime/storage/offloading.py`).

### Crash-ordering invariant (reliability)

The run store is truth; the ledger is evidence. Every state transition obeys
ONE ordering law ([backlog 0045](backlog/planned/runtime_systemic_reliability/0045_crash_replay_harness_and_ordering_invariant.md); every durable feature is a consumer):

1. **State save is the commit point.** A transition is true when — and only
   when — `RunStore.save(run)` returns. Everything before the save must be
   safe to repeat; everything after must be pure observation.
2. **Ledger records for a transition append BEFORE the save that makes the
   transition true.** A crash between append and save leaves the ledger
   *ahead* of the state — the recoverable direction: replay re-executes from
   the last saved state and idempotency keys (`_runtime.effect_seq`-scoped)
   deduplicate both effect results and terminal records. The reverse order
   (save-then-append) leaves a truth the evidence never recorded — e.g. a
   COMPLETED run whose ledger never terminates, which stalls ledger-following
   clients forever.
3. **Terminal-path append failures are never silent.** A failed append on a
   completion/resume path increments `RuntimeHealth` (`record_error`) and
   logs a warning. Best-effort observability records (progress events,
   status events) may stay quiet; records that replay depends on may not.
4. **A requested host stop is a crash the host announces: identical replay, no terminal record.**
   A host that stops on purpose (a gateway stop or restart, a model-host restart for an update)
   raises `EffectInterrupted` (`core/effect_cancellation.py`) into the effect in flight. The
   runtime appends nothing terminal and re-raises; the run stays RUNNING, and the next tick sends
   the effect again under the same idempotency key as attempt 1 (no retry consumed). Only a
   failure the effect itself met is recorded as failed.

Kill-and-replay coverage for this law lives in the crash harness
(`tests/harness.py`, backlog 0045): for every persistence point, kill →
restart → assert terminal-output equivalence, ledger convergence (terminal
record exactly once), and no doubled side effects.

## Runtime loop (start / tick / resume)

Implemented in `src/abstractruntime/core/runtime.py`:

- `Runtime.start(...)` creates a new `RunState` and initializes `_limits` from `RuntimeConfig` (`src/abstractruntime/core/config.py`).
- `Runtime.tick(...)` executes nodes until the run becomes `WAITING`, `COMPLETED`, `FAILED`, or is `CANCELLED`.
- `Runtime.resume(...)` validates the `wait_key`, writes the payload to `WaitState.result_key`, and continues execution **from** `WaitState.resume_to_node`.
- A model endpoint that cannot be reached does not fail the run. When the provider raises AbstractCore's
  `EndpointUnreachableError` (the inference machine is off, asleep or unreachable — not a generation that ran and
  failed), the `LLM_CALL` handler returns a durable EVENT wait: `wait_key = endpoint_unreachable:<base_url>`,
  `resume_to_node` = the node that issued the call, no prompt (a *signal* wait, shown as "Waiting for …", never as a
  question), and `details {kind: endpoint_unreachable, message, base_url, provider, cause, detail, errno, elapsed_s,
  retryable, attempt, since, node_id}`. The ledger keeps one WAITING record per attempt. A `resume` with no payload
  re-plans that node and re-issues the identical call as a new effect issuance (the parked attempt is never replayed
  as a result); `cancel` ends the run as for any wait. The host decides when to resume (the gateway probes the
  endpoint). Core never counts this error in its circuit breaker. Over the AbstractCore server, the condition
  travels as a 503 envelope with every field; the remote client rebuilds the typed error from it.

```mermaid
sequenceDiagram
  participant Host
  participant RT as Runtime
  participant Node as Node handler
  participant EH as Effect handler
  participant RS as RunStore
  participant LS as LedgerStore

  Host->>RT: start(workflow, vars)
  RT->>RS: save(RunState RUNNING)

  Host->>RT: tick(run_id)
  RT->>Node: handler(run, ctx)
  Node-->>RT: StepPlan(effect?, next_node?, complete_output?)

  alt StepPlan.effect
    RT->>LS: append(StepRecord STARTED)
    RT->>EH: handle(effect)
    EH-->>RT: outcome (completed|waiting|failed)
    RT->>LS: append(StepRecord COMPLETED/WAITING/FAILED)
  end

  alt outcome=waiting
    RT->>RS: save(RunState WAITING + WaitState)
    RT-->>Host: RunState(waiting)
  else outcome=completed
    RT->>RS: save(RunState RUNNING/COMPLETED)
  end

  Host->>RT: resume(run_id, wait_key, payload)
  RT->>RS: save(RunState RUNNING)
  RT->>RT: tick(...)
```

## Effects: built-in vs wired by hosts

### Built-in (kernel-owned) effects
Registered in `Runtime._register_builtin_handlers()` (`src/abstractruntime/core/runtime.py`):
- waits: `WAIT_EVENT`, `WAIT_UNTIL`, `ASK_USER`, `ANSWER_USER`
- durable events: `EMIT_EVENT` (resumes matching `WAIT_EVENT` runs; requires `QueryableRunStore` and a workflow registry when listeners exist)
- subworkflows: `START_SUBWORKFLOW` (requires `runtime.workflow_registry`; see `src/abstractruntime/scheduler/registry.py`)
- memory primitives (JSON-safe): `MEMORY_NOTE`, `MEMORY_QUERY`, `MEMORY_TAG`, `MEMORY_COMPACT`, `MEMORY_REHYDRATE`
  - `MEMORY_COMPACT` requires an `ArtifactStore`. It uses an injected `chat_summarizer` when available; otherwise it runs an internal `LLM_CALL` subworkflow and therefore requires an `LLM_CALL` handler to be wired.
- inspection: `VARS_QUERY` (read-only access to `RunState.vars` paths; parsing helpers in `src/abstractruntime/core/vars.py`)

### Host-wired effects
The kernel defines the protocol; concrete integrations provide handlers:
- `PUBLISH_EVENT` ("Publish to channel"): the kernel validates the payload; the host's
  `Runtime.set_publish_event_handler(...)` appends the event to the user's stream (see
  [automations.md](automations.md#publish-to-channel))
- `SCHEDULE_RUN`: the kernel validates the request and plans a one-shot automation (tools at most the caller's ceiling, never `schedule_run` itself); the host's `Runtime.set_schedule_run_handler(...)` creates it, because only the host knows the target workflow, the owner and the workspace (see [automations.md](automations.md#wakes-schedule_run))
- `LLM_CALL`, `TOOL_CALLS`, `MODEL_RESIDENCY`: provided by AbstractCore integration (`src/abstractruntime/integrations/abstractcore/effect_handlers.py`). The integration supports local/remote/hybrid execution, cached sessions/prompt-cache control with per-session attribution and clearing, host memory snapshots, discovery/catalog snapshots, model residency including host-wide provider-server rows in listings, residency locks with `force`-gated unload and context-estimate relays, durable run-scoped media and decision child runs, media inputs, generated media outputs, calibrated decisions (`output.modality: "decision"`), provider progress callbacks as ledger events, provider-key header routing for remote servers, passthrough tools, approval-gated local tool execution, and workspace-scoped file and shell tools (run vars `workspace_*`, inherited by child runs; the host's built-in deny prefixes are enforced without being rendered into the model's prompt).
- `MEMORY_KG_*`: provided by the AbstractMemory bridge (`src/abstractruntime/integrations/abstractmemory/effect_handlers.py`)

### Reliability: retries + idempotency
- Policies live in `src/abstractruntime/core/policy.py` (e.g., `RetryPolicy`, `NoRetryPolicy`, `compute_idempotency_key()`).
- The runtime records `idempotency_key` and `attempt` on ledger records (`StepRecord`) and can reuse prior results after restarts (`src/abstractruntime/core/runtime.py`).

## Storage layer

Interfaces: `src/abstractruntime/storage/base.py`.

Included backends:
- in-memory (tests/dev): `src/abstractruntime/storage/in_memory.py`
- filesystem JSON/JSONL: `src/abstractruntime/storage/json_files.py`
- SQLite: `src/abstractruntime/storage/sqlite.py`

Decorators/helpers:
- `ObservableLedgerStore` for in-process subscriptions (`src/abstractruntime/storage/observable.py`, exposed via `Runtime.subscribe_ledger()`)
- `HashChainedLedgerStore` for tamper-evidence (`src/abstractruntime/storage/ledger_chain.py`)
- `ArtifactStore` + helpers (`src/abstractruntime/storage/artifacts.py`)
- `OffloadingRunStore` / `OffloadingLedgerStore` to keep checkpoints bounded (`src/abstractruntime/storage/offloading.py`)
- `MailboxQueryableRunStore` (`list_mailbox_runs`, `next_wait_deadline`) on every built-in run store, for event fan-out and wake scheduling without a recency window
- snapshots/bookmarks (`src/abstractruntime/storage/snapshots.py`)

### Reading a large run folder without scanning it

A JSON run folder can hold tens of thousands of run files. `JsonFileRunStore` keeps in memory what
listings and lookups need, so a host polling it never globs or stats every file:

```mermaid
flowchart LR
  subgraph Writers["Writers on one run folder"]
    Own["This store object<br/>(save / create / delete)"]
    Other["Another process<br/>(a split host's other half)"]
  end
  Folder[("Run files<br/>&lt;run_id&gt;.json")]
  Log[(".runs_created.log<br/>+ - ~ = lines")]
  subgraph Store["JsonFileRunStore (in memory)"]
    Active["Active index<br/>RUNNING / WAITING"]
    Trusted["Trusted run index<br/>every run's listing fields"]
    Waits["Event-wait and<br/>mailbox indexes"]
    Token["change_token()<br/>(log size, counter)"]
  end
  Recon["Reconciliation<br/>(background, ≤ 60 s when moved, ≥ every 10 min)"]
  Own --> Folder
  Own --> Log
  Own --> Active
  Own --> Trusted
  Own --> Token
  Other --> Folder
  Other --> Log
  Log -->|"next lookup"| Active
  Log -->|"next lookup"| Trusted
  Log -->|"size moved, or every 2 s"| Waits
  Folder -.->|"mtime moved"| Waits
  Folder -.->|"mtime moved: re-read RUNNING / WAITING entries"| Trusted
  Recon -->|repairs, logs a warning| Trusted
  Folder -.-> Recon
```

- **Active index**: `list_runs` / `list_run_index` for RUNNING or WAITING and the scheduler's due-wait
  poll, re-verified against each file at listing time.
- **Trusted run index** (`trust_index=True`, the default): every other listing without a session
  scope is answered from memory; `trust_index=False` (verify) answers with the scan and counts
  differences (`run_index_stats()`). The background reconciliation repairs what a writer that
  bypassed the creation journal left out; `load()` always reads disk.
- **Event-wait and mailbox indexes** see runs another process parked (refreshed before each
  lookup when the journal or the folder moved, at least every 2 s).
- **Change tokens**: `JsonFileRunStore.change_token()` and `ObservableLedgerStore.change_token()`
  (with `changed_run_ids(token)`) let a periodic reader skip a pass when nothing changed and read
  only what did.
- **Active-consumers index** (`abstractruntime.automations.consumers`): one snapshot per runtime of
  which ACTIVE automation reads which trigger, rebuilt on the store's automation generation, so
  "who listens to this connection or mailbox?" reads no run file.
- **Artifacts**: `ArtifactStore.list_session_candidates(session_id, owner_run_id=)` answers a
  session's artifacts through catalog indexes instead of reading the catalog.

Details and the exact counters: [api.md, Storage layer](api.md#storage-layer-durability-backends)
and [artifacts.md](artifacts.md). One process ticks a folder; see
[automations.md, Storage guarantees](automations.md#storage-guarantees).

## Drivers: scheduler

The scheduler is an in-process driver loop that resumes due waits and can deliver external events:
- `Scheduler` (`src/abstractruntime/scheduler/scheduler.py`) polls `QueryableRunStore.list_due_wait_until(...)`
- `ScheduledRuntime` + `create_scheduled_runtime()` (`src/abstractruntime/scheduler/convenience.py`) is the "zero-config" wrapper used in `examples/`

## Automations

An automation runs a target workflow on a trigger, and is itself a durable run. The controller is a packaged
VisualFlow bundle (`abstractframework.automation-controller@1.0.0`) whose nodes are `automation` adapters; it waits on
one `WAIT_EVENT` with a deadline, starts each occurrence as an asynchronous `START_SUBWORKFLOW` child with a
deterministic id, and records every transition as an `automation.*` ledger record. The controller needs no effect type or driver of its
own: a host drives it like any other run. A run creates a one-shot automation for later through `SCHEDULE_RUN` (a
wake). See [automations.md](automations.md).

```mermaid
flowchart LR
  subgraph Host["Host (AbstractGateway run loop, or drive_automation)"]
    Loop["tick due runs /<br/>resume finished subworkflow parents"]
    API["commands + reads"]
  end
  subgraph Automations["automations/ + triggers/"]
    Commands["apply_automation_command"]
    Controller["controller run<br/>(automation-controller@1.0.0)"]
    Triggers["trigger registry<br/>schedule@1, schedule@2, manual@1,<br/>email.received@1, feed.item@1,<br/>webhook.received@1, entry-point sources"]
    Conns["trigger connections<br/>(per user: feed URL, webhook secret)"]
    Inbox["event inbox<br/>(streams email:… and trigger:…,<br/>filled by the host's feeders)"]
    Wakes["wakes<br/>(SCHEDULE_RUN plans,<br/>the host creates)"]
    Queries["get_automation / list_occurrences /<br/>list_attention / pending_waits /<br/>list_automations"]
  end
  subgraph Runs["runs"]
    Occ["occurrence run<br/>(session turn)"]
    Desc["descendant runs"]
    Disc["discussion run<br/>(own workspace + read-only mount)"]
  end
  subgraph Stores["storage/"]
    RS["RunStore<br/>create_if_absent + run index"]
    LS["LedgerStore<br/>automation.* records"]
  end

  API --> Commands
  API --> Queries
  Commands -->|"run_mutation_lock,<br/>decision, wake"| Controller
  Loop --> Controller
  Loop --> Occ
  Controller -->|"prepare / admit / rearm"| Triggers
  Controller -->|"events after its cursor"| Inbox
  Commands -.->|"create / revise:<br/>connection_id check"| Conns
  Occ -->|"SCHEDULE_RUN"| Wakes
  Wakes -->|"one-shot automation"| Commands
  Controller -->|"START_SUBWORKFLOW run_id"| Occ
  Occ --> Desc
  Controller --> RS
  Controller --> LS
  Occ --> RS
  Disc --> RS
  Queries --> RS
  Queries --> LS
```

### Events reaching an occurrence

```mermaid
flowchart LR
  subgraph Sources["host-side feeders"]
    Mail["mail watcher<br/>(EmailInboxFeeder.poll)"]
    Feed["feed poller<br/>(poll_feed_connections)"]
    Hook["webhook route<br/>(append_webhook_event,<br/>Standard Webhooks check)"]
    Test["console test-fire<br/>(test_fire)"]
  end
  Inbox["EventInbox<br/>stream per mailbox folder / per connection<br/>dedupe on dedupekey"]
  Ctrl["controller run<br/>admit: adapter batches events<br/>after its cursor"]
  Occ["occurrence run<br/>prompt: [Trigger …] header (+ untrusted frame)<br/>input_data.event: CloudEvents 1.0<br/>_meta.origin: trigger / person / agent"]
  Mail --> Inbox
  Feed --> Inbox
  Hook --> Inbox
  Test --> Inbox
  Sources -.->|"wake the bound controllers"| Ctrl
  Inbox --> Ctrl
  Ctrl -->|"START_SUBWORKFLOW"| Occ
```

Feeders append one event per mail, feed item or webhook call to the inbox stream of a mailbox folder
(`email:<tenant>:<user>:<mailbox>:<folder>`) or of a trigger connection (`trigger:<connection_id>`), then wake the
automations bound to it. The controller reads only its own streams, its adapter turns the pending events into one
admission, and the occurrence receives the envelope as a CloudEvents 1.0 event beside its prompt header.

Email automations read the runtime's durable event inbox: the host's mail watcher appends each new message
(`abstractruntime.email.feeder`) and wakes the controller, and the `email.received@1` adapter batches the messages
after the automation's cursor. Tool calls resolve the executing run's email account through the host's per-runtime
resolver at call time. See [email.md](email.md).

Invariants the design rests on:

- **Create-if-absent.** Controllers, occurrences and discussions are created under explicit ids through
  `RunStore.create_if_absent`, so replaying a creation after a crash finds the same run and never starts a second
  one (`Runtime.start(..., run_id=...)`, `START_SUBWORKFLOW` `payload.run_id`).
- **One decision protocol.** Every controller step and command reconciles, looks its decision key up exactly, saves
  an intent, appends the record and applies it, so a crash at any point yields exactly one record and one
  application.
- **One lock per run.** `run_mutation_lock(run_id)` serializes `tick`, `resume` commits and automation commands in a
  process. v1 supports one writer process per store.
- **Origin is recorded once.** Every occurrence carries `_meta.origin` (`trigger`, `person` for a run-now, `agent`
  for a wake) frozen with its inputs; hosts stamp the runs they start with `origin_for(...)`.
- **Turns are defined once.** `select_session_turns` decides which runs are a session's turns (parent-less runs
  except controllers, plus occurrences). History bundles, session replay, growing context and discussion seeds all
  use it, and `list_run_index(root_only=True)` returns the same turn roots.
- **Active listings are indexed.** The JSON run store keeps the set of running and waiting run ids in memory
  (one scan to build, then maintained by every save, create and delete and by the creation journal) and verifies each
  candidate against its file when listing, so the gateway's polls read a few files instead of the whole folder while
  returning exactly the scan's rows. See `docs/api.md` → "Run index and creation".
- **Attribution is indexed.** Each run index row carries `automation_id`, `role`, `occurrence_index` and
  `session_kind`, derived from inline `vars._meta` that the offloading store never moves. `Runtime.start` uses
  `session_attribution` to anchor every root run in a discussion session to the discussion's validated root and its
  workspace setup (its own writable workspace plus the automation's workspace as a read-only mount), and refuses the
  start when the attribution cannot be read.

## Observability: what you can export

- Ledger (source of truth): `Runtime.get_ledger(run_id)` (`src/abstractruntime/core/runtime.py`)
- Runtime-owned node traces (bounded): stored at `vars["_runtime"]["node_traces"]` (`src/abstractruntime/core/runtime.py`, helpers in `src/abstractruntime/core/vars.py`)
- Evidence capture for external-boundary tools (`web_search`, `fetch_url`, `execute_command`):
  - recorder: `src/abstractruntime/evidence/recorder.py`
  - API: `Runtime.list_evidence(...)` / `Runtime.load_evidence(...)` (`src/abstractruntime/core/runtime.py`)
- Run history bundle export (portable replay artifact):
  - `export_run_history_bundle(...)` (`src/abstractruntime/history_bundle.py`)
  - `history_bundle["resolved_actions"]` is the portable capability/action summary layer built from
    Runtime/Core execution metadata

## VisualFlow + WorkflowBundles

AbstractRuntime includes a compiler and a portable bundle format:
- VisualFlow compiler: `src/abstractruntime/visualflow_compiler/*` (VisualFlow JSON -> `WorkflowSpec`)
- One compiled workflow serves every run of it, on any number of threads, and keeps nothing of a run: each run holds its own node outputs and variables (`RunData`, `visualflow_compiler/flow.py`), rebuilt from its saved state when it is loaded, and gets its own copy of the workflow's fixed values (literal lists and objects, variable defaults, configured schemas).
- Reroute (relay) nodes are lowered first and disappear: each chain `source -> reroute (-> reroute) -> target` becomes `source -> target` (`visualflow_compiler/visual/reroute_lowering.py`), so the editor's dots are visual only. Data wires only; an execution wire through a reroute, two inputs into one, or a cycle of reroutes is refused when the flow compiles. A flow with a connected reroute needs this runtime: older ones refuse the unknown node type.
- Multi-entry VisualFlow authoring routes are lowered into internal `join_exec` and `path_mux` nodes when a target has multiple incoming `exec-in` edges plus per-route input overrides. This keeps authoring JSON clean while making runtime behavior explicit and restart-safe. See `workflow-bundles.md` for the concrete metadata shape.
- VisualFlow document nodes include `read_pdf`, `write_pdf`, and `write_docx`.
  They use workspace-scoped paths, keep document bytes out of checkpoints, and
  store only JSON-safe extracted text, metadata, hashes, content types, and file
  paths in node outputs.
- WorkflowBundles (`.flow`): `src/abstractruntime/workflow_bundle/*` (manifest + flows + assets)
  - pack/unpack helpers: `pack_workflow_bundle(...)`, `open_workflow_bundle(...)`

## See also
- `../README.md` — install + quick start
- `getting-started.md` — first steps
- `api.md` — public API surface (imports + pointers)
- `automations.md` — automations: controller, triggers, commands, context, discussions, storage guarantees
- `email.md` — email accounts per run, the event inbox, the `email.received@1` trigger, the send-email action
- `limits.md` — `_limits` and RuntimeConfig
- `snapshots.md` — snapshot/bookmark stores
- `provenance.md` — hash chain and verification
- `evidence.md` — artifact-backed evidence capture
- `workflow-bundles.md` — `.flow` bundles + VisualFlow distribution
- `mcp-worker.md` — MCP worker entrypoint (`abstractruntime-mcp-worker`)
- `integrations/abstractcore.md` — AbstractCore wiring
- `manual_testing.md` — end-to-end smoke tests
- `adr/README.md` — rationale (why)
