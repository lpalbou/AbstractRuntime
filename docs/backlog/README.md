# Backlog (maintainers)

This README currently serves as the backlog overview for this repository.

This folder contains a structured backlog used during development. Items are grouped as:
- `completed/` — implemented work items (what shipped, with implementation pointers)
- `planned/` — committed future work items that still match current runtime reality
- `proposed/` — uncommitted ideas and follow-on risks worth preserving
- `deprecated/` — historical backlog notes (superseded)

If you are new to the project, start with `../README.md` and `../architecture.md` instead.

## Counts

2026-10-28: +1 proposed, 0862 (a message's artifacts list the run's offloaded bookkeeping; one listed ref is missing from `view.artifacts`), found by the desktop Assistant QA (AbstractAssistant 1067).

2026-10-28: +2 proposed, 0860 (the view does not say how a run was stopped; the gateway does not advertise the view) and 0861 (tool sandbox and per-call model timings missing from view activities), found by AbstractUIC 0040 (panel-chat renders the replay view).

2026-10-28: recounted from disk (deprecated was 13 in this block, 14 on disk); +1 planned for 0858 (root 1063, typed runs); +1 planned for 0859 (ephemeral live-text deltas on the view stream, gateway 0954).

2026-11-11: +2 proposed, 0868 (turning own time off also stops a loop that is doing work) and 0869 (a wake from the
entity's own sleep after a revoke still writes "own time resumes"), found by the own-time-withdrawn fix (0.19.3).
Recounted from disk (every `.md` but `README.md`, as on 2026-10-28): planned 35 (was 34), proposed 21 (17 + 0865,
0867, which did not update the count, + these two), completed 42 (was 39), deprecated 15.

2026-11-11: +2 proposed, 0870 (a visit without a word is taken as the previous summon, so the next visit's identity
cue can miss a look or voice change) and 0871 (a visit's sleep and wake entries count as sleeps in the life
statistics), found by the visit-without-words fix (0.19.4). Recounted from disk: planned 35, proposed 23, completed
42, deprecated 15.

2026-12-03: +1 proposed, 1215 (an agent can ask for generated media through a capability tool: no modality has a
generation tool; only camera registers capability tools), found by the music-exposure audit. Recounted from disk
(every `.md` but `README.md`, subfolders included): planned 38, proposed 25 (this item included), completed 42,
deprecated 16.

2026-12-04: +1 proposed, 1216 (one owner of AbstractCore's capabilities for residency and generation on every
client path: a standalone `LocalAbstractCoreLLMClient` and a pooled music request that carries tools still split),
found by the 0.24.0 music residency fix. Recounted from disk: planned 38, proposed 26, completed 42, deprecated 16.

2026-12-04: +1 proposed, 1217 (a run listing can return before journal lines another thread consumed are applied:
the race behind the flaky `test_a_reconciliation_running_beside_the_writers_changes_nothing`). Recounted from
disk: planned 38, proposed 27, completed 42, deprecated 16.

- Planned: 38
- Proposed: 27
- Completed: 42
- Deprecated: 16
- Recurrent: 0

2026-09-20: counts reconciled to disk (28 planned and 12 proposed before this
addition). [0846](completed/0846_mlx_instance_scheduling_and_execution_controls.md)
repairs existing MLX instance scheduling and remote speculation/boolean-reasoning
forwarding; it does not add another provider. Core's deferred backend/capability
and pressure-eviction work is tracked separately by its planned 0848–0853.

2026-09-26: counts reconciled to disk (30 planned). Added the Automations
pair: [0847](completed/0847_automations_v1_controller_contracts_occurrences_triggers.md)
(P1, v1: controller bundle, definition/state contracts, deterministic
occurrence creation, trigger-source registry, session-turn selector, index
queries) and [0848](planned/0848_automations_v2_external_event_inbox_and_run_triggers.md)
(P2, planned after v1: durable external-event inbox, `event` and
`run.finished`/`run.failed` sources with reconciliation). Umbrella:
abstractframework backlog 0928.

2026-09-27: [0847](completed/0847_automations_v1_controller_contracts_occurrences_triggers.md)
completed, UNRELEASED: `79d9bf6` … `d02578a`, suite 2957 passed / 26 skipped, reviews 43/44/45/50/51/53 GO after fixes,
framework E2E 9/9 with a real model. It ships in the next minor release after the operator's validation (root backlog
0941). Counts reconciled to disk: 29 planned, 35 completed. Follow-ups are filed in the ROOT backlog because they cross
packages: 0937 (exact-key lookups and read cost, with 0047/0068 here), 0938 (duck-typed stores), 0939 (JSON order by
mtime). The anticipated ADR ("an automation is its controller root run") is not written yet.

## Topic tracks

- `planned/runtime_systemic_reliability/` + `proposed/runtime_systemic_reliability/`
  — the 2026-07-12 maintainer-requested two-adversary meta-analysis of the
  whole package, split into executable items: converting reliability from
  artisanal per-feature rigor into systemic guarantees before the 24/7
  resident fleet and before 1.0. Source record: `planned/runtime_systemic_reliability/0044_meta_analysis_record.md`.
  Keystone item (do first): `0045_crash_replay_harness_and_ordering_invariant.md`.
  New (2026-07-13, performance adversary): `0067_durable_write_discipline.md`
  (P1, ships WITH 0047), `0068_hot_path_store_reads.md` (P1).
- `planned/runtime_portability/` — the 2026-07-13 maintainer-requested
  "portable, any-OS" survey (two adversaries: portability + performance).
  The entity substrate's process/lease/kill-switch primitives are POSIX-only
  and DESTRUCTIVE on Windows (a status read kills the loop). Items:
  `0065_portable_process_and_lock_layer.md` (P0, do first),
  `0066_portable_io_and_media_reader.md` (P1). See the track README.

## Next recommended work

0. Automations v1 ([0847](completed/0847_automations_v1_controller_contracts_occurrences_triggers.md))
   is built and unreleased. Next: the release that carries it (root 0941; the
   gateway floors on it). Then the automation read cost (root 0937, with 0047
   below) and `0848` (v2 external triggers).
1. `planned/runtime_systemic_reliability/0045_crash_replay_harness_and_ordering_invariant.md`
   The keystone: kill-and-replay harness + ONE written crash-ordering
   invariant + the two ordering-inversion fixes. Every other track item is a
   consumer.
2. `planned/runtime_systemic_reliability/0046_per_run_driver_exclusion.md`
   Correctness-grade: two drivers can race one run over aliased state today.
3. `planned/runtime_systemic_reliability/0047_indexed_idempotency_lookup.md`
   The deterministic 24/7 scale cliff (O(ledger) scan per effect step).
4. `planned/runtime_systemic_reliability/0048_durable_io_unification.md` +
   `0049_llm_client_mechanical_split.md`
   Round out the P0 band (fsync discipline; the 11.8k-line module).
4a. `planned/runtime_portability/0065_portable_process_and_lock_layer.md`
   NEW P0 (2026-07-13): on Windows a `read_loop_status` GET terminates the
   entity loop (`os.kill(pid,0)` = TerminateProcess) and the lease is
   advisory-only. Blocks any Windows deployment of the keystone feature.
   Portable stdlib fix + a Windows CI smoke lane.
4b. `planned/runtime_systemic_reliability/0067_durable_write_discipline.md`
   NEW P1 — ships WITH 0047 (index kills count-scaling, 0067 kills the
   O(turns²) ledger byte-growth; either alone leaves half the scale cliff).
5. `planned/018_workspace_access_policy_for_media_and_tools.md`
   Keep workspace and tool policy explicit while Gateway extracts its local
   workspace helpers.
6. `planned/014_remote_tool_worker_executor.md`
   The public ToolExecutor path is still the larger follow-on after the current
   Gateway boundary cleanup.

## Completed

| ID | Item |
|----|------|
| 0863 | [An index build never loses a run created during it](completed/0863_index_build_never_loses_a_run_created_during_it.md): completed 2026-10-28, released in abstractruntime 0.15.2; the first sync after an index build re-applies the journal's last 16 KiB (gateway backlog 0963, the flaky archive test). |
| 0862 | [Is Empty accepts lists](completed/0862_is_empty_accepts_lists.md): completed 2026-10-28, released in abstractruntime 0.15.1 (PR #15); `is_empty_string` treats nothing, "" and a list/tuple/set/object with no elements as empty (operator QA 2026-10-28, AbstractFlow backlog 0160). |
| 0856 | [Memory facade and ledger provenance](completed/0856_memory_facade_and_ledger_provenance.md): completed 2026-10-27, released in abstractruntime 0.15.0 (2026-10-28, PR #6 merge `88a584b`; floor AbstractMemory>=0.4.0); ADR 0011: `MemoryFacade` (open a mind, stamp, reconstruct a source), `LedgerStore.get_record(run_id, seq)` (JSON-file line-offset index), the step context, a `step` ref on every memory write the runtime performs, `MEMORY_REVISE` / node `memory_revise`. Follow-up 0857. |
| 0851 | [Per-account voice stores](completed/0851_per_account_voice_stores.md): completed 2026-10-27 (0.13.0); the runtime's voice catalog and voice library use its `voice_store_dir` / `voice_library_dirs`; real-weights E2E 9/9. |
| 0852 | [Capability refusals are not retried](completed/0852_capability_refusals_are_not_retried.md): completed 2026-10-27 (0.13.0); one engine call for a refused request. |
| 0847 | [Automations v1: controller, contracts, occurrences, triggers](completed/0847_automations_v1_controller_contracts_occurrences_triggers.md): completed 2026-09-27, moved from planned; UNRELEASED; `79d9bf6`…`d02578a`, 2957 passed / 26 skipped; reviews GO after fixes; E2E 9/9. |
| 0846 | [Existing MLX instance scheduling and execution controls](completed/0846_mlx_instance_scheduling_and_execution_controls.md): completed 2026-09-20; moved from planned, 237 Runtime tests + 616 Core tests and four real-model integration cases; independent review approved, unreleased. |
| 001 | `completed/001_runtime_kernel.md` |
| 002 | `completed/002_persistence_and_ledger.md` |
| 003 | `completed/003_wait_primitives.md` |
| 004 | `completed/004_scheduler_driver.md` |
| 005 | `completed/005_abstractcore_integration.md` |
| 006 | `completed/006_snapshots_bookmarks.md` |
| 007 | `completed/007_provenance_hash_chain.md` |
| 009 | `completed/009_artifact_store.md` |
| 010 | `completed/010_examples_and_composition.md` |
| 011 | `completed/011_subworkflow_support.md` |
| 012 | `completed/012_run_store_query_and_scheduler_support.md` |
| 013 | `completed/013_effect_retries_and_idempotency.md` |
| 016 | `completed/016_runtime_aware_parameters.md` |
| 019 | `completed/019_runtime_host_facade_for_core_operator_surfaces.md` |
| 020 | `completed/020_runtime_gateway_install_boundary.md` |
| 021 | `completed/021_runtime_gateway_env_namespace_cleanup.md` |
| 022 | `completed/022_model_residency_control_plane.md` |
| 023 | `completed/023_truthful_local_media_residency_boundaries.md` |
| 024 | `completed/024_runtime_owned_run_scoped_media_execution.md` |
| 026 | `completed/026_runtime_host_discovery_facade_for_core_catalogs.md` |
| 027 | `completed/027_runtime_durable_bloc_prompt_cache_facade.md` |
| 028 | `completed/028_runtime_bloc_kv_lifecycle_and_pruning.md` |
| 029 | `completed/029_runtime_music_generation_and_discovery_via_abstractcore.md` |
| 0030 | `completed/0030_runtime_host_facades_for_comms_telegram_and_tool_specs.md` |
| 0032 | `completed/0032_runtime_durable_outbound_comms_truth.md` |
| 0033 | `completed/0033_runtime_host_local_prompt_cache_export_import_surface.md` |
| 0035 | `completed/0035_model_residency_provider_truth_for_local_http_clients.md` |
| 0037 | `completed/0037_visualflow_generate_music_node_compiler_parity.md` |
| 0039 | `completed/0039_runtime_music_structure_prompt_bool_contract.md` |
| 0040 | `completed/0040_task_agnostic_local_residency_listing.md` |
| 0041 | `completed/0041_runtime_hardware_extras_avoid_nonpermissive_document_stacks.md` |
| 0042 | `completed/0042_core_vision_upscale_and_parameter_surface.md` |
| 0043 | `completed/0043_runtime_vision_adapter_and_batch_surface.md` |

## Planned

| ID | Item |
|----|------|
| 008 | `planned/008_signatures_and_keys.md` |
| 014 | `planned/014_remote_tool_worker_executor.md` |
| 017 | `planned/017_limit_warnings_and_observability.md` |
| 018 | `planned/018_workspace_access_policy_for_media_and_tools.md` |
| 025 | `planned/025_runtime_retention_and_purge_contract.md` |
| 026* | `planned/026_context_checkpoint_self_compression.md` |
| 027* | `planned/027_quote_provenance_discipline.md` |
| 028* | `planned/028_selective_artifact_rehydration.md` |
| 0070 | `planned/0070_standalone_wui_browser_session_security_contract.md` |
| 0848 | `planned/0848_automations_v2_external_event_inbox_and_run_triggers.md` (P2, after 0847's release; contracts pass 2026-09-27) |
| 0853 | `planned/0853_session_tool_policy_before_the_approval_wait.md` (P1; abstractruntime 0.14.0: a conversation's approve/deny stored per session and applied before any approval wait, with an `abstract.tool_policy_decision` ledger record; gateway routes and client wiring remain) |
| 0854 | `planned/0854_replay_view.md` (P0; abstractruntime 0.14.0 carries the reducer, the durable per-run `seq` cursor and the conformance cases; gateway routes and client migration remain; ADR 0010) |
| 0857 | `planned/0857_entity_direct_memory_writes_provenance.md` (P2; entity memory written outside any effect: world models, tending, night passes; follows 0856) |
| 0858 | `planned/0858_typed_runs_run_type_stamped_at_start.md` (P1; one `run_type` + `origin.surface` stamped at start, indexed, in `replay_view_v1`; root 1063, gateway 0951) |
| 0866 | `planned/0866_queued_state_in_the_ledger_and_pools_lend_never_build.md` (P0; Core ADR 0011: gateway-side generations borrow a lease on the principal's pool, never build a client; the `queued` progress phase in the ledger and the replay view; `set_model_concurrency` facade; pool fields relayed) |
| 0859 | `planned/0859_replay_view_ephemeral_text_deltas.md` (P1; live token text on `/view/stream` as ephemeral `text` deltas the reducer ignores; gateway 0954; regression found by the Assistant desktop migration) |
| 0044 | `planned/runtime_systemic_reliability/0044_meta_analysis_record.md` (track source record) |
| 0045 | `planned/runtime_systemic_reliability/0045_crash_replay_harness_and_ordering_invariant.md` |
| 0046 | `planned/runtime_systemic_reliability/0046_per_run_driver_exclusion.md` |
| 0047 | `planned/runtime_systemic_reliability/0047_indexed_idempotency_lookup.md` |
| 0048 | `planned/runtime_systemic_reliability/0048_durable_io_unification.md` |
| 0049 | `planned/runtime_systemic_reliability/0049_llm_client_mechanical_split.md` |
| 0050 | `planned/runtime_systemic_reliability/0050_control_sidecar_all_writers.md` |
| 0051 | `planned/runtime_systemic_reliability/0051_runtime_owned_durable_event_mailbox.md` |
| 0052 | `planned/runtime_systemic_reliability/0052_sync_store_event_loop_tripwire.md` |
| 0053 | `planned/runtime_systemic_reliability/0053_bounded_run_vars_growth.md` |
| 0054 | `planned/runtime_systemic_reliability/0054_runtime_health_counters.md` |
| 0055 | `planned/runtime_systemic_reliability/0055_jsonl_store_honesty.md` |
| 0064 | `planned/runtime_systemic_reliability/0064_prompt_cache_fingerprint_stability.md` |
| 0065 | `planned/runtime_portability/0065_portable_process_and_lock_layer.md` (P0) |
| 0066 | `planned/runtime_portability/0066_portable_io_and_media_reader.md` |
| 0067 | `planned/runtime_systemic_reliability/0067_durable_write_discipline.md` |
| 0068 | `planned/runtime_systemic_reliability/0068_hot_path_store_reads.md` |

\* 026/027/028 numerically collide with completed items of the same prefix
(legacy three-digit numbering; they predate the four-digit convention).
Flagged for the next hygiene pass — renumber the PLANNED trio into the
four-digit space rather than the completed records.

## Proposed

| ID | Item |
|----|------|
| 0031 | `proposed/0031_runtime_tool_spec_adapters_for_gateway_and_mcp.md` |
| 0849 | [Conversation search: tool usage, tool outputs and intermediate thinking](proposed/0849_conversation_search_tool_usage_outputs_and_thinking.md): proposed 2026-10-18; the sources left out of `ConversationSearch` on purpose, with costs and risks. |
| 0850 | [Growing automations: keep the replayed history out of the controller ledger](proposed/0850_growing_automation_history_out_of_the_controller_ledger.md): proposed 2026-10-19; each occurrence copies its up-to-50k-token history into ~5 controller records (29.5 MB for 44 runs), so every automation read parses it (2.5 s for one result). Freeze it once as an artifact ref, like email bodies. |
| 0868 | [Turning own time off also stops a loop that is doing work](proposed/0868_own_time_off_also_stops_a_loop_doing_work.md): proposed 2026-11-11; the toggle's stop command ends a work day too (there is no work switch); queued jobs wait for the next trigger. |
| 0869 | [A wake after a revoke still says "own time resumes"](proposed/0869_wake_after_revoke_still_says_own_time_resumes.md): proposed 2026-11-11; `_wake_from_self_sleep` writes the resume reason without reading the grant. |
| 0870 | [A visit without a word is taken as the previous summon](proposed/0870_a_wordless_visit_is_taken_as_the_previous_summon.md): proposed 2026-11-11; the gateway's `previous_summon_at` reads the newest `summon` marker, a wordless visit's included, so the next visit's identity cue may not tell a look or voice change made before it. |
| 0871 | [A visit's sleep and wake entries count as sleeps](proposed/0871_visit_door_state_entries_count_as_sleeps.md): proposed 2026-11-11; `life_sleep_stats` counts the visit door's `state_history.jsonl` rows, so every visit (a wordless one included) adds a sleep; exclude `written_by: "visit-door"` structurally, gateway + runtime halves. |
| 0036 | `proposed/0036_local_media_residency_bridge_to_core_residency.md` |
| 0038 | `proposed/0038_core_server_pool_residency_affinity.md` |
| 0056 | `proposed/runtime_systemic_reliability/0056_schema_version_and_quarantine_loading.md` |
| 0057 | `proposed/runtime_systemic_reliability/0057_trust_boundary_stamp_registry.md` |
| 0058 | `proposed/runtime_systemic_reliability/0058_terminal_run_archival_helper.md` |
| 0059 | `proposed/runtime_systemic_reliability/0059_memory_span_handler_extraction.md` |
| 0060 | `proposed/runtime_systemic_reliability/0060_visualflow_compiler_decomposition.md` |
| 0061 | `proposed/runtime_systemic_reliability/0061_root_api_deprecation_machinery.md` |
| 0062 | `proposed/runtime_systemic_reliability/0062_dependency_honesty_extras.md` |
| 0063 | `proposed/runtime_systemic_reliability/0063_b3_envelope_lane_unification.md` |

## Deprecated

See `deprecated/DEPRECATED_README.md` for context on the deprecated backlog set.
Recent deprecation:
- `deprecated/0034_agent_runtime_convenience_constructor.md`

| 1159 | `deprecated/1159_a_tool_call_has_a_time_budget_and_the_ledger_shows_its_elapsed_time.md` (operator 2026-11-08: no arbitrary interrupts) |

## Planning notes

- 2026-07-12: the `runtime_systemic_reliability` track landed from the
  maintainer-requested two-adversary meta-analysis (planned 0044-0055,
  proposed 0056-0063). The analysis record was originally committed as
  `planned/029_runtime_meta_analysis_2026_07_12.md` and was renumbered to
  `0044_meta_analysis_record.md` in the same pass (029 collides with a
  completed item; dates do not belong in filenames). The track README
  carries the unanimous DO-NOT-BUILD list (no async kernel, no tick-loop
  decomposition, no new eventing abstraction, no ledger auto-pruning, no
  client-class merge) — treat it as binding unless the maintainer overrules.

2026-11-14: added planned [1214](planned/1214_durable_diary_resolution_projection.md) for the accepted release-recovery scope (root 1209).
