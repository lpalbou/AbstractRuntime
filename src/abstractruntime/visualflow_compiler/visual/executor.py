"""VisualFlow lowering utilities (VisualFlow JSON → Flow IR).

This is a stdlib-only subset of AbstractFlow's visual executor, extracted into
AbstractRuntime so the VisualFlow compiler can run without importing AbstractFlow.

Scope:
- VisualFlow → Flow lowering (no runtime wiring / no web/editor host concerns)
"""

from __future__ import annotations

import json
import keyword
import re
import textwrap
from copy import deepcopy
from typing import Any, Dict, List, Optional, Tuple

from ...core.vars import declared_max_iterations
from ..flow import Flow, RunData
from ..model_call_nodes import LLM_CALL_NODE_TYPES
from ...utils.workspace_paths import (
    BUILTIN_ALLOW_KEY,
    BUILTIN_DENY_KEY,
    READ_ONLY_KEY,
    READ_ONLY_PATHS_KEY,
    merge_builtin_workspace_protection,
)

from .agent_ids import visual_react_workflow_id
from .builtins import control_compare, get_builtin_handler
from .code_executor import create_code_handler, ensure_code_permissions_allowed, normalize_code_permissions
from .execution_metrics import capture_execution_start, finish_execution_metrics
from .function_library import compile_function_library
from .models import NodeType, UnknownNodeTypeError, VisualEdge, VisualFlow
from .pin_expressions import PinExpressionEvaluator, apply_pin_expressions, build_pin_expression_table


# Type alias for data edge mapping
# Maps target_node_id -> { target_pin -> (source_node_id, source_pin) }
DataEdgeMap = Dict[str, Dict[str, tuple[str, str]]]


# Deterministic camera nodes (TOOL_INVOKE effect).
#
# The fixed tool verb is baked into the NODE TYPE at compile time — it must
# NEVER come from a pin or any author-editable field. An editable "tool name"
# pin would reopen the approval-bypass forgery hole (any tool, ungated, one
# text edit away). The trust decision rides the EFFECT CLASS: a model cannot
# author an effect type, so a tool_invoke effect is host-constructed by
# definition (write_chart/write_pdf pattern generalized).
CAMERA_TOOL_INVOKE_VERBS: Dict[str, str] = {
    "camera_open": "camera_open",
    "camera_capture_photo": "camera_capture_photo",
    "camera_capture_video": "camera_capture_video",
    "camera_analyze_media": "analyze_media",
    "camera_close": "camera_close",
    # Mail verbs for flows (`abstractruntime.mail_verbs`): run by the runtime on the run's mailbox.
    "mail_search": "mail.search",
    "mail_get": "mail.get",
    "mail_mark": "mail.mark",
    "mail_label": "mail.label",
    "mail_move": "mail.move",
    "mail_delete": "mail.delete",
    "mail_send": "mail.send",
    "mail_reply": "mail.reply",
    "mail_forward": "mail.forward",
    "mail_attachment": "mail.attachment",
}

# Argument pins forwarded per camera node type. Only these pins reach the
# tool's arguments; empty/None values are omitted so the tool's own defaults
# apply (the tool_parameters omit-None discipline — an omitted arg lets the
# tool default instead of receiving a null it may forbid).
CAMERA_TOOL_INVOKE_ARG_PINS: Dict[str, tuple[str, ...]] = {
    "camera_open": ("camera_id",),
    "camera_capture_photo": ("camera", "timeout_s"),
    "camera_capture_video": ("camera", "duration_s", "timeout_s"),
    "camera_analyze_media": ("file_path", "question"),
    "camera_close": ("camera",),
    "mail_search": ("mailbox", "query", "folder", "limit"),
    "mail_get": ("mailbox", "ids"),
    "mail_mark": ("mailbox", "ids", "seen", "flagged"),
    "mail_label": ("mailbox", "ids", "add", "remove"),
    "mail_move": ("mailbox", "ids", "folder"),
    "mail_delete": ("mailbox", "ids", "permanent"),
    "mail_send": ("mailbox", "to", "cc", "bcc", "subject", "text", "html", "attachments"),
    "mail_reply": ("mailbox", "id", "text", "html", "reply_all"),
    "mail_forward": ("mailbox", "id", "to", "note"),
    "mail_attachment": ("mailbox", "id", "index"),
}

# ---------------------------------------------------------------------------
# Entity-memory effect nodes (the entity "brain" lane — abstractflow 0153).
# ---------------------------------------------------------------------------
# Each node type maps 1:1 to a first-class runtime EffectType whose handler is
# registered ONLY on an ENTITY runtime (open_entity_runtime / the gateway door
# binds the handlers to exactly one home). The node assembles the effect
# payload from its input pins verbatim — dropping unset pins so seam-handler
# defaults apply — and defers execution via `_pending_effect` (the camera /
# tool_invoke precedent; the compiler dispatches EffectType(<string>)
# generically). On a runtime WITHOUT the entity handlers these effects fail
# loudly ("no effect handler registered"), which is the deposit-gate design:
# voluntariness/authorship is a property of the caller CHANNEL, never the
# payload — the node carries no author/entity pin at all.
#
# Value: node_type -> (effect_type_string, forwarded_arg_pins).
# Pin names mirror the seam-handler payload contracts exactly
# (integrations/abstractmemory/seam_handlers.py + identity/diary.py); a
# renamed pin here silently starves the handler, so treat this map as part
# of that contract.
ENTITY_MEMORY_EFFECT_PINS: Dict[str, tuple[str, tuple[str, ...]]] = {
    # Passive/deliberate reconstruction: one bounded recall (pure read;
    # strengthening happens only at memory_commit).
    "memory_recall": (
        "memory_recall",
        (
            "cue_text",
            "scopes",
            "view",
            "effort",
            "budget",
            "participants",
            "anchor_record_ids",
            "patterns",
            "turn_id",
            "escalation_reason",
            "journal",
            "trace_id",
        ),
    ),
    # The involuntary trail: commit the selection actually used into the
    # usage trail (MEMORY_ACCESS — the ONLY strengthening path).
    "memory_commit": (
        "memory_access",
        ("trace_id", "used_record_ids", "prompt_token_estimate"),
    ),
    # Formation: land typed records (episode/summary/lesson/interest/...) in
    # the graph; verbatim text goes to the runtime artifact store.
    "memory_form": (
        "memory_form",
        ("records", "scope", "turn_id", "idempotency_key"),
    ),
    # Deliberate salience acts: reinforce / attenuate / refocus / close.
    # ttl_activity (NOT "ttl"): the seam handler validates ttl_activity loudly
    # (seam_handlers.py) — the misnamed pin silently starved it, inverting a
    # bounded refocus into "never expires" (wave-3 adversary C, P1-2).
    "memory_adjust": (
        "memory_adjust",
        ("op", "record_id", "reason", "weight", "ttl_activity", "scope", "turn_id"),
    ),
    # Feelings: elected valence (appraise) + scar/bond lifecycle + gradation reads.
    "memory_appraise": (
        "memory_appraise",
        (
            "op",
            "target_id",
            "target_ids",
            "sign",
            "magnitude",
            "reason",
            "scar",
            "bond",
            "scar_id",
            "bond_id",
            "lesson_record_id",
            "at_seq",
            "scope",
            "turn_id",
        ),
    ),
    # The book: the entity-elected diary (sole-author chain + projection).
    "diary_write": (
        "diary_write",
        (
            "text",
            "gist",
            "kind",
            "visibility",
            "anchor_record_ids",
            "anchor_graph_ids",
            "as_of_seq",
            "remind_at",
            "resolves",
            "explores",
            "receipts",
            "turn_id",
            # Writer-declared mechanical authorship (runtime c5271): rides
            # into the projection's attributes so the bridge guard reads
            # projections and formed records through ONE key. Only
            # MACHINE-worded writes stamp it — entity-elected words never.
            "digest_method",
        ),
    ),
    "diary_read": (
        "diary_read",
        ("entry_id", "reason", "turn_id"),
    ),
    # The night: one engine sleep_pass call (six phases: resolution,
    # maintenance, world models, mining, identity review, dream). Honest
    # non-runs return {ran: false, reason} — lease-held / operator-paused.
    "memory_consolidate": (
        "memory_consolidate",
        ("scopes", "include_dream", "include_identity", "report_only",
         "max_candidates", "scan_limit"),
    ),
    # Deliberate reach (active reconstruction): probe / expand / familiarity.
    # reason is MANDATORY on probe+expand (deliberate acts are audited).
    "memory_probe": (
        "memory_probe",
        ("op", "cue", "record_ids", "reason", "effort", "depth",
         "max_records", "token_budget"),
    ),
    # Life reads: alive_drives / cognition_health / entity_card (pure reads).
    "life_query": (
        "life_query",
        ("op", "k", "as_of"),
    ),
    # Tending: the ONE tend-election route shared with the chat driver
    # (memory's ```tend grammar — pin/silence/refocus/heal_scar/break_bond/
    # revisit/dispose). The payload carries the fence BODY verbatim; grammar
    # and verbs stay ENGINE-OWNED (parse_tend_block + apply_tend_elections;
    # the consent-vocabulary lesson: no second spelling is minted here).
    # Refusals return as DATA in the result, never fail the effect.
    "memory_tend": (
        "memory_tend",
        # `channel` is the door-verified reflection channel (memory tend.py
        # 2026-07-25: tending refuses without it — the privileged default
        # was removed). The door injects it on stamped runs; a home-direct
        # flow states it where true by construction.
        ("body", "scope", "channel"),
    ),
    # Tools (flow 0.0.10, operator find 2026-07-25 — the flow lane served
    # ZERO tools): the phase's grant resolves into native declarations
    # (entity_tools_query, pure read) and each returned batch executes under
    # the grant RE-RESOLVED in the handler (entity_tools_execute — the
    # flow's declared list can never widen it; identity/tool_effects.py is
    # the handler pair, identity/tools.py the one executor, tier gating
    # runtime-owned; c5285/c5286 + runtime's same-hour ship). Node types
    # mirror the EffectType strings exactly — no second spelling.
    # enable_workspace deliberately NOT forwarded: the kwarg no longer
    # subtracts anything runtime-side (workspace follows the GRANT — their
    # fable5 F-fold); a dead payload surface here would only invite a
    # phantom knob in the editor.
    "entity_tools_query": (
        "entity_tools_query",
        ("phase",),
    ),
    "entity_tools_execute": (
        "entity_tools_execute",
        ("tool_calls", "phase", "max_calls"),
    ),
    # Publish to channel (`core/publish.py`): not an entity effect, but the same fixed-type
    # mechanism (the EffectType is baked from the node type; pins mirror the payload). Notify me
    # saves its Who / Where in the node's effectConfig (`recipient`, `channels`): a pin value
    # wins, else the config's (`PUBLISH_CONFIG_KEYS`); neither = "me" on every channel.
    "publish_event": ("publish_event", ("channel", "type", "title", "body", "subject", "data", "alert", "recipient", "channels")),
}

# Publish to channel: the payload fields a node may carry in its effectConfig (Notify me's
# "Who" and "Where"), used when the pin of the same name gives nothing.
PUBLISH_CONFIG_KEYS = ("recipient", "channels")


# The `generate_music` node: every key it reads from its pins and config, with its type. A
# key a node carries that is not here fails that node when it runs (`_create_generate_music_handler`).
# Text (a non-empty string, trimmed at its ends: inner lines, tags and spacing are kept):
_GENERATE_MUSIC_TEXT_KEYS = (
    "lyrics",
    "text_planner_mode",
    "vocal_language",
    "negative_prompt",
    "keyscale",
    "timesignature",
)
# (key, aliases, "number" | "integer"): a number is an int or float sent as given; an integer
# is exact (a large seed keeps every digit; 7.5 fails).
_GENERATE_MUSIC_NUMBER_KEYS = (
    ("duration_s", ("duration", "durationS"), "number"),
    ("bpm", (), "number"),
    ("seed", (), "integer"),
    ("sample_rate", ("sampleRate",), "integer"),
    ("num_inference_steps", ("numInferenceSteps",), "integer"),
    ("guidance_scale", ("guidanceScale",), "number"),
    ("fade_out_s", (), "number"),
)
# true / false (a bool, 0 / 1, or true/false/yes/no/on/off):
_GENERATE_MUSIC_FLAG_KEYS = (
    "instrumental",
    "enhance_prompt",
    "structure_prompt",
    "auto_lyrics",
    "planning",
    "allow_early_end",
    "structure_fill",
    "silence_after_song_end",
)
# The inputs a node shows (the names above, the prompt, the format, the backend and model
# selectors, the backend's own options `extra`, and the structured ones).
_GENERATE_MUSIC_PRIMARY_KEYS = frozenset(
    {
        "prompt",
        "format",
        "music_provider",
        "music_model",
        "extra",
        "composition_plan",
        "positive_styles",
        "negative_styles",
        *_GENERATE_MUSIC_TEXT_KEYS,
        *(key for key, _aliases, _kind in _GENERATE_MUSIC_NUMBER_KEYS),
        *_GENERATE_MUSIC_FLAG_KEYS,
    }
)
_GENERATE_MUSIC_KEYS = frozenset(
    {
        *_GENERATE_MUSIC_PRIMARY_KEYS,
        "text",  # = prompt
        "response_format",  # = format
        "musicProvider",
        "provider_music",
        "musicModel",
        "model_music",
        # Read to be refused by name: the backend selector is `music_provider`.
        "music_backend",
        "musicBackend",
        "backend_music",
        *(alias for _key, aliases, _kind in _GENERATE_MUSIC_NUMBER_KEYS for alias in aliases),
    }
)
# `provider` / `model` on a `generate_music` node (config, pin defaults, its own pins) are the
# music backend and model under their older names: AbstractFlow's editor reads them so since
# its first `generate_music` node (0.3.13, `useFlow.ts` copies them to `music_provider` /
# `music_model`). They are honoured the same way: used when `music_provider` / `music_model`
# is not set; when it is, it wins and the older key is named in `meta.ignored_keys`.
_GENERATE_MUSIC_LEGACY_SELECTORS = {"provider": "music_provider", "model": "music_model"}
# Keys AbstractFlow's published editor wrote on a `generate_music` node that never had an effect
# in the runtime: accepted, never sent, named in the node's `meta.ignored_keys`. They are the text
# route of the legacy `llm_call` music node, written by the editor's conversion
# (`src/utils/visualFlowCompat.ts`), and no runtime ever read them.
_GENERATE_MUSIC_IGNORED_KEYS = frozenset({"runtime_provider", "runtime_model"})


class GenerateMusicInputRefused(ValueError):
    """A `generate_music` input whose value the node cannot send as given (`7.5` for a seed,
    `"maybe"` for a flag ...). It carries the refusal contract (`request_refused`, `named_by`,
    `named_by_source` = the input), so the runtime fails the run as a typed refusal
    (`error_details.failure_kind == "request_refused"`), once, never retried."""

    request_refused = True
    named_by = "request"

    def __init__(self, input_name: str, message: str) -> None:
        super().__init__(message)
        self.named_by_source = input_name
# Keys of any effect node's config that the compiler itself reads.
_EFFECT_NODE_KEYS = frozenset({"continueOnError", "continue_on_error", "_visual_type"})


def publish_config_defaults(node_type: str, config: Any) -> Dict[str, Any]:
    """`{recipient?, channels?}` from a publish_event node's effectConfig (copies), else {}."""
    if node_type != "publish_event" or not isinstance(config, dict):
        return {}
    import copy

    out: Dict[str, Any] = {}
    for key in PUBLISH_CONFIG_KEYS:
        value = config.get(key)
        if value is None or (isinstance(value, str) and not value.strip()):
            continue
        out[key] = copy.deepcopy(value)
    return out

# Pins whose values are structured (arrays/objects). Authors often supply
# these as JSON strings in pin defaults; parse those so the seam handler
# receives real structures (mirrors the tool_calls JSON-default discipline).
ENTITY_MEMORY_JSON_PINS = {
    "scopes",
    "record_ids",
    "budget",
    "participants",
    "anchor_record_ids",
    "anchor_graph_ids",
    "patterns",
    "records",
    "used_record_ids",
    "target_ids",
    "receipts",
    "tool_calls",
    "channels",
}


# Node types whose EXECUTION semantics live in compiler-layer adapters
# (compiler.py dispatches them by `_visual_type`), not in _create_handler
# branches — their base handler is a legitimate input passthrough. The GAP-2
# unknown-type refusal must tolerate them or it false-positives on real
# nodes (flow's c5197 find: `memact_compose` refused while compiler.py:4579
# handles it — the guard's known-set was the executor's branches only). A
# drift pin (test_visual_unknown_node_type_refuses.py) asserts this set
# covers every `visual_type ==` dispatch in compiler.py.
COMPILER_LAYER_NODE_TYPES = frozenset({
    "add_message",
    # Automation controller nodes (abstractruntime.automations.adapters).
    "automation",
    "memact_compose",
    "set_var_property",
    "set_vars",
    "add_to_list",
})


def _unknown_node_message(type_str: str) -> str:
    return (
        f"unknown VisualFlow node type {type_str!r}: this runtime's compiler has no "
        "handler for it (likely version skew - the flow was authored for a newer "
        "abstractruntime; upgrade the server or remove the node). Refusing loudly "
        "instead of running a silent no-op."
    )


def _build_data_edge_map(edges: List[VisualEdge]) -> DataEdgeMap:
    """Build a mapping of data edges for input resolution."""
    data_edges: DataEdgeMap = {}

    for edge in edges:
        # Skip execution edges
        if edge.sourceHandle == "exec-out" or edge.targetHandle == "exec-in":
            continue

        if edge.target not in data_edges:
            data_edges[edge.target] = {}

        target_handle = str(edge.targetHandle or "")
        if target_handle in data_edges[edge.target]:
            prev_source, prev_handle = data_edges[edge.target][target_handle]
            raise ValueError(
                "Multiple data edges target the same input pin. "
                f"Target '{edge.target}.{target_handle}' is already wired from "
                f"'{prev_source}.{prev_handle}' and cannot also be wired from "
                f"'{edge.source}.{edge.sourceHandle}'. Use multi-entry route overrides "
                "for per-execution-path values instead of wiring duplicate data inputs."
            )

        data_edges[edge.target][target_handle] = (edge.source, edge.sourceHandle)

    return data_edges


def _reads_run_vars(handler):
    """Mark a node function that reads the run's variables: it is called `(input_data, run_vars)`.

    Every other node function is called `(input_data)`. The run's variables are handed over by
    whoever calls the function (the two call sites: `_ensure_node_output` for a pure node,
    `_create_data_aware_handler` for an executed one), from the `RunData` of the run.
    """
    setattr(handler, "_reads_run_vars", True)
    return handler


def visual_to_flow(visual: VisualFlow) -> Flow:
    """Convert a visual flow definition to an AbstractFlow `Flow`."""
    import datetime

    # Authoring-time lowering:
    # - Multi-entry exec fan-in + per-entry input overrides are lowered into
    #   internal join_exec/path_mux junction nodes.
    #
    # This keeps the persisted authoring graph clean while keeping runtime
    # semantics centralized in AbstractRuntime (framework ADR-0012).
    # - Reroute (relay) nodes are visual only: chains are rewired source -> target
    #   and the reroutes removed, first, so everything after sees no reroute.
    # - A limit on a wire (`edge.data.loopLimit`) becomes a loop_limit node on that
    #   wire, before multi-entry lowering keys the entry routes.
    # - An execution wire that loops back out of a ForEach / For / While body is
    #   refused here (the run would never end; backlog 1018), before any limit on
    #   it is lowered.
    from .loop_back_check import refuse_loop_backs_out_of_bodies
    from .loop_limit_lowering import lower_loop_limits
    from .multi_entry_lowering import lower_authoring_multi_entry
    from .reroute_lowering import lower_reroutes

    visual = lower_authoring_multi_entry(lower_loop_limits(refuse_loop_backs_out_of_bodies(lower_reroutes(visual))))

    flow = Flow(visual.id)

    data_edge_map = _build_data_edge_map(visual.edges)

    # Node outputs computed during execution (the visual data-edge evaluation cache) belong to
    # ONE run and live with it (`RunData`, made by `flow.run_data(run)` and handed to every node
    # function below as an argument): this flow is one object for every run of the workflow.
    # What the flow itself keeps is fixed at compile time.
    flow.resolves_data_edges = True
    flow._data_edge_map = data_edge_map  # type: ignore[attr-defined]
    flow._pure_node_ids = set()  # type: ignore[attr-defined]
    flow._volatile_pure_node_ids = set()  # type: ignore[attr-defined]
    # The "static" node outputs (literals, schemas, etc.): what every run starts with.
    static_node_outputs = flow._static_node_outputs

    def _normalize_pin_defaults(raw: Any) -> Dict[str, Any]:
        if not isinstance(raw, dict):
            return {}
        out: Dict[str, Any] = {}
        for k, v in raw.items():
            if not isinstance(k, str) or not k:
                continue
            # Allow JSON-serializable values (including arrays/objects) for defaults.
            # These are cloned at use-sites to avoid cross-run mutation.
            if v is None or isinstance(v, (str, int, float, bool, dict, list)):
                out[k] = v
        return out

    def _clone_default(value: Any) -> Any:
        # A run's own copy of a list or object that belongs to the compiled workflow (a pin
        # default, a value configured on a node): nothing a run does to it reaches another run.
        # A value that cannot be copied raises here: it is never handed out shared instead.
        if isinstance(value, (dict, list)):
            return deepcopy(value)
        return value

    pin_defaults_by_node_id: Dict[str, Dict[str, Any]] = {}
    for node in visual.nodes:
        raw_defaults = node.data.get("pinDefaults") if isinstance(node.data, dict) else None
        normalized = _normalize_pin_defaults(raw_defaults)
        if normalized:
            pin_defaults_by_node_id[node.id] = normalized

    # Inline pin expressions (tier 1, 2026-07-25): compiled ONCE here so an
    # unparseable expression fails the BUILD naming node+pin (compile is the
    # honesty boundary — same law as connected-unknown-node refusal). Stored
    # in their own node.data field (never pinDefaults) so pre-expression
    # compilers skew SAFE: unread key -> pin falls back to default/absent ->
    # falsy conditions keep loops bounded. See pin_expressions.py.
    #
    # The flow-level function library (tier 2) compiles FIRST: expressions may
    # call declared functions (`build_again(vars.state, 3)`), so evaluators
    # need the compiled namespace at their own compile time. An invalid
    # function fails the build here, attributed by name (same honesty
    # boundary as an unparseable expression).
    flow_function_library = compile_function_library(getattr(visual, "functions", None))
    pin_expressions_by_node_id = build_pin_expression_table(
        visual.nodes, library=flow_function_library
    )

    LITERAL_NODE_TYPES = {
        "literal_string",
        "literal_number",
        "literal_boolean",
        "literal_json",
        "json_schema",
        "literal_array",
    }

    pure_base_handlers: Dict[str, Any] = {}
    pure_node_ids: set[str] = set()

    def _has_execution_pins(type_str: str, node_data: Dict[str, Any]) -> bool:
        # Internal junction nodes always have execution semantics, even if a host
        # built the VisualFlow programmatically without template pin metadata.
        if type_str == "join_exec":
            return True
        pins: list[Any] = []
        inputs = node_data.get("inputs")
        outputs = node_data.get("outputs")
        if isinstance(inputs, list):
            pins.extend(inputs)
        if isinstance(outputs, list):
            pins.extend(outputs)

        if pins:
            for p in pins:
                if isinstance(p, dict) and p.get("type") == "execution":
                    return True
            return False

        if type_str in LITERAL_NODE_TYPES:
            return False
        # These nodes are pure (data-only) even if the JSON document omitted template pins.
        # This keeps programmatic tests and host-built VisualFlows portable.
        if type_str in {"get_var", "get_vars", "get_context", "bool_var", "var_decl"}:
            return False
        if type_str == "break_object":
            return False
        if type_str == "tool_parameters":
            return False
        if get_builtin_handler(type_str) is not None:
            return False
        return True

    def _own_input_pin_ids(node_id: str, node_data: Dict[str, Any]) -> set[str]:
        """Declared data inputs that carry something of their own: a wire, a default or an expression."""
        own = set(data_edge_map.get(node_id, {}).keys())
        own |= set(pin_defaults_by_node_id.get(node_id, {}).keys())
        own |= set((pin_expressions_by_node_id.get(node_id) or {}).keys())
        return own & _input_pin_ids(node_data)

    def _input_pin_ids(node_data: Dict[str, Any]) -> set[str]:
        pins = node_data.get("inputs") if isinstance(node_data, dict) else None
        if not isinstance(pins, list):
            return set()
        out: set[str] = set()
        for pin in pins:
            if not isinstance(pin, dict):
                continue
            if pin.get("type") == "execution":
                continue
            pin_id = pin.get("id")
            if isinstance(pin_id, str) and pin_id:
                out.add(pin_id)
        return out

    volatile_pure_node_ids: set[str] = getattr(flow, "_volatile_pure_node_ids", set())  # type: ignore[attr-defined]

    # Pure nodes whose function takes the run's variables (see `_reads_run_vars`).
    run_vars_reader_ids: set[str] = set()

    def _ensure_node_output(run_data: RunData, node_id: str) -> None:
        # `run_data` is the calling run's own (its node outputs, its vars, the pure nodes it is
        # resolving): another run of this workflow may be resolving the same node right now.
        node_outputs = run_data.node_outputs
        if node_id in node_outputs and node_id not in volatile_pure_node_ids:
            return

        handler = pure_base_handlers.get(node_id)
        if handler is None:
            return

        evaluating = run_data.evaluating
        if node_id in evaluating:
            raise ValueError(f"Data edge cycle detected at '{node_id}'")

        evaluating.add(node_id)
        try:
            resolved_input: Dict[str, Any] = {}

            for target_pin, (source_node, source_pin) in data_edge_map.get(node_id, {}).items():
                _ensure_node_output(run_data, source_node)
                if source_node not in node_outputs:
                    continue
                source_output = node_outputs[source_node]
                if isinstance(source_output, dict) and source_pin in source_output:
                    value = source_output[source_pin]
                elif source_pin in ("result", "output"):
                    value = source_output
                else:
                    continue
                # A literal node's value belongs to the compiled workflow (one object for every
                # run): a run gets its own copy, so nothing it does to it reaches another run.
                if source_node in literal_node_ids and isinstance(value, (dict, list)):
                    value = deepcopy(value)
                resolved_input[target_pin] = value

            defaults = pin_defaults_by_node_id.get(node_id)
            if defaults:
                for pin_id, value in defaults.items():
                    if pin_id in data_edge_map.get(node_id, {}):
                        continue
                    if pin_id not in resolved_input:
                        resolved_input[pin_id] = _clone_default(value)

            # Pin expressions apply LAST: each sees the pin's would-have-been
            # value (wire or default) as `value` and replaces it. Evaluated at
            # every resolution — pure consumers re-pull volatile inputs, so
            # expression freshness matches the get_var chains they replace.
            apply_pin_expressions(
                resolved_input,
                pin_expressions_by_node_id.get(node_id),
                run_data.run_vars,
            )

            if node_id in run_vars_reader_ids:
                result = handler(resolved_input if resolved_input else {}, run_data.run_vars)
            else:
                result = handler(resolved_input if resolved_input else {})
            node_outputs[node_id] = result
        finally:
            # IMPORTANT: even if an upstream pure node raises (bad input / parse_json failure),
            # we must not leave `node_id` in `evaluating`, otherwise later evaluations can
            # surface as a misleading "data edge cycle" at this node.
            try:
                evaluating.remove(node_id)
            except KeyError:
                pass

    EFFECT_NODE_TYPES = {
        "ask_user",
        "answer_user",
        "model_residency",
        # The nodes lowered to LLM_CALL (one definition, shared with compiler.py and hosts).
        *LLM_CALL_NODE_TYPES,
        "listen_voice",
        "tool_calls",
        "call_tool",
        "wait_until",
        "wait_event",
        "emit_event",
        "memory_note",
        "memory_query",
        "memory_tag",
        "memory_compact",
        "memory_rehydrate",
        "memory_kg_assert",
        "memory_kg_query",
        "memory_kg_resolve",
        "memory_revise",
        # Deterministic camera nodes (fixed-verb TOOL_INVOKE; see
        # CAMERA_TOOL_INVOKE_VERBS at module level).
        *CAMERA_TOOL_INVOKE_VERBS,
        # Entity-memory effect nodes (the entity "brain" lane; see
        # ENTITY_MEMORY_EFFECT_PINS at module level).
        *ENTITY_MEMORY_EFFECT_PINS,
    }

    literal_node_ids: set[str] = set()
    # Pre-evaluate literal nodes and store their values
    for node in visual.nodes:
        type_str = node.type.value if hasattr(node.type, "value") else str(node.type)
        if type_str in LITERAL_NODE_TYPES:
            literal_value = node.data.get("literalValue")
            static_node_outputs[node.id] = {"value": literal_value}
            literal_node_ids.add(node.id)
    # `static_node_outputs` (typically only literal nodes) is now complete and stays as it is:
    # every run's node outputs start as a copy of it (`Flow.run_data`).

    # Compute execution reachability and ignore disconnected execution nodes.
    #
    # Visual editors often contain experimentation / orphan nodes. These should not
    # prevent execution of the reachable pipeline.
    exec_node_ids: set[str] = set()
    for node in visual.nodes:
        type_str = node.type.value if hasattr(node.type, "value") else str(node.type)
        if type_str in LITERAL_NODE_TYPES:
            continue
        if _has_execution_pins(type_str, node.data):
            exec_node_ids.add(node.id)

    def _pick_entry() -> Optional[str]:
        # Prefer explicit entryNode if it is an execution node.
        if isinstance(getattr(visual, "entryNode", None), str) and visual.entryNode in exec_node_ids:
            return visual.entryNode
        # Otherwise, infer entry as a node with no incoming execution edges.
        targets = {e.target for e in visual.edges if getattr(e, "targetHandle", None) == "exec-in"}
        for node in visual.nodes:
            if node.id in exec_node_ids and node.id not in targets:
                return node.id
        # Fallback: first exec node in document order
        for node in visual.nodes:
            if node.id in exec_node_ids:
                return node.id
        return None

    entry_exec = _pick_entry()
    reachable_exec: set[str] = set()
    if entry_exec:
        adj: Dict[str, list[str]] = {}
        for e in visual.edges:
            if getattr(e, "targetHandle", None) != "exec-in":
                continue
            if e.source not in exec_node_ids or e.target not in exec_node_ids:
                continue
            adj.setdefault(e.source, []).append(e.target)
        stack = [entry_exec]
        while stack:
            cur = stack.pop()
            if cur in reachable_exec:
                continue
            reachable_exec.add(cur)
            for nxt in adj.get(cur, []):
                if nxt not in reachable_exec:
                    stack.append(nxt)

    ignored_exec = sorted([nid for nid in exec_node_ids if nid not in reachable_exec])
    if ignored_exec:
        # Runtime-local metadata for hosts/UIs that want to show warnings.
        flow._ignored_exec_nodes = ignored_exec  # type: ignore[attr-defined]

    def _decode_separator(value: str) -> str:
        return value.replace("\\n", "\n").replace("\\t", "\t").replace("\\r", "\r")

    def _resolve_user_file_path(payload: Dict[str, Any], file_path: str, *, operation: str, write: bool):
        """Resolve a node's file path under the run's workspace policy.

        `write` is REQUIRED at every call site: a node that writes to the
        filesystem is refused in a read-only workspace (automations contract
        C4), so a new writer cannot forget to declare itself."""
        from pathlib import Path

        from abstractruntime.utils.workspace_paths import is_workspace_read_only, path_is_read_only

        if write and is_workspace_read_only(payload):
            raise ValueError(f"{operation} refused: this workspace is read-only")
        resolved_pair = None
        try:
            from abstractruntime.integrations.abstractcore.workspace_scoped_tools import (
                WorkspaceScope,
                resolve_user_path,
                resolve_user_workspace_path,
            )

            scope = WorkspaceScope.from_input_data(payload)
            if scope is not None:
                resolved = resolve_user_workspace_path(scope=scope, user_path=file_path)
                resolved_pair = (resolved.resolved_path, resolved.virtual_path)
        except Exception as e:
            raise ValueError(f"{operation} path rejected by workspace policy: {e}") from e

        if resolved_pair is None:
            path = Path(file_path).expanduser()
            if not path.is_absolute():
                path = Path.cwd() / path
            resolved_pair = (path, str(path))
        if write and path_is_read_only(payload, resolved_pair[0]):
            raise ValueError(f"{operation} refused: '{resolved_pair[1]}' is inside a read-only mount")
        return resolved_pair

    def _workspace_root_for(resolved_path: Any, virtual_path: Any):
        """Derive the workspace root that `virtual_path` was resolved against.

        The resolver maps a workspace-relative virtual path (e.g.
        'reports/co-scientist-....pdf') onto an absolute path; peeling the
        virtual path's components off the tail of the absolute path yields the
        root the report's OTHER relative refs (figures/) resolve against. Used
        only to let the PDF/DOCX renderer embed workspace-local images inline;
        any mismatch returns None (renderer falls back to a caption note).
        """
        from pathlib import PurePath, Path as _P

        try:
            rp = _P(str(resolved_path)).resolve()
            # Split on BOTH separators (a backslash virtual path must not peel
            # depth 1 and mis-root the base — adversary P2-4).
            vp = str(virtual_path or "").strip().lstrip("/\\")
            if not vp:
                return rp.parent
            comps = [c for c in PurePath(vp.replace("\\", "/")).parts if c and c != "."]
            depth = len(comps)
            if depth == 0:
                return rp.parent
            # SECURITY (adversary P0): peeling the virtual-path depth off the
            # resolved path only yields a valid workspace root if the resolved
            # path actually ENDS WITH those components. When the resolver had
            # no workspace scope it returns the absolute path as the virtual
            # path too, so depth == full component count and a naive peel
            # collapses base_dir to "/" — making the renderer's containment
            # check vacuous (any image anywhere on disk would embed). Verify
            # the tail matches and never peel past root; on any mismatch
            # return None so the renderer degrades to a caption note.
            if tuple(rp.parts[-depth:]) != tuple(comps):
                return None
            root = rp
            for _ in range(depth):
                if root == root.parent:
                    return None
                root = root.parent
            return root
        except Exception:
            return None

    def _artifact_id_from_value(value: Any) -> str:
        if isinstance(value, dict):
            raw = value.get("$artifact") or value.get("artifact_id")
            if isinstance(raw, str) and raw.strip():
                return raw.strip()
        if isinstance(value, str) and value.strip():
            return value.strip()
        return ""

    def _artifact_store_from_payload(payload: Dict[str, Any]) -> Any:
        store = payload.get("_runtime_artifact_store")
        return store if store is not None else None

    def _runtime_artifact_ref(meta: Any) -> Dict[str, Any]:
        tags = dict(getattr(meta, "tags", None) or {})
        ref: Dict[str, Any] = {
            "$artifact": str(getattr(meta, "artifact_id", "") or ""),
            "artifact_id": str(getattr(meta, "artifact_id", "") or ""),
            "run_id": str(getattr(meta, "run_id", "") or "") or None,
            "content_type": str(getattr(meta, "content_type", "") or "") or None,
            "modality": str(tags.get("modality") or "") or None,
        }
        filename = str(tags.get("filename") or "").strip()
        if filename:
            ref["filename"] = filename
        source_path = str(tags.get("path") or tags.get("source_path") or "").strip()
        if source_path:
            ref["source_path"] = source_path
        size_bytes = getattr(meta, "size_bytes", None)
        if size_bytes is not None:
            try:
                ref["size_bytes"] = int(size_bytes)
            except Exception:
                pass
        return {k: v for k, v in ref.items() if v is not None}

    def _workspace_child_virtual_path(base_virtual_path: str, child_rel: str) -> str:
        base0 = str(base_virtual_path or "").strip().strip("/")
        rel0 = str(child_rel or "").strip().strip("/")
        if not base0:
            return rel0
        if not rel0:
            return base0
        return f"{base0}/{rel0}"

    def _parse_extensions(value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, list):
            items = value
        elif isinstance(value, tuple):
            items = list(value)
        else:
            items = str(value).replace("\n", ",").split(",")
        out: list[str] = []
        seen: set[str] = set()
        for item in items:
            text = str(item or "").strip().lower()
            if not text:
                continue
            if text.startswith("."):
                text = text[1:]
            if text and text not in seen:
                out.append(text)
                seen.add(text)
        return out

    def _create_read_file_handler(_data: Dict[str, Any]):
        import json

        def handler(input_data: Any) -> Dict[str, Any]:
            payload = input_data if isinstance(input_data, dict) else {}
            raw_path = payload.get("file_path")
            if not isinstance(raw_path, str) or not raw_path.strip():
                raise ValueError("read_file requires a non-empty 'file_path' input.")

            file_path = raw_path.strip()
            path, virtual_path = _resolve_user_file_path(payload, file_path, operation="read_file", write=False)

            if not path.exists():
                raise FileNotFoundError(f"File not found: {file_path}")
            if not path.is_file():
                raise ValueError(f"Not a file: {file_path}")

            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError as e:
                raise ValueError(f"Cannot read '{file_path}' as UTF-8: {e}") from e

            # Detect JSON primarily from file extension; also opportunistically parse
            # when the content looks like JSON. Markdown and text are returned as-is.
            lower_name = path.name.lower()
            content_stripped = text.lstrip()
            looks_like_json = bool(content_stripped) and content_stripped[0] in "{["

            if lower_name.endswith(".json"):
                try:
                    return {"content": json.loads(text), "file_path": virtual_path}
                except Exception as e:
                    raise ValueError(f"Invalid JSON in '{file_path}': {e}") from e

            if looks_like_json:
                try:
                    return {"content": json.loads(text), "file_path": virtual_path}
                except Exception:
                    pass

            return {"content": text, "file_path": virtual_path}

        return handler

    def _create_write_file_handler(_data: Dict[str, Any]):
        import json

        def handler(input_data: Any) -> Dict[str, Any]:
            payload = input_data if isinstance(input_data, dict) else {}
            raw_path = payload.get("file_path")
            if not isinstance(raw_path, str) or not raw_path.strip():
                raise ValueError("write_file requires a non-empty 'file_path' input.")

            file_path = raw_path.strip()
            path, virtual_path = _resolve_user_file_path(payload, file_path, operation="write_file", write=True)

            raw_content = payload.get("content")

            if path.name.lower().endswith(".json"):
                if isinstance(raw_content, str):
                    try:
                        raw_content = json.loads(raw_content)
                    except Exception as e:
                        raise ValueError(f"write_file JSON content must be valid JSON: {e}") from e
                text = json.dumps(raw_content, indent=2, ensure_ascii=False)
                if not text.endswith("\n"):
                    text += "\n"
            else:
                if raw_content is None:
                    text = ""
                elif isinstance(raw_content, str):
                    text = raw_content
                elif isinstance(raw_content, (dict, list)):
                    text = json.dumps(raw_content, indent=2, ensure_ascii=False)
                else:
                    text = str(raw_content)

            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")

            return {"bytes": len(text.encode("utf-8")), "file_path": virtual_path}

        return handler

    def _create_read_pdf_handler(_data: Dict[str, Any]):
        def handler(input_data: Any) -> Dict[str, Any]:
            payload = input_data if isinstance(input_data, dict) else {}
            raw_path = payload.get("file_path")
            if not isinstance(raw_path, str) or not raw_path.strip():
                raise ValueError("read_pdf requires a non-empty 'file_path' input.")

            file_path = raw_path.strip()
            path, virtual_path = _resolve_user_file_path(payload, file_path, operation="read_pdf", write=False)

            if not path.exists():
                raise FileNotFoundError(f"File not found: {file_path}")
            if not path.is_file():
                raise ValueError(f"Not a file: {file_path}")
            if path.suffix.lower() != ".pdf":
                raise ValueError("read_pdf requires a .pdf file path.")

            from abstractruntime.documents import extract_pdf_text

            result = extract_pdf_text(
                path,
                page_start=payload.get("page_start"),
                page_end=payload.get("page_end"),
                max_chars=payload.get("max_chars"),
            )
            return {
                "content": result.content,
                "pages": result.pages,
                "processed_pages": result.processed_pages,
                "metadata": result.metadata,
                "warnings": result.warnings,
                "truncated": result.truncated,
                "content_type": "application/pdf",
                "file_path": virtual_path,
            }

        return handler

    def _resolve_report_branding(payload: Dict[str, Any]) -> Any:
        """Branding for report writers: ON by default with run provenance.

        The framework identity (AbstractFramework/AbstractFlow · date ·
        workflow@version · abstractframework.ai) rides every generated
        pdf/docx discreetly (operator directive 2026-07-15). A `branding`
        input of False/"false"/"none"/"off" disables it; a dict merges over
        the defaults. The workflow label derives from the run's workflow id
        (`bundle@version:flow` → `bundle@version`; plain ids stay as-is).
        """
        raw = payload.get("branding")
        if isinstance(raw, str) and raw.strip().lower() in {"false", "none", "off", "0"}:
            return None
        if raw is False:
            return None
        wid = str(payload.get("_runtime_workflow_id") or "").strip()
        workflow_label = wid.split(":", 1)[0] if wid else ""
        defaults: Dict[str, Any] = {"workflow": workflow_label}
        if isinstance(raw, dict):
            merged = dict(defaults)
            merged.update({k: v for k, v in raw.items() if v is not None})
            return merged
        return defaults

    def _create_write_pdf_handler(_data: Dict[str, Any]):
        def handler(input_data: Any) -> Dict[str, Any]:
            payload = input_data if isinstance(input_data, dict) else {}
            raw_path = payload.get("file_path")
            if not isinstance(raw_path, str) or not raw_path.strip():
                raise ValueError("write_pdf requires a non-empty 'file_path' input.")

            file_path = raw_path.strip()
            path, virtual_path = _resolve_user_file_path(payload, file_path, operation="write_pdf", write=True)
            if path.suffix.lower() != ".pdf":
                raise ValueError("write_pdf requires a .pdf file path.")

            from abstractruntime.documents import render_pdf_bytes

            title = payload.get("title")
            pdf_title = title.strip() if isinstance(title, str) and title.strip() else None
            # base_dir lets the renderer embed workspace-relative markdown
            # images (![alt](reports/figures/x.png)) INLINE. The report md
            # uses paths relative to the workspace ROOT, so base_dir is the
            # resolved PDF path with its virtual-path depth peeled off — i.e.
            # the workspace root that the resolver mapped file_path against.
            image_base = _workspace_root_for(path, virtual_path)
            pdf_bytes, metadata = render_pdf_bytes(
                payload.get("content"), title=pdf_title,
                branding=_resolve_report_branding(payload), base_dir=image_base,
            )

            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(pdf_bytes)

            return {
                **metadata,
                "file_path": virtual_path,
            }

        return handler

    def _create_write_docx_handler(_data: Dict[str, Any]):
        def handler(input_data: Any) -> Dict[str, Any]:
            payload = input_data if isinstance(input_data, dict) else {}
            raw_path = payload.get("file_path")
            if not isinstance(raw_path, str) or not raw_path.strip():
                raise ValueError("write_docx requires a non-empty 'file_path' input.")

            file_path = raw_path.strip()
            path, virtual_path = _resolve_user_file_path(payload, file_path, operation="write_docx", write=True)
            if path.suffix.lower() != ".docx":
                raise ValueError("write_docx requires a .docx file path.")

            from abstractruntime.documents import render_docx_bytes

            docx_image_base = _workspace_root_for(path, virtual_path)
            title = payload.get("title")
            docx_title = title.strip() if isinstance(title, str) and title.strip() else None
            docx_bytes, metadata = render_docx_bytes(
                payload.get("content"), title=docx_title,
                branding=_resolve_report_branding(payload), base_dir=docx_image_base,
            )

            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(docx_bytes)

            return {
                **metadata,
                "file_path": virtual_path,
            }

        return handler

    def _create_write_chart_handler(_data: Dict[str, Any]):
        """Render a STRUCTURED chart spec to a workspace PNG (+ .pdf sibling).

        Trust class: write_pdf — a fixed in-process renderer over pure data
        (no shell, no code authoring surface), so deterministic workflows
        render figures without a tool-approval prompt (operator ruling
        2026-07-20; the old path shelled matplotlib through execute_command
        and stalled every unattended run). Render-class failures return an
        ok:false envelope (never raise) so callers keep honest fallbacks;
        path violations still raise like every workspace writer.
        """

        def handler(input_data: Any) -> Dict[str, Any]:
            payload = input_data if isinstance(input_data, dict) else {}
            raw_path = payload.get("file_path")
            if not isinstance(raw_path, str) or not raw_path.strip():
                raise ValueError("write_chart requires a non-empty 'file_path' input.")

            file_path = raw_path.strip()
            path, virtual_path = _resolve_user_file_path(payload, file_path, operation="write_chart", write=True)
            if path.suffix.lower() != ".png":
                raise ValueError("write_chart requires a .png file path.")
            # The .pdf sibling derives from the RESOLVED png path (same dir,
            # same stem) — never from a second user-supplied path — so its
            # containment is exactly the png's. Re-assert the resolved parent
            # anyway: two files are written through one resolution.
            pdf_sibling = path.with_suffix(".pdf")
            if pdf_sibling.parent != path.parent:
                raise ValueError("write_chart internal path derivation failed")

            from abstractruntime.documents import render_chart

            result = render_chart(payload.get("spec"), path)
            virtual_pdf = None
            if result.pdf_path is not None:
                base_virtual = virtual_path[: -len(path.suffix)] if virtual_path.endswith(path.suffix) else virtual_path
                virtual_pdf = base_virtual + ".pdf"
            return {
                "ok": result.ok,
                "rendered": result.rendered,
                "file_path": virtual_path if result.rendered else None,
                "pdf_path": virtual_pdf,
                "error": result.error,
                "warnings": list(result.warnings),
            }

        return handler

    def _create_list_folder_files_handler(_data: Dict[str, Any]):
        from abstractcore.tools.abstractignore import AbstractIgnore
        from abstractruntime.utils.file_filters import file_matches_filters, guess_file_family
        from pathlib import Path
        import os

        def handler(input_data: Any) -> Dict[str, Any]:
            payload = input_data if isinstance(input_data, dict) else {}
            raw_path = payload.get("folder_path")
            if not isinstance(raw_path, str) or not raw_path.strip():
                raise ValueError("list_folder_files requires a non-empty 'folder_path' input.")

            folder_path = raw_path.strip()
            folder, virtual_folder = _resolve_user_file_path(payload, folder_path, operation="list_folder_files", write=False)
            if not folder.exists():
                raise FileNotFoundError(f"Folder not found: {folder_path}")
            if not folder.is_dir():
                raise ValueError(f"Not a folder: {folder_path}")

            recursive = bool(payload.get("recursive", False))
            include_directories = bool(payload.get("include_directories", False))
            family = str(payload.get("family") or "any").strip().lower() or "any"
            extensions = _parse_extensions(payload.get("extensions"))
            limit_raw = payload.get("limit", 500)
            try:
                limit = max(1, min(int(limit_raw), 5000))
            except Exception:
                limit = 500
            max_depth_raw = payload.get("max_depth", 0)
            try:
                max_depth = max(0, int(max_depth_raw))
            except Exception:
                max_depth = 0

            ignore = AbstractIgnore.for_path(folder)
            files: list[str] = []
            entries: list[Dict[str, Any]] = []
            truncated = False

            for dirpath, dirnames, filenames in os.walk(folder):
                current = Path(dirpath)
                rel_dir = current.relative_to(folder).as_posix() if current != folder else ""
                depth = 0 if not rel_dir else len([part for part in rel_dir.split("/") if part])

                kept_dirs: list[str] = []
                for dirname in dirnames:
                    candidate = current / dirname
                    if ignore is not None and ignore.is_ignored(candidate, is_dir=True):
                        continue
                    if max_depth > 0 and depth + 1 > max_depth:
                        continue
                    kept_dirs.append(dirname)
                    if include_directories:
                        rel_child = candidate.relative_to(folder).as_posix()
                        entries.append(
                            {
                                "path": _workspace_child_virtual_path(virtual_folder, rel_child),
                                "name": candidate.name,
                                "kind": "folder",
                                "family": "folder",
                            }
                        )
                        if len(entries) >= limit:
                            truncated = True
                            break
                dirnames[:] = kept_dirs if recursive else []
                if truncated:
                    break

                for filename in filenames:
                    candidate = current / filename
                    if ignore is not None and ignore.is_ignored(candidate, is_dir=False):
                        continue
                    if not file_matches_filters(candidate, family=family, extensions=extensions):
                        continue
                    rel_child = candidate.relative_to(folder).as_posix()
                    virtual_child = _workspace_child_virtual_path(virtual_folder, rel_child)
                    files.append(virtual_child)
                    entry: Dict[str, Any] = {
                        "path": virtual_child,
                        "name": candidate.name,
                        "kind": "file",
                        "family": guess_file_family(candidate),
                    }
                    try:
                        entry["size_bytes"] = int(candidate.stat().st_size)
                    except Exception:
                        pass
                    entries.append(entry)
                    if len(entries) >= limit:
                        truncated = True
                        break
                if truncated or not recursive:
                    break

            return {
                "files": files,
                "entries": entries,
                "count": len(files),
                "truncated": truncated,
                "folder_path": virtual_folder,
            }

        return handler

    def _create_import_workspace_file_handler(_data: Dict[str, Any]):
        import hashlib
        import mimetypes

        def handler(input_data: Any) -> Dict[str, Any]:
            payload = input_data if isinstance(input_data, dict) else {}
            store = _artifact_store_from_payload(payload)
            if store is None:
                raise ValueError("import_workspace_file requires a runtime artifact store.")
            raw_path = payload.get("file_path")
            if not isinstance(raw_path, str) or not raw_path.strip():
                raise ValueError("import_workspace_file requires a non-empty 'file_path' input.")
            path, virtual_path = _resolve_user_file_path(payload, raw_path.strip(), operation="import_workspace_file", write=False)
            if not path.exists():
                raise FileNotFoundError(f"File not found: {raw_path}")
            if not path.is_file():
                raise ValueError(f"Not a file: {raw_path}")
            content = path.read_bytes()
            filename = path.name
            content_type = str(payload.get("content_type") or "").strip().lower()
            if not content_type:
                guessed, _enc = mimetypes.guess_type(filename)
                content_type = str(guessed or "application/octet-stream")
            session_id = str(payload.get("_runtime_session_id") or "").strip()
            run_id = str(payload.get("_runtime_run_id") or "").strip() or None
            tags: Dict[str, str] = {
                "kind": "run_input",
                "target": "server",
                "source": "workspace",
                "path": virtual_path,
                "filename": filename,
                "modality": str(payload.get("modality") or ""),
                "sha256": hashlib.sha256(content).hexdigest(),
            }
            if session_id:
                tags["session_id"] = session_id
            meta = store.store(bytes(content), content_type=content_type, run_id=run_id, tags=tags)
            ref = _runtime_artifact_ref(meta)
            return {
                "artifact": ref,
                "artifact_ref": ref,
                "artifact_id": str(getattr(meta, "artifact_id", "") or ""),
                "content_type": str(getattr(meta, "content_type", "") or "") or content_type,
                "size_bytes": int(getattr(meta, "size_bytes", 0) or 0),
                "source_path": virtual_path,
            }

        return handler

    def _create_export_artifact_handler(_data: Dict[str, Any]):
        import hashlib

        def handler(input_data: Any) -> Dict[str, Any]:
            payload = input_data if isinstance(input_data, dict) else {}
            store = _artifact_store_from_payload(payload)
            if store is None:
                raise ValueError("export_artifact requires a runtime artifact store.")
            artifact_id = _artifact_id_from_value(payload.get("artifact"))
            if not artifact_id:
                raise ValueError("export_artifact requires an artifact input.")
            destination = payload.get("file_path")
            if not isinstance(destination, str) or not destination.strip():
                raise ValueError("export_artifact requires a non-empty 'file_path' input.")
            artifact = store.load(artifact_id)
            if artifact is None:
                raise FileNotFoundError(f"Artifact not found: {artifact_id}")
            path, virtual_path = _resolve_user_file_path(payload, destination.strip(), operation="export_artifact", write=True)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(bytes(artifact.content or b""))
            return {
                "artifact_id": artifact_id,
                "file_path": virtual_path,
                "bytes": len(artifact.content or b""),
                "sha256": hashlib.sha256(bytes(artifact.content or b"")).hexdigest(),
                "content_type": str(getattr(artifact.metadata, "content_type", "") or ""),
            }

        return handler

    def _create_read_artifact_handler(_data: Dict[str, Any]):
        import base64

        def handler(input_data: Any) -> Dict[str, Any]:
            from abstractruntime.utils.file_filters import guess_file_family

            payload = input_data if isinstance(input_data, dict) else {}
            store = _artifact_store_from_payload(payload)
            if store is None:
                raise ValueError("read_artifact requires a runtime artifact store.")
            artifact_id = _artifact_id_from_value(payload.get("artifact"))
            if not artifact_id:
                raise ValueError("read_artifact requires an artifact input.")
            artifact = store.load(artifact_id)
            if artifact is None:
                raise FileNotFoundError(f"Artifact not found: {artifact_id}")

            meta = artifact.metadata
            tags = dict(getattr(meta, "tags", None) or {})
            filename = str(tags.get("filename") or "").strip()
            source_path = str(tags.get("path") or tags.get("source_path") or "").strip()
            content_type = str(getattr(meta, "content_type", "") or "").strip().lower()
            content_family = guess_file_family(filename or source_path or artifact_id)
            warnings: list[str] = []
            truncated = False
            text_value = ""
            json_value: Any = None
            base64_value = ""
            content_value: Any = None
            is_binary = False
            raw = bytes(artifact.content or b"")

            max_text_bytes = 262144
            max_binary_bytes = 131072
            if content_type == "application/json" or content_family == "json":
                try:
                    text_candidate = raw.decode("utf-8")
                    json_value = json.loads(text_candidate)
                    text_value = text_candidate
                    content_value = json_value
                except Exception as exc:
                    warnings.append(f"JSON projection failed: {exc}")
            if content_value is None and (content_type.startswith("text/") or content_family in {"text", "code"}):
                try:
                    text_value = raw.decode("utf-8")
                    content_value = text_value
                except Exception as exc:
                    warnings.append(f"UTF-8 text projection failed: {exc}")
                    is_binary = True
            if content_value is None and not is_binary:
                try:
                    text_value = raw.decode("utf-8")
                    if len(raw) <= max_text_bytes:
                        content_value = text_value
                    else:
                        content_value = text_value[:max_text_bytes]
                        truncated = True
                        warnings.append("#TRUNCATION: text projection truncated to 262144 bytes.")
                except Exception:
                    is_binary = True
            if is_binary or content_value is None:
                is_binary = True
                if len(raw) > max_binary_bytes:
                    base64_value = base64.b64encode(raw[:max_binary_bytes]).decode("ascii")
                    truncated = True
                    warnings.append("#TRUNCATION: binary projection truncated to 131072 bytes before base64 encoding.")
                else:
                    base64_value = base64.b64encode(raw).decode("ascii")
                content_value = {"encoding": "base64", "data": base64_value}

            ref = _runtime_artifact_ref(meta)
            return {
                "artifact": ref,
                "artifact_ref": ref,
                "artifact_id": artifact_id,
                "content_type": content_type or "application/octet-stream",
                "content_family": content_family,
                "size_bytes": int(getattr(meta, "size_bytes", len(raw)) or len(raw)),
                "filename": filename,
                "source_path": source_path,
                "content": content_value,
                "text": text_value,
                "json": json_value,
                "binary_base64": base64_value,
                "is_binary": is_binary,
                "warnings": warnings,
                "truncated": truncated,
            }

        return handler

    def _create_concat_handler(data: Dict[str, Any]):
        config = data.get("concatConfig", {}) if isinstance(data, dict) else {}
        separator = " "
        if isinstance(config, dict):
            sep_raw = config.get("separator")
            if isinstance(sep_raw, str):
                separator = sep_raw
        separator = _decode_separator(separator)

        pin_order: list[str] = []
        pins = data.get("inputs") if isinstance(data, dict) else None
        if isinstance(pins, list):
            for p in pins:
                if not isinstance(p, dict):
                    continue
                if p.get("type") == "execution":
                    continue
                pid = p.get("id")
                if isinstance(pid, str) and pid:
                    pin_order.append(pid)

        if not pin_order:
            # Backward-compat: programmatic/test-created VisualNodes may omit template pins.
            # In that case, infer a stable pin order from the provided input keys at runtime
            # (prefer a..z single-letter pins), so `a`, `b`, ... behave as expected.
            pin_order = []

        def handler(input_data: Any) -> str:
            if not isinstance(input_data, dict):
                return str(input_data or "")

            parts: list[str] = []
            if pin_order:
                order = pin_order
            else:
                # Stable inference for missing pin metadata.
                keys = [k for k in input_data.keys() if isinstance(k, str)]
                letter = sorted([k for k in keys if len(k) == 1 and "a" <= k <= "z"])
                other = sorted([k for k in keys if k not in set(letter)])
                order = letter + other

            for pid in order:
                if pid in input_data:
                    v = input_data.get(pid)
                    parts.append("" if v is None else str(v))
            return separator.join(parts)

        return handler

    def _create_make_array_handler(data: Dict[str, Any]):
        """Build an array from 1+ inputs in pin order.

        Design:
        - We treat missing/unset pins as absent (skip None) to avoid surprising `null`
          elements when a pin is present but unconnected.
        - We do NOT flatten arrays/tuples; if you want flattening/concatenation,
          use `array_concat`.
        """
        pin_order: list[str] = []
        pins = data.get("inputs") if isinstance(data, dict) else None
        if isinstance(pins, list):
            for p in pins:
                if not isinstance(p, dict):
                    continue
                if p.get("type") == "execution":
                    continue
                pid = p.get("id")
                if isinstance(pid, str) and pid:
                    pin_order.append(pid)

        if not pin_order:
            pin_order = ["a", "b"]

        def handler(input_data: Any) -> list[Any]:
            if not isinstance(input_data, dict):
                if input_data is None:
                    return []
                if isinstance(input_data, list):
                    return list(input_data)
                if isinstance(input_data, tuple):
                    return list(input_data)
                return [input_data]

            out: list[Any] = []
            for pid in pin_order:
                if pid not in input_data:
                    continue
                v = input_data.get(pid)
                if v is None:
                    continue
                out.append(v)
            return out

        return handler

    def _create_array_concat_handler(data: Dict[str, Any]):
        pin_order: list[str] = []
        pins = data.get("inputs") if isinstance(data, dict) else None
        if isinstance(pins, list):
            for p in pins:
                if not isinstance(p, dict):
                    continue
                if p.get("type") == "execution":
                    continue
                pid = p.get("id")
                if isinstance(pid, str) and pid:
                    pin_order.append(pid)

        if not pin_order:
            pin_order = ["a", "b"]

        def handler(input_data: Any) -> list[Any]:
            if not isinstance(input_data, dict):
                if input_data is None:
                    return []
                if isinstance(input_data, list):
                    return list(input_data)
                if isinstance(input_data, tuple):
                    return list(input_data)
                return [input_data]

            out: list[Any] = []
            for pid in pin_order:
                if pid not in input_data:
                    continue
                v = input_data.get(pid)
                if v is None:
                    continue
                if isinstance(v, list):
                    out.extend(v)
                    continue
                if isinstance(v, tuple):
                    out.extend(list(v))
                    continue
                out.append(v)
            return out

        return handler

    def _create_tool_parameters_handler(data: Dict[str, Any]):
        cfg = data.get("toolParametersConfig", {}) if isinstance(data, dict) else {}
        tool_name = ""
        if isinstance(cfg, dict):
            raw = cfg.get("tool") or cfg.get("name")
            if isinstance(raw, str):
                tool_name = raw.strip()

        param_ids: list[str] = []
        pins = data.get("inputs") if isinstance(data, dict) else None
        if isinstance(pins, list):
            for p in pins:
                if not isinstance(p, dict):
                    continue
                if p.get("type") == "execution":
                    continue
                pid = p.get("id")
                if isinstance(pid, str) and pid.strip():
                    param_ids.append(pid.strip())

        def handler(input_data: Any) -> Dict[str, Any]:
            payload = input_data if isinstance(input_data, dict) else {}

            args: Dict[str, Any] = {}
            out: Dict[str, Any] = {}

            for pid in param_ids:
                value = payload.get(pid) if isinstance(payload, dict) else None
                out[pid] = value
                if value is not None:
                    args[pid] = value

            out["tool_call"] = {"name": tool_name, "arguments": args}
            return out

        return handler

    def _create_break_object_handler(data: Dict[str, Any]):
        config = data.get("breakConfig", {}) if isinstance(data, dict) else {}
        selected = config.get("selectedPaths", []) if isinstance(config, dict) else []
        selected_paths = [p.strip() for p in selected if isinstance(p, str) and p.strip()]

        def _get_path(value: Any, path: str) -> Any:
            current = value
            for part in path.split("."):
                if current is None:
                    return None
                if isinstance(current, dict):
                    current = current.get(part)
                    continue
                if isinstance(current, list) and part.isdigit():
                    idx = int(part)
                    if idx < 0 or idx >= len(current):
                        return None
                    current = current[idx]
                    continue
                return None
            return current

        def handler(input_data):
            src_obj = None
            if isinstance(input_data, dict):
                src_obj = input_data.get("object")

            # Best-effort: tolerate JSON-ish strings (common when breaking LLM outputs).
            if isinstance(src_obj, str) and src_obj.strip():
                try:
                    parser = get_builtin_handler("parse_json")
                    if parser is not None:
                        src_obj = parser({"text": src_obj, "wrap_scalar": True})
                except Exception:
                    pass

            out: Dict[str, Any] = {}
            for path in selected_paths:
                out[path] = _get_path(src_obj, path)
            return out

        return handler

    def _get_by_path(value: Any, path: str) -> Any:
        """Best-effort dotted-path lookup supporting dicts and numeric list indices."""
        current = value
        for part in path.split("."):
            if current is None:
                return None
            if isinstance(current, dict):
                current = current.get(part)
                continue
            if isinstance(current, list) and part.isdigit():
                idx = int(part)
                if idx < 0 or idx >= len(current):
                    return None
                current = current[idx]
                continue
            return None
        return current

    def _get_by_path_with_found(value: Any, path: str) -> tuple[bool, Any]:
        """Best-effort dotted-path lookup that distinguishes missing from explicit None."""
        current = value
        for part in path.split("."):
            if current is None:
                return False, None
            if isinstance(current, dict):
                if part not in current:
                    return False, None
                current = current.get(part)
                continue
            if isinstance(current, list) and part.isdigit():
                idx = int(part)
                if idx < 0 or idx >= len(current):
                    return False, None
                current = current[idx]
                continue
            return False, None
        return True, current

    def _create_get_var_handler(_data: Dict[str, Any]):
        # Pure node: reads from the run vars, which it is handed (`_reads_run_vars`).
        # Mark as volatile so it is recomputed whenever requested (avoids stale cached reads).
        @_reads_run_vars
        def handler(input_data: Any, run_vars: Any) -> Dict[str, Any]:
            payload = input_data if isinstance(input_data, dict) else {}
            raw_name = payload.get("name")
            name = (raw_name if isinstance(raw_name, str) else str(raw_name or "")).strip()
            default = _clone_default(payload.get("default")) if "default" in payload else None
            if not isinstance(run_vars, dict) or not name:
                return {"value": default}
            found, value = _get_by_path_with_found(run_vars, name)
            return {"value": value if found else default}

        return handler

    def _create_get_vars_handler(data: Dict[str, Any]):
        # Pure node (Get Variables): one output per variable, its pin id the variable name (dotted
        # paths allowed); a variable not set yet reads as null. Reads the live run vars each time.
        pins = data.get("outputs") if isinstance(data, dict) else None
        names = [
            str(p.get("id"))
            for p in (pins if isinstance(pins, list) else [])
            if isinstance(p, dict) and p.get("type") != "execution" and isinstance(p.get("id"), str) and p.get("id")
        ]

        @_reads_run_vars
        def handler(_input_data: Any, run_vars: Any) -> Dict[str, Any]:
            out: Dict[str, Any] = {}
            for name in names:
                found, value = _get_by_path_with_found(run_vars, name) if isinstance(run_vars, dict) else (False, None)
                out[name] = value if found else None
            return out

        return handler

    def _create_get_context_handler(_data: Dict[str, Any]):
        # Pure node: reads from the run vars, which it is handed (`_reads_run_vars`).
        # Mark as volatile so it is recomputed whenever requested (avoids stale cached reads).
        @_reads_run_vars
        def handler(_input_data: Any, run_vars: Any) -> Dict[str, Any]:
            del _input_data
            if not isinstance(run_vars, dict):
                return {"context": {}, "task": "", "messages": []}

            ctx = run_vars.get("context")
            ctx_dict = ctx if isinstance(ctx, dict) else {}

            task = ctx_dict.get("task")
            task_str = task if isinstance(task, str) else str(task or "")

            msgs = ctx_dict.get("messages")
            if isinstance(msgs, list):
                messages = msgs
            elif isinstance(msgs, tuple):
                messages = list(msgs)
            elif msgs is None:
                messages = []
            else:
                messages = [msgs]

            return {"context": ctx_dict, "task": task_str, "messages": messages}

        return handler

    def _create_bool_var_handler(data: Dict[str, Any]):
        """Pure node: reads a workflow-level boolean variable from run.vars with a default.

        Config is stored in the visual node's `literalValue` as either:
        - a string: variable name
        - an object: { "name": "...", "default": true|false }
        """
        raw_cfg = data.get("literalValue")
        name_cfg = ""
        default_cfg = False
        if isinstance(raw_cfg, str):
            name_cfg = raw_cfg.strip()
        elif isinstance(raw_cfg, dict):
            n = raw_cfg.get("name")
            if isinstance(n, str):
                name_cfg = n.strip()
            d = raw_cfg.get("default")
            if isinstance(d, bool):
                default_cfg = d

        @_reads_run_vars
        def handler(input_data: Any, run_vars: Any) -> Dict[str, Any]:
            del input_data
            if not isinstance(run_vars, dict) or not name_cfg:
                return {"name": name_cfg, "value": bool(default_cfg)}

            raw = _get_by_path(run_vars, name_cfg)
            if isinstance(raw, bool):
                return {"name": name_cfg, "value": raw}
            return {"name": name_cfg, "value": bool(default_cfg)}

        return handler

    def _create_var_decl_handler(data: Dict[str, Any]):
        """Pure node: typed workflow variable declaration (name + type + default).

        Config is stored in `literalValue`:
          { "name": "...", "type": "boolean|number|string|object|array|any", "default": ... }

        Runtime semantics:
        - Read `run.vars[name]` (handed to the node function), and return it if it matches the declared type.
        - Otherwise fall back to the declared default.
        """
        raw_cfg = data.get("literalValue")
        name_cfg = ""
        type_cfg = "any"
        default_cfg: Any = None
        if isinstance(raw_cfg, dict):
            n = raw_cfg.get("name")
            if isinstance(n, str):
                name_cfg = n.strip()
            t = raw_cfg.get("type")
            if isinstance(t, str) and t.strip():
                type_cfg = t.strip()
            default_cfg = raw_cfg.get("default")

        allowed_types = {"boolean", "number", "string", "object", "array", "any"}
        if type_cfg not in allowed_types:
            type_cfg = "any"

        def _matches(v: Any) -> bool:
            if type_cfg == "any":
                return True
            if type_cfg == "boolean":
                return isinstance(v, bool)
            if type_cfg == "number":
                return isinstance(v, (int, float)) and not isinstance(v, bool)
            if type_cfg == "string":
                return isinstance(v, str)
            if type_cfg == "array":
                return isinstance(v, list)
            if type_cfg == "object":
                return isinstance(v, dict)
            return True

        def _default_for_type() -> Any:
            if type_cfg == "boolean":
                return False
            if type_cfg == "number":
                return 0
            if type_cfg == "string":
                return ""
            if type_cfg == "array":
                return []
            if type_cfg == "object":
                return {}
            return None

        @_reads_run_vars
        def handler(input_data: Any, run_vars: Any) -> Dict[str, Any]:
            del input_data
            if not isinstance(run_vars, dict) or not name_cfg:
                v = _clone_default(default_cfg) if _matches(default_cfg) else _default_for_type()
                return {"name": name_cfg, "value": v}

            raw = _get_by_path(run_vars, name_cfg)
            if _matches(raw):
                return {"name": name_cfg, "value": raw}

            v = _clone_default(default_cfg) if _matches(default_cfg) else _default_for_type()
            return {"name": name_cfg, "value": v}

        return handler

    def _create_set_var_handler(_data: Dict[str, Any]):
        # Execution node: does not mutate run.vars here (handled by compiler adapter).
        # This handler exists to participate in data-edge resolution and expose outputs.
        #
        # Important UX contract:
        # - In the visual editor, primitive pins (boolean/number/string) show default UI controls
        #   even when the user hasn't explicitly edited them.
        # - If we treat "missing" as None here, `Set Variable` would write None and this can
        #   cause typed `Variable` (`var_decl`) to fall back to its default (e.g. staying True).
        # - Therefore we default missing primitive values to their natural defaults.
        pins = _data.get("inputs") if isinstance(_data, dict) else None
        value_pin_type: Optional[str] = None
        if isinstance(pins, list):
            for p in pins:
                if not isinstance(p, dict):
                    continue
                if p.get("id") != "value":
                    continue
                t = p.get("type")
                if isinstance(t, str) and t:
                    value_pin_type = t
                break

        def handler(input_data: Any) -> Dict[str, Any]:
            payload = input_data if isinstance(input_data, dict) else {}
            value_specified = isinstance(payload, dict) and "value" in payload
            value = payload.get("value")

            if not value_specified:
                if value_pin_type == "boolean":
                    value = False
                elif value_pin_type == "number":
                    value = 0
                elif value_pin_type == "string":
                    value = ""

            return {"name": payload.get("name"), "value": value}

        return handler

    def _wrap_builtin(handler, data: Dict[str, Any]):
        literal_value = data.get("literalValue")
        # Preserve pin order for builtins that need deterministic input selection (e.g. coalesce).
        pin_order: list[str] = []
        pins = data.get("inputs") if isinstance(data, dict) else None
        if isinstance(pins, list):
            for p in pins:
                if not isinstance(p, dict):
                    continue
                if p.get("type") == "execution":
                    continue
                pid = p.get("id")
                if isinstance(pid, str) and pid:
                    pin_order.append(pid)

        def wrapped(input_data):
            if isinstance(input_data, dict):
                inputs = input_data.copy()
            else:
                inputs = {"value": input_data, "a": input_data, "text": input_data}

            if literal_value is not None:
                # The node's configured value belongs to the compiled workflow: a run gets a copy.
                inputs["_literalValue"] = _clone_default(literal_value)
            if pin_order:
                inputs["_pin_order"] = list(pin_order)

            return handler(inputs)

        return wrapped

    def _create_agent_input_handler(data: Dict[str, Any]):
        cfg = data.get("agentConfig", {}) if isinstance(data, dict) else {}
        cfg = cfg if isinstance(cfg, dict) else {}

        def _normalize_response_schema(raw: Any) -> Optional[Dict[str, Any]]:
            """Normalize a structured-output schema input into a JSON Schema dict.

            Supported inputs (best-effort):
            - JSON Schema dict: {"type":"object","properties":{...}, ...}
            - LMStudio/OpenAI-style wrapper: {"type":"json_schema","json_schema": {"schema": {...}}}
            """
            if raw is None:
                return None

            schema: Optional[Dict[str, Any]] = None
            if isinstance(raw, dict):
                if raw.get("type") == "json_schema" and isinstance(raw.get("json_schema"), dict):
                    inner = raw.get("json_schema")
                    if isinstance(inner, dict) and isinstance(inner.get("schema"), dict):
                        schema = dict(inner.get("schema") or {})
                else:
                    schema = dict(raw)

            if not isinstance(schema, dict) or not schema:
                return None

            # Resolve stable schema refs (no silent fallback).
            ref = schema.get("$ref")
            if isinstance(ref, str) and ref.strip().startswith("abstractsemantics:"):
                try:
                    from abstractsemantics import resolve_schema_ref  # type: ignore
                except Exception as e:
                    import sys

                    raise RuntimeError(
                        "Structured-output schema ref requires `abstractsemantics` to be installed in the same "
                        f"Python environment as the runtime/gateway (cannot resolve $ref={ref!r}). "
                        f"Current python: {sys.executable}. Install with: `pip install abstractsemantics`."
                    ) from e
                resolved = resolve_schema_ref(schema)
                if isinstance(resolved, dict) and resolved:
                    return resolved
                raise RuntimeError(f"Unknown structured-output schema ref: {ref}")

            return schema

        def _normalize_tool_names(raw: Any) -> list[str]:
            if raw is None:
                return []
            items: list[Any]
            if isinstance(raw, list):
                items = raw
            elif isinstance(raw, tuple):
                items = list(raw)
            else:
                items = [raw]
            out: list[str] = []
            for t in items:
                if isinstance(t, str) and t.strip():
                    out.append(t.strip())
            # preserve order, remove duplicates
            seen: set[str] = set()
            uniq: list[str] = []
            for t in out:
                if t in seen:
                    continue
                seen.add(t)
                uniq.append(t)
            return uniq

        def handler(input_data):
            task = ""
            if isinstance(input_data, dict):
                raw_task = input_data.get("prompt")
                task = "" if raw_task is None else str(raw_task)
            else:
                task = str(input_data)

            context_raw = input_data.get("context", {}) if isinstance(input_data, dict) else {}
            context = context_raw if isinstance(context_raw, dict) else {}
            provider = input_data.get("provider") if isinstance(input_data, dict) else None
            model = input_data.get("model") if isinstance(input_data, dict) else None

            system_raw = input_data.get("system") if isinstance(input_data, dict) else ""
            system = system_raw if isinstance(system_raw, str) else str(system_raw or "")

            tools_specified = isinstance(input_data, dict) and "tools" in input_data
            tools_raw = input_data.get("tools") if isinstance(input_data, dict) else None
            tools = _normalize_tool_names(tools_raw) if tools_specified else []
            if not tools_specified:
                tools = _normalize_tool_names(cfg.get("tools"))

            out: Dict[str, Any] = {
                "task": task,
                "context": context,
                "provider": provider if isinstance(provider, str) else None,
                "model": model if isinstance(model, str) else None,
                "system": system,
                "tools": tools,
            }

            # Optional pin overrides (passed through for compiler/runtime consumption).
            if isinstance(input_data, dict) and "max_iterations" in input_data:
                out["max_iterations"] = input_data.get("max_iterations")
            if isinstance(input_data, dict) and (
                "max_in_tokens" in input_data or "max_input_tokens" in input_data or "maxInputTokens" in input_data
            ):
                if "max_in_tokens" in input_data:
                    out["max_input_tokens"] = input_data.get("max_in_tokens")
                elif "max_input_tokens" in input_data:
                    out["max_input_tokens"] = input_data.get("max_input_tokens")
                else:
                    out["max_input_tokens"] = input_data.get("maxInputTokens")
            if isinstance(input_data, dict) and (
                "max_out_tokens" in input_data or "max_output_tokens" in input_data or "maxOutputTokens" in input_data
            ):
                if "max_out_tokens" in input_data:
                    out["max_output_tokens"] = input_data.get("max_out_tokens")
                elif "max_output_tokens" in input_data:
                    out["max_output_tokens"] = input_data.get("max_output_tokens")
                else:
                    out["max_output_tokens"] = input_data.get("maxOutputTokens")
            if isinstance(input_data, dict) and "temperature" in input_data:
                out["temperature"] = input_data.get("temperature")
            if isinstance(input_data, dict) and "seed" in input_data:
                out["seed"] = input_data.get("seed")
            for control in ("thinking", "speculation"):
                if isinstance(input_data, dict) and control in input_data:
                    out[control] = deepcopy(input_data[control])
            if isinstance(input_data, dict) and "prompt_cache_binding" in input_data:
                binding = input_data.get("prompt_cache_binding")
                if isinstance(binding, dict) and binding:
                    out["prompt_cache_binding"] = dict(binding)
                elif isinstance(binding, str) and binding.strip():
                    out["prompt_cache_binding"] = binding.strip()

            if isinstance(input_data, dict) and ("resp_schema" in input_data or "response_schema" in input_data):
                schema = _normalize_response_schema(
                    input_data.get("resp_schema")
                    if "resp_schema" in input_data
                    else input_data.get("response_schema")
                )
                if isinstance(schema, dict) and schema:
                    out["response_schema"] = schema

            include_context_specified = isinstance(input_data, dict) and (
                "include_context" in input_data or "use_context" in input_data
            )
            if include_context_specified:
                raw_inc = (
                    input_data.get("include_context")
                    if isinstance(input_data, dict) and "include_context" in input_data
                    else input_data.get("use_context") if isinstance(input_data, dict) else None
                )
                out["include_context"] = _coerce_bool(raw_inc)

            # Memory-source access pins (467): pass through for compiler/runtime pre-call scheduling.
            if isinstance(input_data, dict):
                # v0: memory object pin (preferred). Expand into legacy per-pin keys so
                # the compiler/runtime logic remains backward compatible.
                mem_obj = input_data.get("memory")
                if isinstance(mem_obj, dict):
                    for bool_key in (
                        "use_session_attachments",
                        "use_span_memory",
                        "use_semantic_search",
                        "use_kg_memory",
                    ):
                        if bool_key in input_data:
                            continue
                        if bool_key in mem_obj and mem_obj.get(bool_key) is not None:
                            out[bool_key] = _coerce_bool(mem_obj.get(bool_key))

                    for raw_key in (
                        "memory_query",
                        "memory_scope",
                        "recall_level",
                        "max_span_messages",
                        "kg_max_input_tokens",
                        "kg_limit",
                        "kg_min_score",
                    ):
                        if raw_key in input_data:
                            continue
                        if raw_key in mem_obj and mem_obj.get(raw_key) is not None:
                            out[raw_key] = mem_obj.get(raw_key)

                for bool_key in (
                    "use_session_attachments",
                    "use_span_memory",
                    "use_semantic_search",
                    "use_kg_memory",
                ):
                    if bool_key in input_data:
                        out[bool_key] = _coerce_bool(input_data.get(bool_key))

                for raw_key in (
                    "memory_query",
                    "memory_scope",
                    "recall_level",
                    "max_span_messages",
                    "kg_max_input_tokens",
                    "kg_limit",
                    "kg_min_score",
                ):
                    if raw_key in input_data:
                        out[raw_key] = input_data.get(raw_key)

            return out

        return handler

    def _create_subflow_effect_builder(data: Dict[str, Any]):
        input_pin_ids: list[str] = []
        pins = data.get("inputs") if isinstance(data, dict) else None
        if isinstance(pins, list):
            for p in pins:
                if not isinstance(p, dict):
                    continue
                if p.get("type") == "execution":
                    continue
                pid = p.get("id")
                if isinstance(pid, str) and pid:
                    # Control pin (not forwarded into child vars).
                    if pid in {"inherit_context", "inheritContext"}:
                        continue
                    input_pin_ids.append(pid)

        inherit_cfg = None
        if isinstance(data, dict):
            cfg = data.get("effectConfig")
            if isinstance(cfg, dict):
                inherit_cfg = cfg.get("inherit_context")
                if inherit_cfg is None:
                    inherit_cfg = cfg.get("inheritContext")
        inherit_context_default = bool(inherit_cfg) if inherit_cfg is not None else False

        def handler(input_data):
            subflow_id = (
                data.get("subflowId")
                or data.get("flowId")  # legacy
                or data.get("workflowId")
                or data.get("workflow_id")
            )

            sub_vars_dict: Dict[str, Any] = {}
            if isinstance(input_data, dict):
                base: Dict[str, Any] = {}
                if isinstance(input_data.get("vars"), dict):
                    base.update(dict(input_data["vars"]))
                elif isinstance(input_data.get("input"), dict):
                    base.update(dict(input_data["input"]))

                if input_pin_ids:
                    for pid in input_pin_ids:
                        if pid in ("vars", "input") and isinstance(input_data.get(pid), dict):
                            continue
                        if pid in input_data:
                            base[pid] = input_data.get(pid)
                    sub_vars_dict = base
                else:
                    if base:
                        sub_vars_dict = base
                    else:
                        sub_vars_dict = dict(input_data)
            else:
                if input_pin_ids and len(input_pin_ids) == 1:
                    sub_vars_dict = {input_pin_ids[0]: input_data}
                else:
                    sub_vars_dict = {"input": input_data}

            # Never forward control pins into the child run vars.
            sub_vars_dict.pop("inherit_context", None)
            sub_vars_dict.pop("inheritContext", None)
            sub_vars_dict.pop("child_session_id", None)
            sub_vars_dict.pop("childSessionId", None)
            sub_vars_dict.pop("session_id", None)
            sub_vars_dict.pop("sessionId", None)

            inherit_context_specified = isinstance(input_data, dict) and (
                "inherit_context" in input_data or "inheritContext" in input_data
            )
            if inherit_context_specified:
                raw_inherit = (
                    input_data.get("inherit_context")
                    if isinstance(input_data, dict) and "inherit_context" in input_data
                    else input_data.get("inheritContext") if isinstance(input_data, dict) else None
                )
                inherit_context_value = _coerce_bool(raw_inherit)
            else:
                inherit_context_value = inherit_context_default

            pending: Dict[str, Any] = {
                "output": None,
                "_pending_effect": (
                    {
                        "type": "start_subworkflow",
                        "workflow_id": subflow_id,
                        "vars": sub_vars_dict,
                        # Start subworkflows in async+wait mode so hosts (notably AbstractFlow Web)
                        # can tick child runs incrementally and stream their node_start/node_complete
                        # events for better observability (nested/recursive subflows).
                        #
                        # Non-interactive hosts (tests/CLI) still complete synchronously because
                        # FlowRunner.run() auto-drives WAITING(SUBWORKFLOW) children and resumes
                        # parents until completion.
                        "async": True,
                        "wait": True,
                        **({"inherit_context": True} if inherit_context_value else {}),
                    }
                ),
            }

            # Optional: allow overriding the child session_id (useful for scheduling runs where
            # each execution should be isolated from others). This is a control field and is
            # not forwarded into the child vars.
            if isinstance(input_data, dict):
                raw_sid = None
                for k in ("child_session_id", "childSessionId", "session_id", "sessionId"):
                    if k in input_data:
                        raw_sid = input_data.get(k)
                        break
                if isinstance(raw_sid, str) and raw_sid.strip():
                    # Keep the key name stable for the runtime handler.
                    eff = pending.get("_pending_effect")
                    if isinstance(eff, dict):
                        eff["session_id"] = raw_sid.strip()
                        pending["_pending_effect"] = eff

            return pending

        return handler

    def _create_event_handler(event_type: str, data: Dict[str, Any]):
        # Event nodes are special: they bridge external inputs / runtime vars into the graph.
        #
        # Critical constraint: RunState.vars must remain JSON-serializable for durable execution.
        # The runtime persists per-node outputs in `vars["_temp"]["node_outputs"]`. If an event node
        # returns the full `run.vars` dict (which contains `_temp`), we create a self-referential
        # cycle: `_temp -> node_outputs -> <start_output>['_temp'] -> _temp`, which explodes during
        # persistence (e.g. JsonFileRunStore uses dataclasses.asdict()).
        #
        # Therefore, `on_flow_start` must *not* leak internal namespaces like `_temp` into outputs.
        start_pin_ids: list[str] = []
        pins = data.get("outputs") if isinstance(data, dict) else None
        if isinstance(pins, list):
            for p in pins:
                if not isinstance(p, dict):
                    continue
                if p.get("type") == "execution":
                    continue
                pid = p.get("id")
                if isinstance(pid, str) and pid:
                    start_pin_ids.append(pid)

        def handler(input_data):
            if event_type == "on_flow_start":
                # Prefer explicit pins: the visual editor treats non-exec output pins as
                # "Flow Start Parameters" (initial vars). Only expose those by default.
                if isinstance(input_data, dict):
                    defaults_raw = data.get("pinDefaults") if isinstance(data, dict) else None
                    defaults = defaults_raw if isinstance(defaults_raw, dict) else {}
                    if start_pin_ids:
                        out: Dict[str, Any] = {}
                        for pid in start_pin_ids:
                            # The iteration budget, ONE order (review 2026-11-09 finding 2):
                            # a DECLARED `_limits.max_iterations` (the person's request, the
                            # host's stored default) > a flat value the run was given > this
                            # pin's own default (the workflow's value) > nothing (the Agent
                            # node then uses its own value, else the seeded default).
                            if pid == "max_iterations":
                                _declared = declared_max_iterations(input_data.get("_limits"))
                                if _declared is not None:
                                    out[pid] = _declared
                                    input_data[pid] = _declared
                                    continue
                            if pid in input_data:
                                out[pid] = input_data.get(pid)
                                continue
                            if isinstance(pid, str) and pid in defaults:
                                dv = defaults.get(pid)
                                out[pid] = _clone_default(dv)
                                # Also seed run.vars for downstream Get Variable / debugging.
                                if not pid.startswith("_") and pid not in input_data:
                                    input_data[pid] = _clone_default(dv)
                                continue
                            out[pid] = None
                        return out
                    # Backward-compat: older/test-created flows may omit pin metadata.
                    # In that case, expose non-internal keys only (avoid `_temp`, `_limits`, ...).
                    out2 = {k: v for k, v in input_data.items() if isinstance(k, str) and not k.startswith("_")}
                    # If pinDefaults exist, apply them for missing non-internal keys.
                    for k, dv in defaults.items():
                        if not isinstance(k, str) or not k or k.startswith("_"):
                            continue
                        if k in out2 or k in input_data:
                            continue
                        out2[k] = _clone_default(dv)
                        input_data[k] = _clone_default(dv)
                    return out2

                # Non-dict input: if there is a single declared pin, map into it; otherwise
                # keep a generic `input` key.
                if start_pin_ids and len(start_pin_ids) == 1:
                    return {start_pin_ids[0]: input_data}
                return {"input": input_data}
            if event_type == "on_user_request":
                message = input_data.get("message", "") if isinstance(input_data, dict) else str(input_data)
                context = input_data.get("context", {}) if isinstance(input_data, dict) else {}
                return {"message": message, "context": context}
            if event_type == "on_agent_message":
                sender = input_data.get("sender", "unknown") if isinstance(input_data, dict) else "unknown"
                message = input_data.get("message", "") if isinstance(input_data, dict) else str(input_data)
                channel = data.get("eventConfig", {}).get("channel", "")
                return {"sender": sender, "message": message, "channel": channel}
            return input_data

        return handler

    def _create_flow_end_handler(data: Dict[str, Any]):
        pin_ids: list[str] = []
        pins = data.get("inputs") if isinstance(data, dict) else None
        if isinstance(pins, list):
            for p in pins:
                if not isinstance(p, dict):
                    continue
                if p.get("type") == "execution":
                    continue
                pid = p.get("id")
                if isinstance(pid, str) and pid:
                    pin_ids.append(pid)

        def handler(input_data: Any):
            if not pin_ids:
                if isinstance(input_data, dict):
                    return dict(input_data)
                return input_data

            if not isinstance(input_data, dict):
                if len(pin_ids) == 1:
                    return {pin_ids[0]: input_data}
                return {"response": input_data}

            return {pid: input_data.get(pid) for pid in pin_ids}

        return handler

    def _create_expression_handler(expression: str):
        def handler(input_data):
            namespace = {"x": input_data, "input": input_data}
            if isinstance(input_data, dict):
                namespace.update(input_data)
            try:
                return eval(expression, {"__builtins__": {}}, namespace)
            except Exception as e:
                return {"error": str(e)}

        return handler

    def _create_string_template_handler(data: Dict[str, Any]):
        # Pure node: the String Template builtin, plus the current run variables so a placeholder
        # with no input pin of its name reads the run variable (the editor's variable chips).
        render = _wrap_builtin(get_builtin_handler("string_template"), data)

        @_reads_run_vars
        def handler(input_data: Any, run_vars: Any) -> Any:
            payload = dict(input_data) if isinstance(input_data, dict) else {}
            if isinstance(run_vars, dict):
                payload["_run_vars"] = run_vars
            return render(payload)

        return handler

    def _create_loop_limit_handler(node_key: str):
        # Lets execution through `again` at most `max` times, then once through `limit_reached`
        # (and starts counting again). The count lives in run vars (`_temp.loop_limits.<node>`),
        # so it survives pause/resume. It belongs to the current iteration of the enclosing
        # ForEach / For / While (each new item, and each new entry of that loop, starts at 0);
        # with no enclosing loop, to the run.
        if not node_key:
            raise ValueError("Loop Limit needs its node id to keep its count")
        progress_key = {"loop": "idx", "for": "index", "while": "iters"}

        def _scope(run_vars: Dict[str, Any]) -> str:
            from ..adapters.control_adapter import _ensure_control

            _ctrl, stack, frames = _ensure_control(run_vars)
            parts: list[str] = []
            for loop_id in stack:
                frame = frames.get(loop_id) if isinstance(loop_id, str) else None
                if not isinstance(frame, dict) or frame.get("kind") not in progress_key:
                    continue
                # A frame is a new dict for each entry of its loop: tag it once to tell entries apart.
                entry = frame.get("limit_scope")
                if not isinstance(entry, str):
                    import uuid

                    entry = uuid.uuid4().hex[:12]
                    frame["limit_scope"] = entry
                parts.append(f"{loop_id}:{entry}:{frame.get(progress_key[frame['kind']])}")
            return "/".join(parts)

        def handler(input_data: Any, run_vars: Any) -> Dict[str, Any]:
            payload = input_data if isinstance(input_data, dict) else {}
            raw_max = payload.get("max", 3)
            try:
                limit = max(0, int(raw_max))
            except (TypeError, ValueError):
                raise ValueError(f"Loop Limit: max must be a whole number, got {raw_max!r}")
            if not isinstance(run_vars, dict):
                raise ValueError("Loop Limit needs the run variables to keep its count")
            scope = _scope(run_vars)
            temp = run_vars.setdefault("_temp", {})
            counts = temp.setdefault("loop_limits", {})
            state = counts.get(node_key)
            count = int(state.get("count", 0) or 0) if isinstance(state, dict) and state.get("scope") == scope else 0
            if count < limit:
                counts[node_key] = {"scope": scope, "count": count + 1}
                return {"branch": "again", "count": count + 1}
            counts[node_key] = {"scope": scope, "count": 0}
            return {"branch": "limit_reached", "count": limit}

        return handler

    def _create_if_handler(data: Dict[str, Any]):
        def handler(input_data):
            condition = input_data.get("condition") if isinstance(input_data, dict) else bool(input_data)
            return {"branch": "true" if condition else "false", "condition": condition}

        return handler

    def _create_switch_handler(data: Dict[str, Any]):
        def handler(input_data):
            value = input_data.get("value") if isinstance(input_data, dict) else input_data

            config = data.get("switchConfig", {}) if isinstance(data, dict) else {}
            raw_cases = config.get("cases", []) if isinstance(config, dict) else []

            value_str = "" if value is None else str(value)
            if isinstance(raw_cases, list):
                for case in raw_cases:
                    if not isinstance(case, dict):
                        continue
                    case_id = case.get("id")
                    case_value = case.get("value")
                    if not isinstance(case_id, str) or not case_id:
                        continue
                    if case_value is None:
                        continue
                    if value_str == str(case_value):
                        return {"branch": f"case:{case_id}", "value": value, "matched": str(case_value)}

            return {"branch": "default", "value": value}

        return handler

    def _create_while_handler(data: Dict[str, Any]):
        def handler(input_data):
            condition = input_data.get("condition") if isinstance(input_data, dict) else bool(input_data)
            return {"condition": bool(condition)}

        return handler

    def _create_for_handler(data: Dict[str, Any]):
        def handler(input_data):
            payload = input_data if isinstance(input_data, dict) else {}
            start = payload.get("start")
            end = payload.get("end")
            step = payload.get("step")
            return {"start": start, "end": end, "step": step}

        return handler

    def _create_loop_handler(data: Dict[str, Any]):
        def handler(input_data):
            items = input_data.get("items") if isinstance(input_data, dict) else input_data
            if items is None:
                items = []
            if not isinstance(items, (list, tuple)):
                items = [items]
            items_list = list(items) if isinstance(items, tuple) else list(items)  # type: ignore[arg-type]
            return {"items": items_list, "count": len(items_list)}

        return handler

    def _coerce_bool(value: Any) -> bool:
        """Best-effort boolean parsing (handles common string forms)."""
        if value is None:
            return False
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            try:
                return float(value) != 0.0
            except Exception:
                return False
        if isinstance(value, str):
            s = value.strip().lower()
            if not s:
                return False
            if s in {"false", "0", "no", "off"}:
                return False
            if s in {"true", "1", "yes", "on"}:
                return True
        return False

    def _create_effect_handler(effect_type: str, data: Dict[str, Any]):
        effect_config = data.get("effectConfig", {})

        if effect_type == "ask_user":
            return _create_ask_user_handler(data, effect_config)
        if effect_type == "answer_user":
            return _create_answer_user_handler(data, effect_config)
        if effect_type == "model_residency":
            return _create_model_residency_handler(data, effect_config)
        if effect_type == "llm_call":
            return _create_llm_call_handler(data, effect_config)
        if effect_type == "generate_image":
            return _create_generate_image_handler(data, effect_config)
        if effect_type in {"edit_image", "image_to_image"}:
            return _create_edit_image_handler(data, effect_config)
        if effect_type in {"upscale_image", "image_upscale"}:
            return _create_upscale_image_handler(data, effect_config)
        if effect_type in {"generate_video", "text_to_video"}:
            return _create_generate_video_handler(data, effect_config)
        if effect_type == "image_to_video":
            return _create_image_to_video_handler(data, effect_config)
        if effect_type == "generate_voice":
            return _create_generate_voice_handler(data, effect_config)
        if effect_type == "generate_music":
            return _create_generate_music_handler(data, effect_config)
        if effect_type == "decide":
            return _create_decide_handler(data, effect_config)
        if effect_type == "transcribe_audio":
            return _create_transcribe_audio_handler(data, effect_config)
        if effect_type == "listen_voice":
            return _create_listen_voice_handler(data, effect_config)
        if effect_type == "tool_calls":
            return _create_tool_calls_handler(data, effect_config)
        if effect_type == "call_tool":
            return _create_call_tool_handler(data, effect_config)
        if effect_type in CAMERA_TOOL_INVOKE_VERBS:
            # The node TYPE (== effect_type here) selects the fixed verb.
            return _create_tool_invoke_handler(effect_type, data, effect_config)
        if effect_type in ENTITY_MEMORY_EFFECT_PINS:
            # Entity-memory brain nodes: the node TYPE selects the EffectType.
            return _create_entity_memory_handler(effect_type, data, effect_config)
        if effect_type == "wait_until":
            return _create_wait_until_handler(data, effect_config)
        if effect_type == "wait_event":
            return _create_wait_event_handler(data, effect_config)
        if effect_type == "memory_note":
            return _create_memory_note_handler(data, effect_config)
        if effect_type == "memory_query":
            return _create_memory_query_handler(data, effect_config)
        if effect_type == "memory_tag":
            return _create_memory_tag_handler(data, effect_config)
        if effect_type == "memory_compact":
            return _create_memory_compact_handler(data, effect_config)
        if effect_type == "memory_rehydrate":
            return _create_memory_rehydrate_handler(data, effect_config)
        if effect_type == "memory_kg_assert":
            return _create_memory_kg_assert_handler(data, effect_config)
        if effect_type == "memory_kg_query":
            return _create_memory_kg_query_handler(data, effect_config)
        if effect_type == "memory_kg_resolve":
            return _create_memory_kg_resolve_handler(data, effect_config)
        if effect_type == "memory_revise":
            return _create_memory_revise_handler(data, effect_config)

        return lambda x: x

    def _create_tool_calls_handler(data: Dict[str, Any], config: Dict[str, Any]):
        import json

        allowed_default = None
        if isinstance(config, dict):
            raw = config.get("allowed_tools")
            if raw is None:
                raw = config.get("allowedTools")
            allowed_default = raw

        def _normalize_str_list(raw: Any) -> list[str]:
            if not isinstance(raw, list):
                return []
            out: list[str] = []
            for x in raw:
                if isinstance(x, str) and x.strip():
                    out.append(x.strip())
            return out

        def _normalize_tool_calls(raw: Any) -> list[Dict[str, Any]]:
            if raw is None:
                return []
            if isinstance(raw, dict):
                return [dict(raw)]
            if isinstance(raw, list):
                out: list[Dict[str, Any]] = []
                for x in raw:
                    if isinstance(x, dict):
                        out.append(dict(x))
                return out
            if isinstance(raw, str) and raw.strip():
                # Best-effort: tolerate JSON strings coming from parse_json/text nodes.
                try:
                    parsed = json.loads(raw)
                except Exception:
                    return []
                return _normalize_tool_calls(parsed)
            return []

        def handler(input_data: Any):
            payload = input_data if isinstance(input_data, dict) else {}

            tool_calls_raw = payload.get("tool_calls")
            tool_calls = _normalize_tool_calls(tool_calls_raw)

            allow_specified = "allowed_tools" in payload or "allowedTools" in payload
            allowed_raw = payload.get("allowed_tools")
            if allowed_raw is None:
                allowed_raw = payload.get("allowedTools")
            allowed_tools = _normalize_str_list(allowed_raw) if allow_specified else []
            if not allow_specified:
                allowed_tools = _normalize_str_list(allowed_default)

            pending: Dict[str, Any] = {"type": "tool_calls", "tool_calls": tool_calls}
            # Only include allowlist when explicitly provided (empty list means "allow none").
            if allow_specified or isinstance(allowed_default, list):
                pending["allowed_tools"] = allowed_tools

            return {
                "results": None,
                "success": None,
                "_pending_effect": pending,
            }

        return handler

    def _create_call_tool_handler(data: Dict[str, Any], config: Dict[str, Any]):
        import json

        allowed_default = None
        if isinstance(config, dict):
            raw = config.get("allowed_tools")
            if raw is None:
                raw = config.get("allowedTools")
            allowed_default = raw

        def _normalize_str_list(raw: Any) -> list[str]:
            if not isinstance(raw, list):
                return []
            out: list[str] = []
            for x in raw:
                if isinstance(x, str) and x.strip():
                    out.append(x.strip())
            return out

        def _normalize_tool_call(raw: Any) -> Optional[Dict[str, Any]]:
            if raw is None:
                return None
            if isinstance(raw, dict):
                return dict(raw)
            if isinstance(raw, str) and raw.strip():
                # Best-effort: tolerate JSON strings coming from stringify/parse nodes.
                try:
                    parsed = json.loads(raw)
                except Exception:
                    return None
                if isinstance(parsed, dict):
                    return dict(parsed)
            return None

        def handler(input_data: Any):
            payload = input_data if isinstance(input_data, dict) else {}

            raw_call = payload.get("tool_call")
            if raw_call is None:
                raw_call = payload.get("toolCall")
            tool_call = _normalize_tool_call(raw_call)
            tool_calls = [tool_call] if isinstance(tool_call, dict) else []

            allow_specified = "allowed_tools" in payload or "allowedTools" in payload
            allowed_raw = payload.get("allowed_tools")
            if allowed_raw is None:
                allowed_raw = payload.get("allowedTools")
            allowed_tools = _normalize_str_list(allowed_raw) if allow_specified else []
            if not allow_specified:
                allowed_tools = _normalize_str_list(allowed_default)

            pending: Dict[str, Any] = {"type": "tool_calls", "tool_calls": tool_calls}
            # Only include allowlist when explicitly provided (empty list means "allow none").
            if allow_specified or isinstance(allowed_default, list):
                pending["allowed_tools"] = allowed_tools

            return {
                "result": None,
                "success": None,
                "_pending_effect": pending,
            }

        return handler

    def _create_tool_invoke_handler(node_type: str, data: Dict[str, Any], config: Dict[str, Any]):
        """Deterministic fixed-verb tool node (camera family) -> TOOL_INVOKE.

        The verb comes ONLY from the module-level CAMERA_TOOL_INVOKE_VERBS map
        keyed by the node TYPE — never from a pin, pin default, or effectConfig.
        This is the load-bearing trust invariant: an author-editable tool name
        would turn an ungated effect into an arbitrary-tool bypass.
        """
        del data, config  # No authoring knobs: the verb is baked by node type.
        verb = CAMERA_TOOL_INVOKE_VERBS[node_type]
        arg_pins = CAMERA_TOOL_INVOKE_ARG_PINS.get(node_type, ())

        def handler(input_data: Any):
            payload = input_data if isinstance(input_data, dict) else {}
            arguments: Dict[str, Any] = {}
            for pin in arg_pins:
                value = payload.get(pin)
                if value is None:
                    continue
                if isinstance(value, str) and not value.strip():
                    # Empty string = "not provided" (e.g. camera_id "" means
                    # default device): omit so the tool's own default applies.
                    continue
                arguments[pin] = value

            return {
                "result": None,
                "success": None,
                "_pending_effect": {
                    "type": "tool_invoke",
                    "name": verb,
                    "arguments": arguments,
                },
            }

        return handler

    def _create_entity_memory_handler(node_type: str, data: Dict[str, Any], config: Dict[str, Any]):
        """Entity-memory brain node -> first-class MEMORY_*/DIARY_* effect.

        The EffectType comes ONLY from the module-level ENTITY_MEMORY_EFFECT_PINS
        map keyed by the node TYPE — never from a pin or effectConfig (the camera
        trust invariant: a model cannot author an effect type, so the effect is
        host-constructed by definition). The payload mirrors the seam-handler
        contract pin-for-pin; unset pins are omitted so handler defaults apply.

        These effects only resolve on an ENTITY runtime (the home's handlers,
        bound by open_entity_runtime / the gateway door). Elsewhere they fail
        loudly — that asymmetry IS the deposit gate: the channel carries the
        authority, the payload never does.
        """
        del data  # No authoring knobs: the effect is baked by node type.
        effect_type_str, arg_pins = ENTITY_MEMORY_EFFECT_PINS[node_type]
        # Publish to channel only: Who / Where saved in effectConfig (never the effect type).
        config_defaults = publish_config_defaults(node_type, config)

        # Scalar pin coercion (the 2026-02-20 string-truthiness class):
        # pin defaults arrive as strings; "false" must not journal and "2"
        # must count as magnitude 2.
        _BOOL_PINS = {"journal", "scar", "bond", "include_dream",
                      "include_identity", "report_only"}
        # weight deliberately absent: the seam coerces it as FLOAT loudly —
        # int-flooring here would turn "8.5" into 8 silently (adversary C).
        _INT_PINS = {"sign", "magnitude", "as_of_seq", "at_seq",
                     "prompt_token_estimate", "k", "max_candidates",
                     "scan_limit", "depth", "max_records", "token_budget"}

        def _coerce_scalar(pin: str, value: Any) -> Any:
            if pin in _BOOL_PINS and isinstance(value, str):
                s = value.strip().lower()
                if s in ("false", "0", "no", "off"):
                    return False
                if s in ("true", "1", "yes", "on"):
                    return True
                return value
            if pin in _INT_PINS and isinstance(value, str):
                try:
                    return int(float(value.strip()))
                except Exception:
                    return value
            return value

        def _maybe_parse_json(pin: str, value: Any):
            # Structured pins authored as JSON strings (pin defaults) become
            # real structures. A [/{-prefixed string that FAILS to parse is a
            # loud authoring error (adversary-5 P2-2): passing it through
            # yields baffling seam errors ("Unknown memory scope: '['").
            if pin not in ENTITY_MEMORY_JSON_PINS or not isinstance(value, str):
                return _coerce_scalar(pin, value)
            text = value.strip()
            if not text or text[0] not in "[{":
                return value
            import json as _json

            try:
                return _json.loads(text)
            except Exception as e:
                raise ValueError(
                    f"{node_type}.{pin} looks like JSON but does not parse: {e}"
                ) from e

        def handler(input_data: Any):
            payload = input_data if isinstance(input_data, dict) else {}
            pending: Dict[str, Any] = {"type": effect_type_str}
            for pin in arg_pins:
                value = payload.get(pin)
                if value is None:
                    continue
                if isinstance(value, str) and not value.strip():
                    # Empty string = "not provided": omit so the handler's own
                    # default applies (omit-None discipline).
                    continue
                # Publish to channel's `type` pin is the EVENT's type; `pending["type"]` is the
                # effect type the compiler reads, so the pin travels as `event_type`
                # (`core/publish.strip_visual_envelope` restores it).
                slot = "event_type" if (node_type == "publish_event" and pin == "type") else pin
                pending[slot] = _maybe_parse_json(pin, value)
            for key, value in config_defaults.items():
                if key not in pending:
                    pending[key] = _maybe_parse_json(key, value)

            return {
                "result": None,
                "success": None,
                "_pending_effect": pending,
            }

        return handler

    def _nonempty_str(value: Any) -> str:
        return value.strip() if isinstance(value, str) and value.strip() else ""

    def _coerce_int(value: Any) -> Optional[int]:
        if value is None or isinstance(value, bool):
            return None
        try:
            return int(float(value))
        except Exception:
            return None

    def _coerce_upscale_resolution(value: Any) -> Optional[Any]:
        if value is None or isinstance(value, bool):
            return None
        if isinstance(value, str):
            text = value.strip()
            if not text:
                return None
            lowered = text.lower()
            if lowered.endswith("x"):
                try:
                    scale = float(lowered[:-1])
                except Exception:
                    return None
                return text if scale > 0 else None
            try:
                parsed = int(float(text))
            except Exception:
                return None
            return parsed if parsed > 0 else None
        try:
            parsed = int(float(value))
        except Exception:
            return None
        return parsed if parsed > 0 else None

    def _coerce_float(value: Any) -> Optional[float]:
        if value is None or isinstance(value, bool):
            return None
        try:
            out = float(value)
        except Exception:
            return None
        return out if out == out else None

    def _dict_input(input_data: Any) -> Dict[str, Any]:
        return input_data if isinstance(input_data, dict) else {}

    def _input_or_config(input_data: Any, config: Dict[str, Any], *keys: str, default: Any = None) -> Any:
        payload = _dict_input(input_data)
        for key in keys:
            if key in payload and payload.get(key) not in (None, ""):
                return payload.get(key)
        for key in keys:
            if isinstance(config, dict) and key in config and config.get(key) not in (None, ""):
                return config.get(key)
        return default

    def _normalize_generation_count(value: Any) -> Optional[int]:
        count = _coerce_int(value)
        if count is None or count < 1:
            return None
        return count

    def _normalize_seed_list(value: Any) -> Optional[list[int]]:
        if value is None:
            return None
        parsed = value
        if isinstance(value, str):
            text = value.strip()
            if not text:
                return None
            try:
                parsed = json.loads(text)
            except Exception:
                parsed = [part.strip() for part in text.split(",")]
        if not isinstance(parsed, list):
            return None
        seeds: list[int] = []
        for item in parsed:
            seed = _coerce_int(item)
            if seed is None:
                return None
            seeds.append(seed)
        return seeds or None

    def _normalize_lora_adapters(value: Any) -> Optional[list[Dict[str, Any]]]:
        if value is None:
            return None
        parsed = value
        if isinstance(value, str):
            text = value.strip()
            if not text:
                return None
            try:
                parsed = json.loads(text)
            except Exception:
                return None
        if isinstance(parsed, dict):
            parsed = [parsed]
        if not isinstance(parsed, list):
            return None
        adapters: list[Dict[str, Any]] = []
        for item in parsed:
            if isinstance(item, dict) and item:
                adapters.append(dict(item))
        return adapters or None

    def _image_media_item(value: Any, *, role: str) -> Any:
        if isinstance(value, dict):
            item = dict(value)
            item.setdefault("type", "image")
            if role and not any(key in item for key in ("role", "purpose", "kind")):
                item["role"] = role
            return item
        if isinstance(value, str) and value.strip():
            ref = value.strip()
            item: Dict[str, Any] = {"type": "image", "role": role}
            if ref.lower().startswith("data:") or ref.startswith(("http://", "https://")):
                item["url"] = ref
            elif ref.startswith(("/", "~")):
                item["file_path"] = ref
            else:
                item["$artifact"] = ref
            return item
        return None

    def _create_generate_image_handler(data: Dict[str, Any], config: Dict[str, Any]):
        def handler(input_data: Any):
            payload = _dict_input(input_data)
            prompt = str(_input_or_config(payload, config, "prompt", default="") or "")
            fmt = str(_input_or_config(payload, config, "format", "response_format", default="png") or "png").strip().lower() or "png"
            output_spec: Dict[str, Any] = {"modality": "image", "task": "image_generation", "format": fmt}
            for key in ("size", "negative_prompt", "quality", "style"):
                value = _input_or_config(payload, config, key)
                if isinstance(value, str) and value.strip():
                    output_spec[key] = value.strip()
            for key in ("width", "height", "seed", "steps"):
                value = _coerce_int(_input_or_config(payload, config, key))
                if value is not None:
                    output_spec[key] = value
            guidance = _coerce_float(_input_or_config(payload, config, "guidance_scale", "guidanceScale"))
            if guidance is not None:
                output_spec["guidance_scale"] = guidance
            guidance_2 = _coerce_float(_input_or_config(payload, config, "guidance_2", "guidance2", "guidanceTwo"))
            if guidance_2 is not None:
                output_spec["guidance_2"] = guidance_2
            count = _normalize_generation_count(_input_or_config(payload, config, "count", "n"))
            if count is not None:
                output_spec["count"] = count
            seeds = _normalize_seed_list(_input_or_config(payload, config, "seeds"))
            if seeds is not None:
                output_spec["seeds"] = seeds
            lora_adapters = _normalize_lora_adapters(
                _input_or_config(payload, config, "lora_adapters", "loraAdapters")
            )
            if lora_adapters is not None:
                output_spec["lora_adapters"] = lora_adapters
            extra = _input_or_config(payload, config, "extra")
            if isinstance(extra, dict) and extra:
                output_spec["extra"] = dict(extra)
            image_provider = _nonempty_str(
                _input_or_config(payload, config, "image_provider", "imageProvider", "provider_image")
            )
            image_model = _nonempty_str(
                _input_or_config(payload, config, "image_model", "imageModel", "model_image")
            )
            if image_provider:
                output_spec["provider"] = image_provider
            if image_model:
                output_spec["model"] = image_model
            pending: Dict[str, Any] = {
                "type": "llm_call",
                "prompt": prompt,
                "system_prompt": "",
                "tools": [],
                "params": {},
                "output": output_spec,
            }
            return {"image_artifact": None, "artifact_ref": None, "artifact_id": "", "success": None, "_pending_effect": pending}

        return handler

    def _create_edit_image_handler(data: Dict[str, Any], config: Dict[str, Any]):
        def handler(input_data: Any):
            payload = _dict_input(input_data)
            prompt = str(_input_or_config(payload, config, "prompt", "text", default="") or "")
            fmt = str(_input_or_config(payload, config, "format", "response_format", default="png") or "png").strip().lower() or "png"
            output_spec: Dict[str, Any] = {"modality": "image", "task": "image_edit", "format": fmt}
            for key in ("size", "negative_prompt", "quality", "style"):
                value = _input_or_config(payload, config, key)
                if isinstance(value, str) and value.strip():
                    output_spec[key] = value.strip()
            for key in ("width", "height", "seed", "steps"):
                value = _coerce_int(_input_or_config(payload, config, key))
                if value is not None:
                    output_spec[key] = value
            guidance = _coerce_float(_input_or_config(payload, config, "guidance_scale", "guidanceScale"))
            if guidance is not None:
                output_spec["guidance_scale"] = guidance
            guidance_2 = _coerce_float(_input_or_config(payload, config, "guidance_2", "guidance2", "guidanceTwo"))
            if guidance_2 is not None:
                output_spec["guidance_2"] = guidance_2
            strength = _coerce_float(_input_or_config(payload, config, "strength"))
            if strength is not None:
                output_spec["strength"] = strength
            count = _normalize_generation_count(_input_or_config(payload, config, "count", "n"))
            if count is not None:
                output_spec["count"] = count
            seeds = _normalize_seed_list(_input_or_config(payload, config, "seeds"))
            if seeds is not None:
                output_spec["seeds"] = seeds
            lora_adapters = _normalize_lora_adapters(
                _input_or_config(payload, config, "lora_adapters", "loraAdapters")
            )
            if lora_adapters is not None:
                output_spec["lora_adapters"] = lora_adapters
            extra = _input_or_config(payload, config, "extra")
            if isinstance(extra, dict) and extra:
                output_spec["extra"] = dict(extra)
            image_provider = _nonempty_str(
                _input_or_config(payload, config, "image_provider", "imageProvider", "provider_image")
            )
            image_model = _nonempty_str(
                _input_or_config(payload, config, "image_model", "imageModel", "model_image")
            )
            if image_provider:
                output_spec["provider"] = image_provider
            if image_model:
                output_spec["model"] = image_model

            source_ref = _input_or_config(
                payload,
                config,
                "image_artifact",
                "source_image",
                "sourceImage",
                "input_image",
                "inputImage",
                "image",
                "artifact",
                "file_path",
                "filePath",
                "source",
            )
            mask_ref = _input_or_config(payload, config, "mask_artifact", "mask_image", "maskImage", "image_mask", "mask")
            media = []
            source_item = _image_media_item(source_ref, role="source")
            if source_item:
                media.append(source_item)
            mask_item = _image_media_item(mask_ref, role="mask")
            if mask_item:
                media.append(mask_item)

            pending: Dict[str, Any] = {
                "type": "llm_call",
                "prompt": prompt,
                "system_prompt": "",
                "tools": [],
                "params": {},
                "media": media,
                "output": output_spec,
            }
            return {"image_artifact": None, "artifact_ref": None, "artifact_id": "", "success": None, "_pending_effect": pending}

        return handler

    def _create_upscale_image_handler(data: Dict[str, Any], config: Dict[str, Any]):
        def handler(input_data: Any):
            payload = _dict_input(input_data)
            fmt = str(_input_or_config(payload, config, "format", "response_format", default="png") or "png").strip().lower() or "png"
            output_spec: Dict[str, Any] = {"modality": "image", "task": "image_upscale", "format": fmt}
            for key in ("scale", "output_format"):
                value = _input_or_config(payload, config, key)
                if isinstance(value, str) and value.strip():
                    output_spec[key] = value.strip()
            resolution = _coerce_upscale_resolution(_input_or_config(payload, config, "resolution"))
            if resolution is not None:
                output_spec["resolution"] = resolution
            for key in ("seed", "quantize"):
                value = _coerce_int(_input_or_config(payload, config, key))
                if value is not None:
                    output_spec[key] = value
            softness = _coerce_float(_input_or_config(payload, config, "softness"))
            if softness is not None:
                output_spec["softness"] = softness
            if "vae_tiling" in payload or "vaeTiling" in payload or (isinstance(config, dict) and ("vae_tiling" in config or "vaeTiling" in config)):
                output_spec["vae_tiling"] = _coerce_bool(_input_or_config(payload, config, "vae_tiling", "vaeTiling"))
            extra = _input_or_config(payload, config, "extra")
            if isinstance(extra, dict) and extra:
                output_spec["extra"] = dict(extra)
            image_provider = _nonempty_str(
                _input_or_config(payload, config, "image_provider", "imageProvider", "provider_image")
            )
            image_model = _nonempty_str(
                _input_or_config(payload, config, "image_model", "imageModel", "model_image")
            )
            if image_provider:
                output_spec["provider"] = image_provider
            if image_model:
                output_spec["model"] = image_model

            source_ref = _input_or_config(
                payload,
                config,
                "image_artifact",
                "source_image",
                "sourceImage",
                "input_image",
                "inputImage",
                "image",
                "artifact",
                "file_path",
                "filePath",
                "source",
            )
            media = []
            source_item = _image_media_item(source_ref, role="source")
            if source_item:
                media.append(source_item)
            pending: Dict[str, Any] = {
                "type": "llm_call",
                "prompt": str(_input_or_config(payload, config, "prompt", default="") or ""),
                "system_prompt": "",
                "tools": [],
                "params": {},
                "media": media,
                "output": output_spec,
            }
            return {"image_artifact": None, "artifact_ref": None, "artifact_id": "", "success": None, "_pending_effect": pending}

        return handler

    def _create_generate_video_handler(data: Dict[str, Any], config: Dict[str, Any]):
        def handler(input_data: Any):
            payload = _dict_input(input_data)
            prompt = str(_input_or_config(payload, config, "prompt", "text", default="") or "")
            fmt = str(_input_or_config(payload, config, "format", "response_format", default="mp4") or "mp4").strip().lower() or "mp4"
            output_spec: Dict[str, Any] = {"modality": "video", "task": "text_to_video", "format": fmt}
            for key in ("size", "negative_prompt"):
                value = _input_or_config(payload, config, key)
                if isinstance(value, str) and value.strip():
                    output_spec[key] = value.strip()
            for key in ("width", "height", "seed", "steps", "fps"):
                value = _coerce_int(_input_or_config(payload, config, key))
                if value is not None:
                    output_spec[key] = value
            frames = _coerce_int(_input_or_config(payload, config, "num_frames", "numFrames", "frames"))
            if frames is not None:
                output_spec["num_frames"] = frames
            guidance = _coerce_float(_input_or_config(payload, config, "guidance_scale", "guidanceScale"))
            if guidance is not None:
                output_spec["guidance_scale"] = guidance
            guidance_2 = _coerce_float(_input_or_config(payload, config, "guidance_2", "guidance2", "guidanceTwo"))
            if guidance_2 is not None:
                output_spec["guidance_2"] = guidance_2
            count = _normalize_generation_count(_input_or_config(payload, config, "count", "n"))
            if count is not None:
                output_spec["count"] = count
            seeds = _normalize_seed_list(_input_or_config(payload, config, "seeds"))
            if seeds is not None:
                output_spec["seeds"] = seeds
            flow_shift = _coerce_float(_input_or_config(payload, config, "flow_shift", "flowShift"))
            if flow_shift is not None:
                output_spec["flow_shift"] = flow_shift
            lora_adapters = _normalize_lora_adapters(
                _input_or_config(payload, config, "lora_adapters", "loraAdapters")
            )
            if lora_adapters is not None:
                output_spec["lora_adapters"] = lora_adapters
            extra = _input_or_config(payload, config, "extra")
            if isinstance(extra, dict) and extra:
                output_spec["extra"] = dict(extra)
            video_provider = _nonempty_str(
                _input_or_config(payload, config, "video_provider", "videoProvider", "provider_video")
            )
            video_model = _nonempty_str(_input_or_config(payload, config, "video_model", "videoModel", "model_video"))
            if video_provider:
                output_spec["provider"] = video_provider
            if video_model:
                output_spec["model"] = video_model
            pending: Dict[str, Any] = {
                "type": "llm_call",
                "prompt": prompt,
                "system_prompt": "",
                "tools": [],
                "params": {},
                "output": output_spec,
            }
            return {"video_artifact": None, "artifact_ref": None, "artifact_id": "", "success": None, "_pending_effect": pending}

        return handler

    def _create_image_to_video_handler(data: Dict[str, Any], config: Dict[str, Any]):
        def handler(input_data: Any):
            payload = _dict_input(input_data)
            prompt = str(_input_or_config(payload, config, "prompt", "text", default="") or "")
            fmt = str(_input_or_config(payload, config, "format", "response_format", default="mp4") or "mp4").strip().lower() or "mp4"
            output_spec: Dict[str, Any] = {"modality": "video", "task": "image_to_video", "format": fmt}
            for key in ("size", "negative_prompt"):
                value = _input_or_config(payload, config, key)
                if isinstance(value, str) and value.strip():
                    output_spec[key] = value.strip()
            for key in ("width", "height", "seed", "steps", "fps"):
                value = _coerce_int(_input_or_config(payload, config, key))
                if value is not None:
                    output_spec[key] = value
            frames = _coerce_int(_input_or_config(payload, config, "num_frames", "numFrames", "frames"))
            if frames is not None:
                output_spec["num_frames"] = frames
            guidance = _coerce_float(_input_or_config(payload, config, "guidance_scale", "guidanceScale"))
            if guidance is not None:
                output_spec["guidance_scale"] = guidance
            guidance_2 = _coerce_float(_input_or_config(payload, config, "guidance_2", "guidance2", "guidanceTwo"))
            if guidance_2 is not None:
                output_spec["guidance_2"] = guidance_2
            count = _normalize_generation_count(_input_or_config(payload, config, "count", "n"))
            if count is not None:
                output_spec["count"] = count
            seeds = _normalize_seed_list(_input_or_config(payload, config, "seeds"))
            if seeds is not None:
                output_spec["seeds"] = seeds
            flow_shift = _coerce_float(_input_or_config(payload, config, "flow_shift", "flowShift"))
            if flow_shift is not None:
                output_spec["flow_shift"] = flow_shift
            lora_adapters = _normalize_lora_adapters(
                _input_or_config(payload, config, "lora_adapters", "loraAdapters")
            )
            if lora_adapters is not None:
                output_spec["lora_adapters"] = lora_adapters
            extra = _input_or_config(payload, config, "extra")
            if isinstance(extra, dict) and extra:
                output_spec["extra"] = dict(extra)
            video_provider = _nonempty_str(
                _input_or_config(payload, config, "video_provider", "videoProvider", "provider_video")
            )
            video_model = _nonempty_str(_input_or_config(payload, config, "video_model", "videoModel", "model_video"))
            if video_provider:
                output_spec["provider"] = video_provider
            if video_model:
                output_spec["model"] = video_model

            source_ref = _input_or_config(
                payload,
                config,
                "image_artifact",
                "source_image",
                "sourceImage",
                "input_image",
                "inputImage",
                "image",
                "artifact",
                "file_path",
                "filePath",
                "source",
            )
            media = []
            source_item = _image_media_item(source_ref, role="source")
            if source_item:
                media.append(source_item)
            pending: Dict[str, Any] = {
                "type": "llm_call",
                "prompt": prompt,
                "system_prompt": "",
                "tools": [],
                "params": {},
                "media": media,
                "output": output_spec,
            }
            return {"video_artifact": None, "artifact_ref": None, "artifact_id": "", "success": None, "_pending_effect": pending}

        return handler

    def _create_model_residency_handler(data: Dict[str, Any], config: Dict[str, Any]):
        def handler(input_data: Any):
            payload = _dict_input(input_data)
            operation = str(_input_or_config(payload, config, "operation", default="list_loaded") or "list_loaded").strip()
            task = _nonempty_str(_input_or_config(payload, config, "task"))
            provider = _nonempty_str(_input_or_config(payload, config, "provider"))
            model = _nonempty_str(_input_or_config(payload, config, "model"))
            runtime_id = _nonempty_str(_input_or_config(payload, config, "runtime_id", "runtimeId"))
            base_url = _nonempty_str(_input_or_config(payload, config, "base_url", "baseUrl"))
            provider_api_key = _nonempty_str(_input_or_config(payload, config, "provider_api_key", "api_key", "apiKey"))
            timeout_s = _coerce_float(_input_or_config(payload, config, "timeout_s", "timeout", "timeoutS"))
            options = _input_or_config(payload, config, "options")
            cache_policy = _nonempty_str(_input_or_config(payload, config, "cache_policy", "cachePolicy"))

            pending: Dict[str, Any] = {
                "type": "model_residency",
                "operation": operation or "list_loaded",
            }
            if task:
                pending["task"] = task
            if provider:
                pending["provider"] = provider
            if model:
                pending["model"] = model
            if runtime_id:
                pending["runtime_id"] = runtime_id
            if base_url:
                pending["base_url"] = base_url
            if provider_api_key:
                pending["provider_api_key"] = provider_api_key
            if timeout_s is not None:
                pending["timeout_s"] = timeout_s
            if isinstance(options, dict):
                pending["options"] = dict(options)
            if "pin" in payload or (isinstance(config, dict) and "pin" in config):
                pending["pin"] = _coerce_bool(_input_or_config(payload, config, "pin", default=True))
            if "required" in payload or (isinstance(config, dict) and "required" in config):
                pending["required"] = _coerce_bool(_input_or_config(payload, config, "required", default=False))
            if cache_policy:
                pending["cache_policy"] = cache_policy

            return {
                "ok": None,
                "success": None,
                "affected_models": [],
                "models": [],
                "error": "",
                "warnings": [],
                "result": None,
                "_pending_effect": pending,
            }

        return handler

    def _create_generate_voice_handler(data: Dict[str, Any], config: Dict[str, Any]):
        def handler(input_data: Any):
            payload = _dict_input(input_data)
            text = str(_input_or_config(payload, config, "text", "prompt", default="") or "")
            fmt = str(_input_or_config(payload, config, "format", "response_format", default="wav") or "wav").strip().lower() or "wav"
            output_spec: Dict[str, Any] = {"modality": "voice", "task": "tts", "format": fmt}
            for key in ("voice", "profile", "instructions"):
                value = _input_or_config(payload, config, key)
                if isinstance(value, str) and value.strip():
                    output_spec[key] = value.strip()
            quality_preset = _nonempty_str(_input_or_config(payload, config, "quality_preset", "qualityPreset", "quality"))
            if quality_preset:
                output_spec["quality_preset"] = quality_preset
            tts_provider = _nonempty_str(
                _input_or_config(payload, config, "tts_provider", "ttsProvider", "provider_voice")
            )
            tts_model = _nonempty_str(
                _input_or_config(payload, config, "tts_model", "ttsModel", "model_voice")
            )
            if tts_provider:
                output_spec["provider"] = tts_provider
            if tts_model:
                output_spec["model"] = tts_model
            speed = _coerce_float(_input_or_config(payload, config, "speed"))
            if speed is not None:
                output_spec["speed"] = speed
            extra = _input_or_config(payload, config, "extra")
            if isinstance(extra, dict) and extra:
                output_spec["extra"] = dict(extra)
            pending: Dict[str, Any] = {
                "type": "llm_call",
                "prompt": text,
                "system_prompt": "",
                "tools": [],
                "params": {},
                "output": output_spec,
            }
            return {"audio_artifact": None, "artifact_ref": None, "artifact_id": "", "success": None, "_pending_effect": pending}

        return handler

    def _music_number(name: str, value: Any, kind: str) -> Any:
        """A `generate_music` number input, read as AbstractRuntime 0.23.0 read it except where
        that changed the value: None when unset (None, or an empty or blank string); a `number`
        is a float (`10`, `"10"`, `"12.5"`); an `integer` is an exact int (`7`, `"7"`, `7.0`,
        `"7.0"`; a large seed keeps every digit). Anything 0.23.0 dropped or truncated (`"abc"`,
        `true`, NaN, a seed `7.5`) fails the node, naming the input."""
        if value is None or (isinstance(value, str) and not value.strip()):
            return None
        if not isinstance(value, bool):
            text = value.strip() if isinstance(value, str) else None
            if kind == "integer":
                if isinstance(value, int):
                    return value
                if text is not None:
                    try:
                        return int(text)
                    except ValueError:
                        pass
                try:
                    parsed = float(text if text is not None else value)
                except (TypeError, ValueError):
                    parsed = None
                if parsed is not None and parsed.is_integer():
                    return int(parsed)
            else:
                try:
                    parsed = float(text if text is not None else value)
                except (TypeError, ValueError):
                    parsed = None
                if parsed is not None and parsed == parsed:
                    return parsed
        expected = "a whole number" if kind == "integer" else "a number"
        raise GenerateMusicInputRefused(name, f"generate_music `{name}` must be {expected}; got {value!r}.")

    def _music_flag(name: str, value: Any) -> bool:
        """A `generate_music` true/false input, read as AbstractRuntime 0.23.0 read it except
        where that changed the value: a bool; a number (0 is false, any other true); true /
        false / yes / no / on / off / 1 / 0 in any case. Any other text (0.23.0 read it as
        false: `"maybe"`) fails the node, naming the input."""
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)) and value == value:
            return value != 0
        if isinstance(value, str):
            text = value.strip().lower()
            if text in {"true", "1", "yes", "on"}:
                return True
            if text in {"false", "0", "no", "off"}:
                return False
        raise GenerateMusicInputRefused(name, f"generate_music `{name}` must be true or false; got {value!r}.")

    def _create_generate_music_handler(data: Dict[str, Any], config: Dict[str, Any]):
        # Every key the node's pins (`inputs`, `pinDefaults`) and config may carry is one the
        # handler below reads; any other fails the node when it runs, naming it: a value the
        # node carries is sent, or the node fails (never dropped).
        carried = (
            {
                str(key)
                for key, value in (config.items() if isinstance(config, dict) else ())
                if value is not None and key not in _EFFECT_NODE_KEYS
            }
            | {
                str(pin.get("id"))
                for pin in (data.get("inputs") if isinstance(data.get("inputs"), list) else [])
                if isinstance(pin, dict) and pin.get("type") != "execution" and pin.get("id")
            }
            | {
                str(key)
                for key, value in (data.get("pinDefaults") if isinstance(data.get("pinDefaults"), dict) else {}).items()
                if value is not None
            }
        )
        # Keys published editors wrote that never had an effect here: accepted, not sent, and
        # named in the node's `meta.ignored_keys` so a reader sees them.
        ignored_keys = sorted(carried & _GENERATE_MUSIC_IGNORED_KEYS)
        unread = sorted(carried - _GENERATE_MUSIC_KEYS - _GENERATE_MUSIC_IGNORED_KEYS - set(_GENERATE_MUSIC_LEGACY_SELECTORS))
        # Where the node's own `provider` / `model` live: a pin or pin default (the resolved
        # input), else its config. Never a key of the payload the previous node passed along.
        own_pins = {
            str(pin.get("id"))
            for pin in (data.get("inputs") if isinstance(data.get("inputs"), list) else [])
            if isinstance(pin, dict) and pin.get("id")
        } | set((data.get("pinDefaults") if isinstance(data.get("pinDefaults"), dict) else {}).keys())

        def own_legacy(payload: Dict[str, Any], key: str) -> str:
            if key in own_pins and payload.get(key) not in (None, ""):
                value = payload.get(key)
            elif isinstance(config, dict) and config.get(key) not in (None, ""):
                value = config.get(key)
            else:
                return ""
            if not isinstance(value, str):
                raise GenerateMusicInputRefused(key, f"generate_music `{key}` must be text; got {value!r}.")
            return value.strip()
        # The flow still compiles (a host that compiles saved flows at load must not lose the
        # flow); the unknown key is kept here and fails THIS node when it runs, as a refusal
        # naming it (`GenerateMusicInputRefused`), so nothing is dropped silently.
        unread_message = (
            f"generate_music does not read {', '.join(repr(k) for k in unread)}. Its inputs: "
            f"{', '.join(sorted(k for k in _GENERATE_MUSIC_KEYS if k in _GENERATE_MUSIC_PRIMARY_KEYS))}; "
            "a backend's own option goes in `extra`."
            if unread
            else None
        )

        def handler(input_data: Any):
            if unread_message is not None:
                raise GenerateMusicInputRefused(unread[0], unread_message)
            payload = _dict_input(input_data)
            prompt = str(_input_or_config(payload, config, "prompt", "text", default="") or "")
            # No format named: none is sent, and the layers below decide (MiniMax-Music3 writes
            # WAV only, ElevenLabs Music MP3 only). The node used to send `wav` always.
            fmt = str(_input_or_config(payload, config, "format", "response_format", default="") or "").strip().lower()
            output_spec: Dict[str, Any] = {"modality": "music", "task": "music_generation"}
            if fmt:
                output_spec["format"] = fmt

            # A value that is set is sent as the text, number or flag it states, or the node
            # fails naming it: never dropped, truncated (seed 1.7 -> 1) or read as false ("maybe").
            for key in _GENERATE_MUSIC_TEXT_KEYS:
                value = _input_or_config(payload, config, key)
                if value is None:
                    continue
                if not isinstance(value, str):
                    raise GenerateMusicInputRefused(key, f"generate_music `{key}` must be text; got {value!r}.")
                if value.strip():
                    output_spec[key] = value.strip()

            for key, aliases, kind in _GENERATE_MUSIC_NUMBER_KEYS:
                value = _music_number(key, _input_or_config(payload, config, key, *aliases), kind)
                if value is not None:
                    output_spec[key] = value

            for key in _GENERATE_MUSIC_FLAG_KEYS:
                raw_value = _input_or_config(payload, config, key, default=None)
                if raw_value is not None:
                    output_spec[key] = _music_flag(key, raw_value)

            music_provider = _nonempty_str(
                _input_or_config(payload, config, "music_provider", "musicProvider", "provider_music")
            )
            music_model = _nonempty_str(
                _input_or_config(payload, config, "music_model", "musicModel", "model_music")
            )
            legacy_music_backend = _nonempty_str(
                _input_or_config(payload, config, "music_backend", "musicBackend", "backend_music")
            )
            ignored_now = list(ignored_keys)
            selected = {"music_provider": music_provider, "music_model": music_model}
            for legacy_key, key in _GENERATE_MUSIC_LEGACY_SELECTORS.items():
                legacy_value = own_legacy(payload, legacy_key)
                if not legacy_value:
                    continue
                if not selected[key]:
                    selected[key] = legacy_value  # its older name (see `_GENERATE_MUSIC_LEGACY_SELECTORS`)
                elif selected[key] != legacy_value:
                    ignored_now.append(legacy_key)  # `music_*` wins, as in the editor
            if selected["music_provider"]:
                output_spec["provider"] = selected["music_provider"]
            if selected["music_model"]:
                output_spec["model"] = selected["music_model"]
            if legacy_music_backend:
                raise GenerateMusicInputRefused(
                    "music_backend",
                    f"generate_music uses `music_provider` as the backend selector; `music_backend` "
                    f"({legacy_music_backend!r}) is not supported.",
                )

            # Model-specific options (MiniMax-Music3's `allow_early_end`, `fade_out_s`,
            # `ar_temperature` ...) go to the backend as request fields of their own: the
            # backend reads them by name and refuses one it does not know. Nested under an
            # `extra` key they reached it as one unknown field named `extra`. The node keeps
            # no list of them: whatever `extra` holds is sent, and a key the node already set
            # from its own input is not silently replaced.
            extra = _input_or_config(payload, config, "extra")
            if extra is not None and not isinstance(extra, dict):
                raise GenerateMusicInputRefused("extra", f"generate_music `extra` must be an object of request fields; got {extra!r}.")
            if isinstance(extra, dict) and extra:
                for raw_key, value in extra.items():
                    key = str(raw_key or "").strip()
                    if not key or value is None:
                        continue
                    if key in {"modality", "task", "provider", "model", "backend", "music_backend"}:
                        raise GenerateMusicInputRefused(
                            "extra",
                            f"generate_music `extra` cannot set {key!r}: the backend is `music_provider` and "
                            "the model is `music_model`.",
                        )
                    if key in output_spec and output_spec[key] != value:
                        raise GenerateMusicInputRefused(
                            "extra",
                            f"generate_music sets {key!r} twice, as an input ({output_spec[key]!r}) and in "
                            f"`extra` ({value!r}); keep one.",
                        )
                    output_spec[key] = value
            for key in ("composition_plan", "positive_styles", "negative_styles"):
                value = _input_or_config(payload, config, key)
                if value is not None and not isinstance(value, (dict, list)):
                    raise GenerateMusicInputRefused(key, f"generate_music `{key}` must be an object or a list; got {value!r}.")
                if value:
                    if key in output_spec and output_spec[key] != value:
                        raise GenerateMusicInputRefused(
                            key,
                            f"generate_music sets {key!r} twice, as an input ({value!r}) and in `extra` "
                            f"({output_spec[key]!r}); keep one.",
                        )
                    output_spec[key] = value

            pending: Dict[str, Any] = {
                "type": "llm_call",
                "prompt": prompt,
                "system_prompt": "",
                "tools": [],
                "params": {},
                "output": output_spec,
            }
            out = {
                "music_artifact": None,
                "audio_artifact": None,
                "artifact_ref": None,
                "artifact_id": "",
                "success": None,
                "_pending_effect": pending,
            }
            if ignored_now:
                out["meta"] = {"ignored_keys": sorted(set(ignored_now))}
            return out

        return handler

    def _create_decide_handler(data: Dict[str, Any], config: Dict[str, Any]):
        """`decide`: one calibrated decision, lowered to an `LLM_CALL` whose output
        spec is `{"modality": "decision", "questions": ...}`. Single-question form:
        `state`, `question`, `question_type` (`choice` | `noul` | `score`, default
        `choice`), `options` (choice: names list or `{name: description}`), `levels`
        (score: ordered labels) -> `questions = {"answer": {...}}`. Advanced form: a
        wired non-empty `questions` object replaces the single question. `model`
        (optional `provider/model` or bare handle), `truncate` (optional bool).
        Outputs `answer`, the typed pins, `answers`, `decision`, `model`, `content`
        are filled from the effect result by the compiler."""

        def _single_question(payload: Dict[str, Any]) -> Dict[str, Any]:
            question_type = (_nonempty_str(_input_or_config(payload, config, "question_type", default="choice")) or "").strip().lower()
            if question_type not in ("choice", "noul", "score"):
                raise ValueError("decide `question_type` must be one of choice, noul, score.")
            question = _nonempty_str(_input_or_config(payload, config, "question"))
            if not question:
                raise ValueError("decide requires `question` as a non-empty string (or a `questions` object).")
            spec: Dict[str, Any] = {"type": question_type, "instructions": question}
            if question_type == "choice":
                # Same cleaning as the editor's preflight: names trimmed, blank rows (an option
                # being typed) and repeats dropped. Forms: ["a", "b"], [{"name": "a",
                # "description": ...}], {"a": "description"}.
                options = _input_or_config(payload, config, "options")
                items: List[Tuple[str, Any]] = []
                if isinstance(options, dict):
                    items = [(str(name), description) for name, description in options.items()]
                elif isinstance(options, list):
                    for item in options:
                        if isinstance(item, dict):
                            items.append((str(item.get("name") or ""), item.get("description")))
                        else:
                            items.append((str(item) if item is not None else "", None))
                else:
                    raise ValueError("decide `options` must be a list of option names or a {name: description} object for a choice question.")
                criteria: Dict[str, Any] = {}
                for name, description in items:
                    clean = name.strip()
                    if clean and clean not in criteria:
                        criteria[clean] = description if isinstance(description, str) and description.strip() else None
                if not criteria:
                    raise ValueError("decide `options` needs at least one option name for a choice question.")
                spec["criteria"] = criteria
            elif question_type == "score":
                levels = _input_or_config(payload, config, "levels")
                if not isinstance(levels, list):
                    raise ValueError("decide `levels` must be a list of level labels (lowest first) for a score question.")
                labels = [str(level).strip() for level in levels if _nonempty_str(level)]
                if len(labels) < 2:
                    raise ValueError("decide `levels` needs at least two level labels (lowest first) for a score question.")
                spec["criteria"] = labels
            return spec

        def handler(input_data: Any):
            payload = _dict_input(input_data)
            state = _input_or_config(payload, config, "state", default="")
            if not isinstance(state, str) or not state.strip():
                raise ValueError("decide requires `state` as a non-empty string.")
            questions = _input_or_config(payload, config, "questions")
            if questions is not None and not isinstance(questions, dict):
                raise ValueError("decide requires `questions` as a non-empty object.")
            if not questions:
                questions = {"answer": _single_question(payload)}

            output_spec: Dict[str, Any] = {"modality": "decision", "questions": dict(questions)}

            truncate_raw = _input_or_config(payload, config, "truncate", default=None)
            if truncate_raw is not None:
                output_spec["truncate"] = _coerce_bool(truncate_raw)

            # `provider` comes from the node's own pin only (the editor's decision-provider
            # picker): `effectConfig.provider` is the text runtime of llm_call-style nodes,
            # never a decision selector. A `provider/model` handle in `model` still names its
            # own provider (AbstractCore splits it).
            provider = _nonempty_str(_dict_input(payload).get("provider"))
            model = _nonempty_str(_input_or_config(payload, config, "model"))
            if provider:
                output_spec["provider"] = provider.strip().lower()
            if model:
                output_spec["model"] = model

            pending: Dict[str, Any] = {
                "type": "llm_call",
                "prompt": state,
                "system_prompt": "",
                "tools": [],
                "params": {},
                "output": output_spec,
            }
            return {
                "answer": None,
                "choice": None,
                "confidence": None,
                "probabilities": None,
                "noul": None,
                "verdict": None,
                "score": None,
                "level": None,
                "answers": None,
                "decision": None,
                "model": None,
                "content": None,
                "success": None,
                "_pending_effect": pending,
            }

        return handler

    def _create_transcribe_audio_handler(data: Dict[str, Any], config: Dict[str, Any]):
        def handler(input_data: Any):
            payload = _dict_input(input_data)
            audio_ref = _input_or_config(payload, config, "audio_artifact", "artifact", "audio")
            output_spec: Dict[str, Any] = {"modality": "text", "task": "transcription"}
            for key in ("language", "prompt", "response_format", "format"):
                value = _input_or_config(payload, config, key)
                if isinstance(value, str) and value.strip():
                    output_spec[key] = value.strip()
            stt_provider = _nonempty_str(
                _input_or_config(payload, config, "stt_provider", "sttProvider", "provider_voice")
            )
            stt_model = _nonempty_str(
                _input_or_config(payload, config, "stt_model", "sttModel", "model_voice")
            )
            if stt_provider:
                output_spec["provider"] = stt_provider
            if stt_model:
                output_spec["model"] = stt_model
            temp = _coerce_float(_input_or_config(payload, config, "temperature"))
            if temp is not None:
                output_spec["temperature"] = temp
            media_item: Any = audio_ref
            if isinstance(audio_ref, str) and audio_ref.strip() and not audio_ref.startswith(("/", "~")):
                media_item = {"$artifact": audio_ref.strip(), "type": "audio"}
            pending: Dict[str, Any] = {
                "type": "llm_call",
                "prompt": str(output_spec.get("prompt") or "Transcribe this audio."),
                "system_prompt": "",
                "tools": [],
                "params": {},
                "media": [media_item] if media_item else [],
                "output": output_spec,
            }
            return {"text": "", "transcript_artifact": None, "success": None, "_pending_effect": pending}

        return handler

    def _create_listen_voice_handler(data: Dict[str, Any], config: Dict[str, Any]):
        def handler(input_data: Any):
            payload = _dict_input(input_data)
            prompt = str(_input_or_config(payload, config, "prompt", default="Speak now.") or "Speak now.")
            wait_key = str(_input_or_config(payload, config, "wait_key", "event_key", default="voice_input") or "voice_input")
            details: Dict[str, Any] = {"input_mode": "voice", "content_types": ["audio/wav", "audio/mpeg", "audio/webm"]}
            language = _input_or_config(payload, config, "language")
            if isinstance(language, str) and language.strip():
                details["language"] = language.strip()
            stt_provider = _nonempty_str(
                _input_or_config(payload, config, "stt_provider", "sttProvider", "provider_voice")
            )
            if stt_provider:
                details["provider"] = stt_provider
            stt_model = _nonempty_str(
                _input_or_config(payload, config, "stt_model", "sttModel", "model_voice")
            )
            if stt_model:
                details["model"] = stt_model
            max_duration_s = _coerce_float(_input_or_config(payload, config, "max_duration_s", "maxDurationS"))
            if max_duration_s is not None:
                details["max_duration_s"] = max_duration_s
            return {
                "audio_artifact": None,
                "text": "",
                "_pending_effect": {
                    "type": "wait_event",
                    "wait_key": wait_key,
                    "prompt": prompt,
                    "allow_free_text": True,
                    "details": details,
                },
            }

        return handler

    def _create_ask_user_handler(data: Dict[str, Any], config: Dict[str, Any]):
        def handler(input_data):
            prompt = input_data.get("prompt", "Please respond:") if isinstance(input_data, dict) else str(input_data)
            choices = input_data.get("choices", []) if isinstance(input_data, dict) else []
            allow_free_text = config.get("allowFreeText", True)

            question = input_data.get("question") if isinstance(input_data, dict) else None
            if question is None:
                # The node's configured question policy: the effect gets its own copy.
                question = _clone_default(config.get("question"))
            pending = {
                "type": "ask_user", "prompt": prompt, "choices": choices, "allow_free_text": allow_free_text,
            }
            if question is not None:
                pending["question"] = question
            return {
                "response": f"[User prompt: {prompt}]",
                "prompt": prompt,
                "choices": choices,
                "allow_free_text": allow_free_text,
                "_pending_effect": pending,
            }

        return handler

    def _create_answer_user_handler(data: Dict[str, Any], config: Dict[str, Any]):
        def handler(input_data):
            raw_message = input_data.get("message", "") if isinstance(input_data, dict) else input_data
            message = "" if raw_message is None else str(raw_message)
            raw_level = input_data.get("level") if isinstance(input_data, dict) else None
            level = str(raw_level).strip().lower() if isinstance(raw_level, str) else ""
            if level == "warn":
                level = "warning"
            if level == "info":
                level = "message"
            if level not in {"message", "warning", "error"}:
                level = "message"
            return {"message": message, "level": level, "_pending_effect": {"type": "answer_user", "message": message, "level": level}}

        return handler

    def _create_llm_call_handler(data: Dict[str, Any], config: Dict[str, Any]):
        provider_default = config.get("provider", "")
        model_default = config.get("model", "")
        temperature = config.get("temperature", 0.7)
        seed_default = config.get("seed", -1)
        thinking_default = config.get("thinking")
        speculation_default = config.get("speculation")
        tools_default_raw = config.get("tools")
        include_context_cfg = config.get("include_context")
        if include_context_cfg is None:
            include_context_cfg = config.get("use_context")
        include_context_default = _coerce_bool(include_context_cfg) if include_context_cfg is not None else False

        max_input_tokens_default = config.get("max_input_tokens")
        if max_input_tokens_default is None:
            max_input_tokens_default = config.get("maxInputTokens")

        max_output_tokens_default = config.get("max_output_tokens")
        if max_output_tokens_default is None:
            max_output_tokens_default = config.get("maxOutputTokens")

        output_default_marker = object()
        output_default = config.get("output", output_default_marker)
        if output_default is output_default_marker:
            output_default = config.get("outputs", output_default_marker)

        structured_output_fallback_cfg = config.get("structured_output_fallback")
        structured_output_fallback_default = (
            _coerce_bool(structured_output_fallback_cfg) if structured_output_fallback_cfg is not None else False
        )

        # Tool definitions (ToolSpecs) are required for tool calling. In the visual editor we
        # store tools as a portable `string[]` allowlist; at execution time we translate to
        # strict ToolSpecs `{name, description, parameters}` expected by AbstractCore.
        def _strip_tool_spec(raw: Any) -> Optional[Dict[str, Any]]:
            if not isinstance(raw, dict):
                return None
            name = raw.get("name")
            if not isinstance(name, str) or not name.strip():
                return None
            desc = raw.get("description")
            params = raw.get("parameters")
            out: Dict[str, Any] = {
                "name": name.strip(),
                "description": str(desc or ""),
                "parameters": dict(params) if isinstance(params, dict) else {},
            }
            return out

        def _normalize_tool_names(raw: Any) -> list[str]:
            if not isinstance(raw, list):
                return []
            out: list[str] = []
            for t in raw:
                if isinstance(t, str) and t.strip():
                    out.append(t.strip())
            return out

        # Precompute a best-effort "available ToolSpecs by name" map so we can turn tool names
        # into ToolSpecs without going through the web backend.
        tool_specs_by_name: Dict[str, Dict[str, Any]] = {}
        try:
            from abstractruntime.integrations.abstractcore.default_tools import list_default_tool_specs

            base_specs = list_default_tool_specs()
            if not isinstance(base_specs, list):
                base_specs = []
            for s in base_specs:
                stripped = _strip_tool_spec(s)
                if stripped is not None:
                    tool_specs_by_name[stripped["name"]] = stripped
        except Exception:
            pass

        # Optional schema-only runtime tools (used by AbstractAgent). These are useful for
        # "state machine" autonomy where the graph can route tool-like requests to effect nodes.
        try:
            from abstractagent.logic.builtins import (  # type: ignore
                ASK_USER_TOOL,
                COMPACT_MEMORY_TOOL,
                INSPECT_VARS_TOOL,
                RECALL_MEMORY_TOOL,
                REMEMBER_TOOL,
            )

            builtin_defs = [ASK_USER_TOOL, RECALL_MEMORY_TOOL, INSPECT_VARS_TOOL, REMEMBER_TOOL, COMPACT_MEMORY_TOOL]
            for tool_def in builtin_defs:
                try:
                    d = tool_def.to_dict()
                except Exception:
                    d = None
                stripped = _strip_tool_spec(d)
                if stripped is not None and stripped["name"] not in tool_specs_by_name:
                    tool_specs_by_name[stripped["name"]] = stripped
        except Exception:
            pass

        def _normalize_tools(raw: Any) -> list[Dict[str, Any]]:
            # Already ToolSpecs (from pins): accept and strip UI-only fields.
            if isinstance(raw, list) and raw and all(isinstance(x, dict) for x in raw):
                out: list[Dict[str, Any]] = []
                for x in raw:
                    stripped = _strip_tool_spec(x)
                    if stripped is not None:
                        # `parameters` may still hold objects of the node's configured specs.
                        out.append(deepcopy(stripped))
                return out

            # Tool names (portable representation): resolve against known tool specs.
            names = _normalize_tool_names(raw)
            out: list[Dict[str, Any]] = []
            for name in names:
                spec = tool_specs_by_name.get(name)
                if spec is not None:
                    # The known specs belong to the compiled workflow: the call gets its own copy.
                    out.append(deepcopy(spec))
            return out

        def _normalize_response_schema(raw: Any) -> Optional[Dict[str, Any]]:
            """Normalize a structured-output schema input into a JSON Schema dict.

            Supported inputs (best-effort):
            - JSON Schema dict: {"type":"object","properties":{...}, ...}
            - LMStudio/OpenAI-style wrapper: {"type":"json_schema","json_schema": {"schema": {...}}}
            """
            if raw is None:
                return None

            schema: Optional[Dict[str, Any]] = None
            if isinstance(raw, dict):
                # Wrapper form (OpenAI "response_format": {type:"json_schema", json_schema:{schema:{...}}})
                if raw.get("type") == "json_schema" and isinstance(raw.get("json_schema"), dict):
                    inner = raw.get("json_schema")
                    if isinstance(inner, dict) and isinstance(inner.get("schema"), dict):
                        schema = dict(inner.get("schema") or {})
                else:
                    # Plain JSON Schema dict
                    schema = dict(raw)

            if not isinstance(schema, dict) or not schema:
                return None

            # Resolve stable schema refs (no silent fallback).
            ref = schema.get("$ref")
            if isinstance(ref, str) and ref.strip().startswith("abstractsemantics:"):
                try:
                    from abstractsemantics import resolve_schema_ref  # type: ignore
                except Exception as e:
                    import sys

                    raise RuntimeError(
                        "Structured-output schema ref requires `abstractsemantics` to be installed in the same "
                        f"Python environment as the runtime/gateway (cannot resolve $ref={ref!r}). "
                        f"Current python: {sys.executable}. Install with: `pip install abstractsemantics`."
                    ) from e
                resolved = resolve_schema_ref(schema)
                if isinstance(resolved, dict) and resolved:
                    return resolved
                raise RuntimeError(f"Unknown structured-output schema ref: {ref}")

            return schema

        def _normalize_thinking(raw: Any) -> Any:
            if isinstance(raw, bool):
                return raw
            if isinstance(raw, str):
                clean = raw.strip()
                return clean or None
            return None

        def handler(input_data):
            if isinstance(input_data, dict):
                raw_prompt = input_data.get("prompt")
                prompt = "" if raw_prompt is None else str(raw_prompt)
            else:
                prompt = str(input_data)
            system = input_data.get("system", "") if isinstance(input_data, dict) else ""

            tools_specified = isinstance(input_data, dict) and "tools" in input_data
            tools_raw = input_data.get("tools") if isinstance(input_data, dict) else None
            tools = _normalize_tools(tools_raw) if tools_specified else []
            if not tools_specified:
                tools = _normalize_tools(tools_default_raw)

            include_context_specified = isinstance(input_data, dict) and (
                "include_context" in input_data or "use_context" in input_data
            )
            if include_context_specified:
                raw_inc = (
                    input_data.get("include_context")
                    if isinstance(input_data, dict) and "include_context" in input_data
                    else input_data.get("use_context") if isinstance(input_data, dict) else None
                )
                include_context_value = _coerce_bool(raw_inc)
            else:
                include_context_value = include_context_default

            max_input_tokens_value: Optional[int] = None
            raw_max_in: Any = None
            if isinstance(input_data, dict):
                if "max_in_tokens" in input_data:
                    raw_max_in = input_data.get("max_in_tokens")
                elif "max_input_tokens" in input_data:
                    raw_max_in = input_data.get("max_input_tokens")
                elif "maxInputTokens" in input_data:
                    raw_max_in = input_data.get("maxInputTokens")
            if raw_max_in is None:
                raw_max_in = max_input_tokens_default

            try:
                if raw_max_in is not None and not isinstance(raw_max_in, bool):
                    parsed = int(raw_max_in)
                    if parsed > 0:
                        max_input_tokens_value = parsed
            except Exception:
                max_input_tokens_value = None

            max_output_tokens_value: Optional[int] = None
            raw_max_out: Any = None
            if isinstance(input_data, dict):
                if "max_out_tokens" in input_data:
                    raw_max_out = input_data.get("max_out_tokens")
                elif "max_output_tokens" in input_data:
                    raw_max_out = input_data.get("max_output_tokens")
                elif "maxOutputTokens" in input_data:
                    raw_max_out = input_data.get("maxOutputTokens")
            if raw_max_out is None:
                raw_max_out = max_output_tokens_default
            try:
                if raw_max_out is not None and not isinstance(raw_max_out, bool):
                    parsed = int(raw_max_out)
                    if parsed > 0:
                        max_output_tokens_value = parsed
            except Exception:
                max_output_tokens_value = None

            provider = (
                input_data.get("provider")
                if isinstance(input_data, dict) and isinstance(input_data.get("provider"), str)
                else input_data.get("provider_text")
                if isinstance(input_data, dict) and isinstance(input_data.get("provider_text"), str)
                else provider_default
            )
            model = (
                input_data.get("model")
                if isinstance(input_data, dict) and isinstance(input_data.get("model"), str)
                else input_data.get("model_text")
                if isinstance(input_data, dict) and isinstance(input_data.get("model_text"), str)
                else model_default
            )

            # Allow pins to override sampling params.
            temperature_value = temperature
            if isinstance(input_data, dict) and "temperature" in input_data:
                raw_temp = input_data.get("temperature")
                try:
                    if raw_temp is not None and not isinstance(raw_temp, bool):
                        temperature_value = float(raw_temp)
                except Exception:
                    pass

            seed_value_raw: Any = seed_default
            if isinstance(input_data, dict) and "seed" in input_data:
                seed_value_raw = input_data.get("seed")
            seed_value = -1
            try:
                if seed_value_raw is not None and not isinstance(seed_value_raw, bool):
                    seed_value = int(seed_value_raw)
            except Exception:
                seed_value = -1

            thinking_raw: Any = thinking_default
            if isinstance(input_data, dict) and "thinking" in input_data:
                thinking_raw = input_data.get("thinking")
            thinking_value = _normalize_thinking(thinking_raw)

            params: Dict[str, Any] = {"temperature": float(temperature_value)}
            if seed_value >= 0:
                params["seed"] = seed_value
            if thinking_value is not None:
                params["thinking"] = thinking_value
            speculation = input_data.get("speculation") if isinstance(input_data, dict) else None
            if speculation is None:
                speculation = speculation_default
            if speculation is not None:
                params["speculation"] = deepcopy(speculation)
            if isinstance(max_output_tokens_value, int) and max_output_tokens_value > 0:
                params["max_output_tokens"] = int(max_output_tokens_value)
            if isinstance(input_data, dict) and "prompt_cache_binding" in input_data:
                binding = input_data.get("prompt_cache_binding")
                if isinstance(binding, dict) and binding:
                    params["prompt_cache_binding"] = dict(binding)
                elif isinstance(binding, str) and binding.strip():
                    params["prompt_cache_binding"] = binding.strip()

            output_specified = False
            output_request: Any = None
            if isinstance(input_data, dict):
                if "output" in input_data:
                    output_request = input_data.get("output")
                    output_specified = True
                elif "outputs" in input_data:
                    output_request = input_data.get("outputs")
                    output_specified = True
            if not output_specified and output_default is not output_default_marker:
                # The node's configured output request: the call gets its own copy.
                output_request = _clone_default(output_default)
                output_specified = True

            # Memory-source access pins (467): pass through for compiler/runtime pre-call scheduling.
            #
            # NOTE: we intentionally keep values JSON-safe and mostly unmodified here.
            # The compiler layer applies policy defaults/clamping and maps these into
            # MEMORY_* effects or LLM params as needed.
            mem_cfg: Dict[str, Any] = {}
            if isinstance(input_data, dict):
                # v0: memory object pin (preferred). Expand into legacy per-pin keys so
                # the compiler/runtime logic remains backward compatible.
                mem_obj = input_data.get("memory")
                if isinstance(mem_obj, dict):
                    for bool_key in (
                        "use_session_attachments",
                        "use_span_memory",
                        "use_semantic_search",
                        "use_kg_memory",
                    ):
                        if bool_key in input_data:
                            continue
                        if bool_key in mem_obj and mem_obj.get(bool_key) is not None:
                            mem_cfg[bool_key] = _coerce_bool(mem_obj.get(bool_key))

                    for raw_key in (
                        "memory_query",
                        "memory_scope",
                        "recall_level",
                        "max_span_messages",
                        "kg_max_input_tokens",
                        "kg_limit",
                        "kg_min_score",
                    ):
                        if raw_key in input_data:
                            continue
                        if raw_key in mem_obj and mem_obj.get(raw_key) is not None:
                            mem_cfg[raw_key] = mem_obj.get(raw_key)

                for bool_key in (
                    "use_session_attachments",
                    "use_span_memory",
                    "use_semantic_search",
                    "use_kg_memory",
                ):
                    if bool_key in input_data:
                        mem_cfg[bool_key] = _coerce_bool(input_data.get(bool_key))

                for raw_key in (
                    "memory_query",
                    "memory_scope",
                    "recall_level",
                    "max_span_messages",
                    "kg_max_input_tokens",
                    "kg_limit",
                    "kg_min_score",
                ):
                    if raw_key in input_data:
                        mem_cfg[raw_key] = input_data.get(raw_key)

            response_schema = None
            if isinstance(input_data, dict) and ("resp_schema" in input_data or "response_schema" in input_data):
                response_schema = _normalize_response_schema(
                    input_data.get("resp_schema")
                    if "resp_schema" in input_data
                    else input_data.get("response_schema")
                )

            def _attach_response_schema(pending_effect: Dict[str, Any]) -> None:
                if not isinstance(response_schema, dict) or not response_schema:
                    return
                pending_effect["response_schema"] = response_schema
                # Name is optional; AbstractRuntime will fall back to a safe default.
                pending_effect["response_schema_name"] = "LLM_StructuredOutput"
                if structured_output_fallback_default:
                    pending_effect["structured_output_fallback"] = True

            if not provider and not model:
                pending_auto: Dict[str, Any] = {
                    "type": "llm_call",
                    "prompt": prompt,
                    "system_prompt": system,
                    "tools": tools,
                    "params": dict(params),
                    "include_context": include_context_value,
                    **mem_cfg,
                }
                # turn_id passthrough (entity brain lane): the diary-capture
                # wrap needs it for replay-safe book writes.
                _tid0 = input_data.get("turn_id") if isinstance(input_data, dict) else None
                if isinstance(_tid0, str) and _tid0.strip():
                    pending_auto["turn_id"] = _tid0.strip()
                if output_specified:
                    pending_auto["output"] = output_request
                _attach_response_schema(pending_auto)
                return {
                    "response": "",
                    "_pending_effect": pending_auto,
                }

            if not provider or not model:
                # PARTIAL OVERRIDE IS VALID (2026-06-10 preflight ruling:
                # "provider and model are independently optional in the LLM
                # effect handler; connected pins resolve at runtime" — the
                # model-pool-through-loop-item pattern wires model with
                # provider blank). The old both-or-neither branch built the
                # pending effect with NEITHER key, so a model-only override
                # SILENTLY executed on the gateway default model — a workflow
                # that runs and lies (flow's adversary, commons c884). Forward
                # whichever key is present; the absent one resolves from
                # run/gateway defaults exactly like the Agent node handler.
                pending_partial: Dict[str, Any] = {
                    "type": "llm_call",
                    "prompt": prompt,
                    "system_prompt": system,
                    "tools": tools,
                    "params": dict(params),
                    "include_context": include_context_value,
                    **mem_cfg,
                }
                # turn_id passthrough (entity brain lane): on an ENTITY runtime
                # the LLM handler's diary-capture wrap needs the turn id to make
                # book writes replay-safe; an election without it fails loudly.
                _tid = input_data.get("turn_id") if isinstance(input_data, dict) else None
                if isinstance(_tid, str) and _tid.strip():
                    pending_partial["turn_id"] = _tid.strip()
                if provider:
                    pending_partial["provider"] = provider
                if model:
                    pending_partial["model"] = model
                if output_specified:
                    pending_partial["output"] = output_request
                _attach_response_schema(pending_partial)
                return {
                    "response": "",
                    "_pending_effect": pending_partial,
                }

            pending: Dict[str, Any] = {
                "type": "llm_call",
                "prompt": prompt,
                "system_prompt": system,
                "tools": tools,
                "params": dict(params),
                "provider": provider,
                "model": model,
                "include_context": include_context_value,
                **mem_cfg,
            }
            # turn_id passthrough (entity brain lane): see pending_partial note.
            _tid2 = input_data.get("turn_id") if isinstance(input_data, dict) else None
            if isinstance(_tid2, str) and _tid2.strip():
                pending["turn_id"] = _tid2.strip()
            if output_specified:
                pending["output"] = output_request
            if isinstance(max_input_tokens_value, int) and max_input_tokens_value > 0:
                pending["max_input_tokens"] = int(max_input_tokens_value)
            _attach_response_schema(pending)

            # Optional explicit context pin: if provided, context.messages overrides inherited run context messages.
            context_msgs: list[Dict[str, Any]] = []
            context_media_override: Optional[list[Any]] = None
            if isinstance(input_data, dict):
                context_raw = input_data.get("context")
                context_raw = context_raw if isinstance(context_raw, dict) else {}
                raw_msgs = context_raw.get("messages")
                if isinstance(raw_msgs, list):
                    context_msgs = [dict(m) for m in raw_msgs if isinstance(m, dict)]
                # Attachments are passed as `context.attachments` and mapped into `payload.media`
                # for the underlying LLM_CALL effect. This keeps the durable context object portable
                # while letting LLM execution consume media in a single, flat field.
                if "attachments" in context_raw:
                    raw_attachments = context_raw.get("attachments")
                    if isinstance(raw_attachments, list):
                        cleaned: list[Any] = []
                        for a in raw_attachments:
                            if isinstance(a, dict):
                                cleaned.append(dict(a))
                            elif isinstance(a, str) and a.strip():
                                cleaned.append(a.strip())
                        # Preserve explicit empty list (means "no attachments for this call").
                        context_media_override = cleaned
            if context_media_override is not None:
                pending["media"] = context_media_override
            if context_msgs:
                messages = list(context_msgs)
                sys_text = str(system or "").strip() if isinstance(system, str) else ""
                if sys_text:
                    insert_at = 0
                    while insert_at < len(messages):
                        if messages[insert_at].get("role") != "system":
                            break
                        insert_at += 1
                    messages.insert(insert_at, {"role": "system", "content": sys_text})
                messages.append({"role": "user", "content": str(prompt or "")})

                if isinstance(max_input_tokens_value, int) and max_input_tokens_value > 0:
                    try:
                        from abstractruntime.memory.token_budget import (
                            trim_messages_to_max_input_tokens,
                        )

                        messages = trim_messages_to_max_input_tokens(
                            messages,
                            max_input_tokens=int(max_input_tokens_value),
                            model=model if isinstance(model, str) else None,
                        )
                    except Exception:
                        pass

                pending["messages"] = messages
                pending.pop("prompt", None)
                pending.pop("system_prompt", None)

            return {
                "response": None,
                "_pending_effect": pending,
            }

        return handler

    def _create_model_catalog_handler(data: Dict[str, Any]):
        cfg = data.get("modelCatalogConfig", {}) if isinstance(data, dict) else {}
        cfg = dict(cfg) if isinstance(cfg, dict) else {}

        allowed_providers_default = cfg.get("allowedProviders")
        allowed_models_default = cfg.get("allowedModels")
        index_default = cfg.get("index", 0)

        def _as_str_list(raw: Any) -> list[str]:
            if not isinstance(raw, list):
                return []
            out: list[str] = []
            for x in raw:
                if isinstance(x, str) and x.strip():
                    out.append(x.strip())
            return out

        def handler(input_data: Any):
            # Allow pin-based overrides (data edges) while keeping node config as defaults.
            allowed_providers = _as_str_list(
                input_data.get("allowed_providers") if isinstance(input_data, dict) else None
            ) or _as_str_list(allowed_providers_default)
            allowed_models = _as_str_list(
                input_data.get("allowed_models") if isinstance(input_data, dict) else None
            ) or _as_str_list(allowed_models_default)

            idx_raw = input_data.get("index") if isinstance(input_data, dict) else None
            try:
                idx = int(idx_raw) if idx_raw is not None else int(index_default or 0)
            except Exception:
                idx = 0
            if idx < 0:
                idx = 0

            try:
                from abstractcore.providers.registry import get_all_providers_with_models, get_available_models_for_provider
            except Exception:
                return {"providers": [], "models": [], "pair": None, "provider": "", "model": ""}

            providers_meta = get_all_providers_with_models(include_models=False)
            available_providers: list[str] = []
            for p in providers_meta:
                if not isinstance(p, dict):
                    continue
                if p.get("status") != "available":
                    continue
                name = p.get("name")
                if isinstance(name, str) and name.strip():
                    available_providers.append(name.strip())

            if allowed_providers:
                allow = {x.lower(): x for x in allowed_providers}
                available_providers = [p for p in available_providers if p.lower() in allow]

            pairs: list[dict[str, str]] = []
            model_ids: list[str] = []

            allow_models_norm = {m.strip() for m in allowed_models if isinstance(m, str) and m.strip()}

            for provider in available_providers:
                try:
                    models = get_available_models_for_provider(provider)
                except Exception:
                    models = []
                if not isinstance(models, list):
                    models = []
                for m in models:
                    if not isinstance(m, str) or not m.strip():
                        continue
                    model = m.strip()
                    mid = f"{provider}/{model}"
                    if allow_models_norm:
                        # Accept either full ids or raw model names.
                        if mid not in allow_models_norm and model not in allow_models_norm:
                            continue
                    pairs.append({"provider": provider, "model": model, "id": mid})
                    model_ids.append(mid)

            selected = pairs[idx] if pairs and idx < len(pairs) else (pairs[0] if pairs else None)
            return {
                "providers": available_providers,
                "models": model_ids,
                "pair": selected,
                "provider": selected.get("provider", "") if isinstance(selected, dict) else "",
                "model": selected.get("model", "") if isinstance(selected, dict) else "",
            }

        return handler

    def _create_provider_catalog_handler(data: Dict[str, Any]):
        def _as_str_list(raw: Any) -> list[str]:
            if not isinstance(raw, list):
                return []
            out: list[str] = []
            for x in raw:
                if isinstance(x, str) and x.strip():
                    out.append(x.strip())
            return out

        def handler(input_data: Any):
            allowed_providers = _as_str_list(
                input_data.get("allowed_providers") if isinstance(input_data, dict) else None
            )

            try:
                from abstractcore.providers.registry import get_all_providers_with_models
            except Exception:
                return {"providers": []}

            providers_meta = get_all_providers_with_models(include_models=False)
            available: list[str] = []
            for p in providers_meta:
                if not isinstance(p, dict):
                    continue
                if p.get("status") != "available":
                    continue
                name = p.get("name")
                if isinstance(name, str) and name.strip():
                    available.append(name.strip())

            if allowed_providers:
                allow = {x.lower() for x in allowed_providers}
                available = [p for p in available if p.lower() in allow]

            return {"providers": available}

        return handler

    def _create_provider_models_handler(data: Dict[str, Any]):
        cfg = data.get("providerModelsConfig", {}) if isinstance(data, dict) else {}
        cfg = dict(cfg) if isinstance(cfg, dict) else {}

        def _as_str_list(raw: Any) -> list[str]:
            if not isinstance(raw, list):
                return []
            out: list[str] = []
            for x in raw:
                if isinstance(x, str) and x.strip():
                    out.append(x.strip())
            return out

        def _route_filter_from(raw: Any) -> Any:
            if raw is None:
                return None
            if isinstance(raw, str):
                clean = raw.strip()
                return clean or None
            if isinstance(raw, (list, tuple, set)):
                out = [str(x).strip() for x in raw if str(x).strip()]
                return out or None
            return None

        def handler(input_data: Any):
            provider = None
            if isinstance(input_data, dict) and isinstance(input_data.get("provider"), str):
                provider = input_data.get("provider")
            if not provider and isinstance(cfg.get("provider"), str):
                provider = cfg.get("provider")

            provider = str(provider or "").strip()
            if not provider:
                return {"provider": "", "models": []}

            allowed_models = _as_str_list(
                input_data.get("allowed_models") if isinstance(input_data, dict) else None
            )
            if not allowed_models:
                # Optional allowlist from node config when the pin isn't connected.
                allowed_models = _as_str_list(cfg.get("allowedModels")) or _as_str_list(cfg.get("allowed_models"))
            allow = {m for m in allowed_models if m}

            capability_routes = None
            if isinstance(input_data, dict):
                capability_routes = _route_filter_from(input_data.get("capability_route"))
                if capability_routes is None:
                    capability_routes = _route_filter_from(input_data.get("capability_routes"))
            if capability_routes is None:
                capability_routes = (
                    _route_filter_from(cfg.get("capabilityRoute"))
                    or _route_filter_from(cfg.get("capability_route"))
                    or _route_filter_from(cfg.get("capabilityRoutes"))
                    or _route_filter_from(cfg.get("capability_routes"))
                )

            try:
                from abstractcore.providers.registry import get_available_models_for_provider
            except Exception:
                return {"provider": provider, "models": []}

            try:
                models = get_available_models_for_provider(provider)
            except Exception:
                models = []
            if not isinstance(models, list):
                models = []

            if capability_routes:
                try:
                    from abstractcore.providers.model_capabilities import filter_models_by_capabilities

                    models = filter_models_by_capabilities(models, capability_routes=capability_routes)
                except Exception as e:
                    return {"provider": provider, "models": [], "error": f"Invalid capability_route filter: {e}"}

            out: list[str] = []
            for m in models:
                if not isinstance(m, str) or not m.strip():
                    continue
                name = m.strip()
                mid = f"{provider}/{name}"
                if allow and (name not in allow and mid not in allow):
                    continue
                out.append(name)

            return {"provider": provider, "models": out}

        return handler

    def _create_wait_until_handler(data: Dict[str, Any], config: Dict[str, Any]):
        from datetime import datetime as _dt, timedelta, timezone

        duration_type = config.get("durationType", "seconds")

        def handler(input_data):
            duration = input_data.get("duration", 0) if isinstance(input_data, dict) else 0

            try:
                amount = float(duration)
            except (TypeError, ValueError):
                amount = 0

            now = _dt.now(timezone.utc)
            if duration_type == "timestamp":
                until = str(duration or "")
            elif duration_type == "minutes":
                until = (now + timedelta(minutes=amount)).isoformat()
            elif duration_type == "hours":
                until = (now + timedelta(hours=amount)).isoformat()
            else:
                until = (now + timedelta(seconds=amount)).isoformat()

            return {"_pending_effect": {"type": "wait_until", "until": until}}

        return handler

    def _create_wait_event_handler(data: Dict[str, Any], config: Dict[str, Any]):
        def handler(input_data):
            # `wait_event` is a durable pause that waits for an external signal.
            #
            # Input shape (best-effort):
            # - event_key: str (required; defaults to "default" for backward-compat)
            # - prompt: str (optional; enables human-in-the-loop UX for EVENT waits)
            # - choices: list[str] (optional)
            # - allow_free_text: bool (optional; default True)
            #
            # NOTE: The compiler will wrap `_pending_effect` into an AbstractRuntime Effect payload.
            event_key = input_data.get("event_key", "default") if isinstance(input_data, dict) else str(input_data)
            prompt = None
            choices = None
            allow_free_text = True
            if isinstance(input_data, dict):
                p = input_data.get("prompt")
                if isinstance(p, str) and p.strip():
                    prompt = p
                ch = input_data.get("choices")
                if isinstance(ch, list):
                    # Keep choices JSON-safe and predictable.
                    choices = [str(c) for c in ch if isinstance(c, str) and str(c).strip()]
                aft = input_data.get("allow_free_text")
                if aft is None:
                    aft = input_data.get("allowFreeText")
                if aft is not None:
                    allow_free_text = bool(aft)
 
            pending: Dict[str, Any] = {"type": "wait_event", "wait_key": event_key}
            if prompt is not None:
                pending["prompt"] = prompt
            if isinstance(choices, list):
                pending["choices"] = choices
            # Always include allow_free_text so hosts can render consistent UX.
            pending["allow_free_text"] = allow_free_text
            # Deadline forwarding (the bounded-park primitive): the runtime's
            # WAIT_EVENT accepts payload.until — an event resume wins before
            # the deadline; past it the tick resumes {"timed_out": true}.
            # The visual lane used to DROP it (entity-life adversary P0: a
            # run could park forever over an already-appended envelope).
            # `until` = ISO datetime; `timeout_s` = convenience seconds.
            if isinstance(input_data, dict):
                until_raw = input_data.get("until")
                if isinstance(until_raw, str) and until_raw.strip():
                    pending["until"] = until_raw.strip()
                else:
                    t_raw = input_data.get("timeout_s")
                    try:
                        t_s = float(t_raw) if t_raw is not None and not isinstance(t_raw, bool) else 0.0
                    except Exception:
                        t_s = 0.0
                    if t_s > 0:
                        from datetime import datetime, timedelta, timezone

                        pending["until"] = (
                            datetime.now(timezone.utc) + timedelta(seconds=t_s)
                        ).isoformat()
                dt_raw = input_data.get("details")
                if isinstance(dt_raw, dict) and dt_raw:
                    pending["details"] = dt_raw
            return {
                "event_data": {},
                "event_key": event_key,
                "_pending_effect": pending,
            }

        return handler

    def _create_memory_note_handler(data: Dict[str, Any], config: Dict[str, Any]):
        def handler(input_data):
            content = input_data.get("content", "") if isinstance(input_data, dict) else str(input_data)
            tags = input_data.get("tags") if isinstance(input_data, dict) else None
            sources = input_data.get("sources") if isinstance(input_data, dict) else None
            location = input_data.get("location") if isinstance(input_data, dict) else None
            scope = input_data.get("scope") if isinstance(input_data, dict) else None

            pending: Dict[str, Any] = {"type": "memory_note", "note": content, "tags": tags if isinstance(tags, dict) else {}}
            if isinstance(sources, dict):
                pending["sources"] = sources
            if isinstance(location, str) and location.strip():
                pending["location"] = location.strip()
            if isinstance(scope, str) and scope.strip():
                pending["scope"] = scope.strip()

            keep_in_context_specified = isinstance(input_data, dict) and (
                "keep_in_context" in input_data or "keepInContext" in input_data
            )
            if keep_in_context_specified:
                raw_keep = (
                    input_data.get("keep_in_context")
                    if isinstance(input_data, dict) and "keep_in_context" in input_data
                    else input_data.get("keepInContext") if isinstance(input_data, dict) else None
                )
                keep_in_context = _coerce_bool(raw_keep)
            else:
                # Visual-editor config (checkbox) default.
                keep_cfg = None
                if isinstance(config, dict):
                    keep_cfg = config.get("keep_in_context")
                    if keep_cfg is None:
                        keep_cfg = config.get("keepInContext")
                keep_in_context = _coerce_bool(keep_cfg)
            if keep_in_context:
                pending["keep_in_context"] = True

            return {"note_id": None, "_pending_effect": pending}

        return handler

    def _create_memory_query_handler(data: Dict[str, Any], config: Dict[str, Any]):
        def handler(input_data):
            query = input_data.get("query", "") if isinstance(input_data, dict) else str(input_data)
            limit = input_data.get("limit", 10) if isinstance(input_data, dict) else 10
            recall_level = input_data.get("recall_level") if isinstance(input_data, dict) else None
            tags = input_data.get("tags") if isinstance(input_data, dict) else None
            tags_mode = input_data.get("tags_mode") if isinstance(input_data, dict) else None
            usernames = input_data.get("usernames") if isinstance(input_data, dict) else None
            locations = input_data.get("locations") if isinstance(input_data, dict) else None
            since = input_data.get("since") if isinstance(input_data, dict) else None
            until = input_data.get("until") if isinstance(input_data, dict) else None
            scope = input_data.get("scope") if isinstance(input_data, dict) else None
            try:
                limit_int = int(limit) if limit is not None else 10
            except Exception:
                limit_int = 10

            pending: Dict[str, Any] = {"type": "memory_query", "query": query, "limit_spans": limit_int, "return": "both"}
            if isinstance(recall_level, str) and recall_level.strip():
                pending["recall_level"] = recall_level.strip()
            if isinstance(tags, dict):
                pending["tags"] = tags
            if isinstance(tags_mode, str) and tags_mode.strip():
                pending["tags_mode"] = tags_mode.strip()
            if isinstance(usernames, list):
                pending["usernames"] = [str(x).strip() for x in usernames if isinstance(x, str) and str(x).strip()]
            if isinstance(locations, list):
                pending["locations"] = [str(x).strip() for x in locations if isinstance(x, str) and str(x).strip()]
            if since is not None:
                pending["since"] = since
            if until is not None:
                pending["until"] = until
            if isinstance(scope, str) and scope.strip():
                pending["scope"] = scope.strip()

            return {"results": [], "rendered": "", "_pending_effect": pending}

        return handler

    def _create_memory_kg_assert_handler(data: Dict[str, Any], config: Dict[str, Any]):
        def _normalize_assertions(raw: Any) -> list[Dict[str, Any]]:
            if raw is None:
                return []
            if isinstance(raw, dict):
                return [dict(raw)]
            if isinstance(raw, list):
                out: list[Dict[str, Any]] = []
                for x in raw:
                    if isinstance(x, dict):
                        out.append(dict(x))
                return out
            return []

        def handler(input_data):
            payload = input_data if isinstance(input_data, dict) else {}
            assertions_raw = payload.get("assertions")
            if assertions_raw is None:
                assertions_raw = payload.get("triples")
            if assertions_raw is None:
                assertions_raw = payload.get("items")

            assertions = _normalize_assertions(assertions_raw)

            pending: Dict[str, Any] = {"type": "memory_kg_assert", "assertions": assertions}
            scope = payload.get("scope")
            if isinstance(scope, str) and scope.strip():
                pending["scope"] = scope.strip()
            owner_id = payload.get("owner_id")
            if isinstance(owner_id, str) and owner_id.strip():
                pending["owner_id"] = owner_id.strip()
            span_id = payload.get("span_id")
            if isinstance(span_id, str) and span_id.strip():
                pending["span_id"] = span_id.strip()
            attributes_defaults = payload.get("attributes_defaults")
            if isinstance(attributes_defaults, dict) and attributes_defaults:
                pending["attributes_defaults"] = dict(attributes_defaults)
            allow_custom = payload.get("allow_custom_predicates")
            if isinstance(allow_custom, bool):
                pending["allow_custom_predicates"] = bool(allow_custom)

            return {"assertion_ids": [], "count": 0, "_pending_effect": pending}

        return handler

    def _create_memory_kg_query_handler(data: Dict[str, Any], config: Dict[str, Any]):
        def handler(input_data):
            payload = input_data if isinstance(input_data, dict) else {}
            pending: Dict[str, Any] = {"type": "memory_kg_query"}

            for k in (
                "subject",
                "predicate",
                "object",
                "recall_level",
                "scope",
                "owner_id",
                "since",
                "until",
                "active_at",
                "query_text",
                "order",
                # Optional packetization / packing controls (Active Memory mapping).
                "model",
            ):
                v = payload.get(k)
                if isinstance(v, str) and v.strip():
                    pending[k] = v.strip()

            max_input_tokens = payload.get("max_input_tokens")
            if max_input_tokens is None:
                max_input_tokens = payload.get("max_in_tokens")
            if max_input_tokens is not None and not isinstance(max_input_tokens, bool):
                try:
                    pending["max_input_tokens"] = int(float(max_input_tokens))
                except Exception:
                    pass

            min_score = payload.get("min_score")
            if min_score is not None and not isinstance(min_score, bool):
                try:
                    pending["min_score"] = float(min_score)
                except Exception:
                    pass

            limit = payload.get("limit")
            if limit is not None and not isinstance(limit, bool):
                try:
                    pending["limit"] = int(limit)
                except Exception:
                    pass

            return {"items": [], "count": 0, "_pending_effect": pending}

        return handler

    def _create_memory_revise_handler(data: Dict[str, Any], config: Dict[str, Any]):
        from ..adapters.effect_adapter import memory_revise_payload

        def handler(input_data):
            pending: Dict[str, Any] = {"type": "memory_revise", **memory_revise_payload(input_data)}
            return {"assertion_ids": [], "applied": False, "_pending_effect": pending}

        return handler

    def _create_memory_kg_resolve_handler(data: Dict[str, Any], config: Dict[str, Any]):
        def handler(input_data):
            payload = input_data if isinstance(input_data, dict) else {}
            pending: Dict[str, Any] = {"type": "memory_kg_resolve"}

            for k in ("label", "expected_type", "recall_level", "scope", "owner_id"):
                v = payload.get(k)
                if isinstance(v, str) and v.strip():
                    pending[k] = v.strip()

            include_semantic = payload.get("include_semantic")
            if include_semantic is None:
                include_semantic = payload.get("includeSemantic")
            if isinstance(include_semantic, bool):
                pending["include_semantic"] = bool(include_semantic)

            min_score = payload.get("min_score")
            if min_score is None:
                min_score = payload.get("minScore")
            if min_score is not None and not isinstance(min_score, bool):
                try:
                    pending["min_score"] = float(min_score)
                except Exception:
                    pass

            max_candidates = payload.get("max_candidates")
            if max_candidates is None:
                max_candidates = payload.get("maxCandidates")
            if max_candidates is None:
                max_candidates = payload.get("limit")
            if max_candidates is not None and not isinstance(max_candidates, bool):
                try:
                    pending["max_candidates"] = int(float(max_candidates))
                except Exception:
                    pass

            return {"candidates": [], "count": 0, "_pending_effect": pending}

        return handler

    def _create_memory_tag_handler(data: Dict[str, Any], config: Dict[str, Any]):
        def handler(input_data):
            span_id = None
            tags: Dict[str, Any] = {}
            merge = None
            scope = None
            if isinstance(input_data, dict):
                span_id = input_data.get("span_id")
                if span_id is None:
                    span_id = input_data.get("spanId")
                raw_tags = input_data.get("tags")
                if isinstance(raw_tags, dict):
                    tags = raw_tags
                if "merge" in input_data:
                    merge = _coerce_bool(input_data.get("merge"))
                if isinstance(input_data.get("scope"), str):
                    scope = str(input_data.get("scope") or "").strip() or None

            pending: Dict[str, Any] = {"type": "memory_tag", "span_id": span_id, "tags": tags}
            if merge is not None:
                pending["merge"] = bool(merge)
            if scope is not None:
                pending["scope"] = scope
            return {"rendered": "", "success": False, "_pending_effect": pending}

        return handler

    def _create_memory_compact_handler(data: Dict[str, Any], config: Dict[str, Any]):
        def handler(input_data):
            preserve_recent = input_data.get("preserve_recent") if isinstance(input_data, dict) else None
            compression_mode = input_data.get("compression_mode") if isinstance(input_data, dict) else None
            focus = input_data.get("focus") if isinstance(input_data, dict) else None

            pending: Dict[str, Any] = {"type": "memory_compact"}
            if preserve_recent is not None:
                pending["preserve_recent"] = preserve_recent
            if isinstance(compression_mode, str) and compression_mode.strip():
                pending["compression_mode"] = compression_mode.strip()
            if isinstance(focus, str) and focus.strip():
                pending["focus"] = focus.strip()

            return {"span_id": None, "_pending_effect": pending}

        return handler

    def _create_memory_rehydrate_handler(data: Dict[str, Any], config: Dict[str, Any]):
        def handler(input_data):
            raw = input_data.get("span_ids") if isinstance(input_data, dict) else None
            if raw is None and isinstance(input_data, dict):
                raw = input_data.get("span_id")
            span_ids: list[Any] = []
            if isinstance(raw, list):
                span_ids = list(raw)
            elif raw is not None:
                span_ids = [raw]

            placement = input_data.get("placement") if isinstance(input_data, dict) else None
            placement_str = str(placement).strip() if isinstance(placement, str) else "after_summary"
            if placement_str not in {"after_summary", "after_system", "end"}:
                placement_str = "after_summary"

            max_messages = input_data.get("max_messages") if isinstance(input_data, dict) else None
            recall_level = input_data.get("recall_level") if isinstance(input_data, dict) else None

            pending: Dict[str, Any] = {"type": "memory_rehydrate", "span_ids": span_ids, "placement": placement_str}
            if max_messages is not None:
                pending["max_messages"] = max_messages
            if isinstance(recall_level, str) and recall_level.strip():
                pending["recall_level"] = recall_level.strip()
            return {"inserted": 0, "skipped": 0, "_pending_effect": pending}

        return handler

    def _create_handler(node_type: NodeType, data: Dict[str, Any], node_id: str = "") -> Any:
        # A node function is `handler(input_data)`: it gets its resolved input pins, nothing else.
        # One that reads the run's variables is `handler(input_data, run_vars)` and says so with
        # `@_reads_run_vars`; it never looks the run up. A list or object taken from `data` (the
        # node's configuration) is handed out as a copy (`_clone_default`), never as it is.
        type_str = node_type.value if isinstance(node_type, NodeType) else str(node_type)

        if type_str == "string_template":
            return _create_string_template_handler(data)

        if type_str == "get_var":
            return _create_get_var_handler(data)

        if type_str == "get_vars":
            return _create_get_vars_handler(data)

        if type_str == "get_context":
            return _create_get_context_handler(data)

        if type_str == "bool_var":
            return _create_bool_var_handler(data)

        if type_str == "var_decl":
            return _create_var_decl_handler(data)

        if type_str == "set_var":
            return _create_set_var_handler(data)

        if type_str == "concat":
            return _create_concat_handler(data)

        if type_str == "make_array":
            return _create_make_array_handler(data)

        if type_str == "array_concat":
            return _create_array_concat_handler(data)

        if type_str == "read_file":
            return _create_read_file_handler(data)

        if type_str == "write_file":
            return _create_write_file_handler(data)

        if type_str == "read_pdf":
            return _create_read_pdf_handler(data)

        if type_str == "write_pdf":
            return _create_write_pdf_handler(data)

        if type_str == "write_docx":
            return _create_write_docx_handler(data)

        if type_str == "write_chart":
            return _create_write_chart_handler(data)

        if type_str == "list_folder_files":
            return _create_list_folder_files_handler(data)

        if type_str == "import_workspace_file":
            return _create_import_workspace_file_handler(data)

        if type_str == "export_artifact":
            return _create_export_artifact_handler(data)

        if type_str == "read_artifact":
            return _create_read_artifact_handler(data)

        # Sequence / Parallel are scheduler nodes compiled specially by `compile_flow`.
        # Their runtime semantics are handled in `abstractflow.adapters.control_adapter`.
        if type_str in ("sequence", "parallel"):
            return lambda x: x

        if type_str == "compare":
            # A refused comparison names its node (ADR 0049; builtins.control_compare).
            label = data.get("label") if isinstance(data, dict) else None
            node_name = f"'{label}' (node {node_id})" if isinstance(label, str) and label.strip() else f"(node {node_id})"
            return _wrap_builtin(lambda inputs: control_compare(inputs, node=node_name), data)

        builtin = get_builtin_handler(type_str)
        if builtin:
            return _wrap_builtin(builtin, data)

        if type_str == "code":
            return _create_code_runtime_handler(data)

        if type_str == "agent":
            return _create_agent_input_handler(data)

        if type_str == "model_catalog":
            return _create_model_catalog_handler(data)

        if type_str == "provider_catalog":
            return _create_provider_catalog_handler(data)

        if type_str == "provider_models":
            return _create_provider_models_handler(data)

        if type_str == "subflow":
            return _create_subflow_effect_builder(data)

        if type_str == "join_exec":
            # Internal control node; runtime semantics are implemented in the compiler adapters.
            return lambda x: x

        if type_str == "break_object":
            return _create_break_object_handler(data)

        if type_str == "tool_parameters":
            return _create_tool_parameters_handler(data)

        if type_str == "function":
            if "code" in data:
                return create_code_handler(data["code"], data.get("functionName", "transform"))
            if "expression" in data:
                return _create_expression_handler(data["expression"])
            return lambda x: x

        if type_str == "on_flow_end":
            return _create_flow_end_handler(data)

        if type_str in ("on_flow_start", "on_user_request", "on_agent_message"):
            return _create_event_handler(type_str, data)

        if type_str == "if":
            return _create_if_handler(data)
        if type_str == "switch":
            return _create_switch_handler(data)
        if type_str == "while":
            return _create_while_handler(data)
        if type_str == "for":
            return _create_for_handler(data)
        if type_str == "loop":
            return _create_loop_handler(data)

        if type_str in EFFECT_NODE_TYPES:
            return _create_effect_handler(type_str, data)

        if type_str in ("on_schedule", "on_event"):
            # Trigger nodes: execution semantics compile into WAIT_UNTIL /
            # WAIT_EVENT in the effect-metadata block below; the base handler
            # is input passthrough only.
            return lambda x: x

        if type_str in ("set_vars", "add_to_list", "loop_limit"):
            # These read their own pins only (a wire, a value set on the node, an expression),
            # never keys of the previous step's output that happen to share a pin's name.
            if type_str == "loop_limit":
                own_limit_pins = _own_input_pin_ids(node_id, data)
                count = _create_loop_limit_handler(node_id)
                return _reads_run_vars(
                    lambda x, run_vars: count({k: v for k, v in x.items() if k in own_limit_pins} if isinstance(x, dict) else {}, run_vars)
                )
            own = _own_input_pin_ids(node_id, data)
            return lambda x: {k: v for k, v in x.items() if k in own} if isinstance(x, dict) else {}

        if type_str in COMPILER_LAYER_NODE_TYPES:
            # Semantics live in compiler-layer adapters (dispatched by
            # `_visual_type`); the adapters call this base handler for input
            # resolution, so it must stay a passthrough.
            return lambda x: x

        # UNKNOWN NODE TYPE: never a silent passthrough (flow's live incident,
        # commons c5166 — a stale server compiled newer entity-brain node
        # types as no-op `lambda x: x`, so sessions "completed" with
        # real-looking answers while ZERO memory formed: a flow that runs and
        # LIES). The refusal is enforced at COMPILE time by the node loop
        # below (connected unknown nodes raise UnknownNodeTypeError there);
        # this raising handler is the defense-in-depth belt should any other
        # path ever bind it. A kernel note on the placement: a raise from a
        # node function propagates OUT of Runtime.tick with the run still
        # RUNNING (no outer catch), so execution-time refusal alone would
        # wedge runs — compile-time is the honest boundary.
        def _unknown_node_refusal(x: Any, _t: str = type_str) -> Any:
            raise UnknownNodeTypeError(_unknown_node_message(_t))

        _unknown_node_refusal._unknown_node_type = type_str  # type: ignore[attr-defined]
        return _unknown_node_refusal

    for node in visual.nodes:
        type_str = node.type.value if hasattr(node.type, "value") else str(node.type)

        if type_str in LITERAL_NODE_TYPES:
            continue

        base_handler = _create_handler(node.type, node.data, node.id)

        # Compile-time refusal for CONNECTED unknown node types (c5166): an
        # edge into or out of an unknown node means the graph would bind it to
        # a live path — refuse the whole compile loudly instead of minting the
        # silent no-op that let newer entity-brain flows "complete" on a stale
        # server while zero memory formed. Fully disconnected unknown nodes
        # (decoration/comments) are skipped without refusal: they can never
        # fire. Parsing (`load_visualflow_json`) stays permissive by design —
        # bundles still parse and list; COMPILATION is the honesty boundary.
        unknown_type = getattr(base_handler, "_unknown_node_type", None)
        if unknown_type is not None:
            connected = any(node.id in (e.source, e.target) for e in visual.edges)
            if connected:
                raise UnknownNodeTypeError(_unknown_node_message(unknown_type))
            continue

        if not _has_execution_pins(type_str, node.data):
            pure_base_handlers[node.id] = base_handler
            pure_node_ids.add(node.id)
            if getattr(base_handler, "_reads_run_vars", False):
                run_vars_reader_ids.add(node.id)
            # Pure nodes are deterministic, but their upstream inputs can change on
            # recursive / multi-entry workflow iterations. Treat all pure nodes as
            # volatile so data-edge resolution recomputes from the latest upstream
            # node outputs instead of reusing a stale cached value from a prior pass.
            volatile_pure_node_ids.add(node.id)
            continue

        # Ignore disconnected/unreachable execution nodes.
        if reachable_exec and node.id not in reachable_exec:
            continue

        wrapped_handler = _create_data_aware_handler(
            node_id=node.id,
            node_type=type_str,
            base_handler=base_handler,
            data_edges=data_edge_map.get(node.id, {}),
            pin_defaults=pin_defaults_by_node_id.get(node.id),
            input_pin_ids=_input_pin_ids(node.data),
            literal_node_ids=literal_node_ids,
            ensure_node_output=_ensure_node_output,
            volatile_node_ids=volatile_pure_node_ids,
            pin_expressions=pin_expressions_by_node_id.get(node.id),
        )

        input_key = node.data.get("inputKey")
        output_key = node.data.get("outputKey")

        effect_type: Optional[str] = None
        effect_config: Optional[Dict[str, Any]] = None
        if type_str in EFFECT_NODE_TYPES:
            effect_type = type_str
            effect_config = node.data.get("effectConfig", {})
        elif type_str == "on_schedule":
            # Schedule trigger: compiles into WAIT_UNTIL under the hood.
            effect_type = "on_schedule"
            effect_config = node.data.get("eventConfig", {})
        elif type_str == "on_event":
            # Custom event listener (Blueprint-style "Custom Event").
            # Compiles into WAIT_EVENT under the hood.
            effect_type = "on_event"
            effect_config = node.data.get("eventConfig", {})
        elif type_str == "agent":
            effect_type = "agent"
            raw_cfg = node.data.get("agentConfig", {})
            cfg = dict(raw_cfg) if isinstance(raw_cfg, dict) else {}
            cfg.setdefault(
                "_react_workflow_id",
                visual_react_workflow_id(flow_id=visual.id, node_id=node.id),
            )
            effect_config = cfg
        elif type_str in ("sequence", "parallel"):
            # Control-flow scheduler nodes. Store pin order so compilation can
            # execute branches deterministically (Blueprint-style).
            effect_type = type_str

            pins = node.data.get("outputs") if isinstance(node.data, dict) else None
            exec_ids: list[str] = []
            if isinstance(pins, list):
                for p in pins:
                    if not isinstance(p, dict):
                        continue
                    if p.get("type") != "execution":
                        continue
                    pid = p.get("id")
                    if isinstance(pid, str) and pid:
                        exec_ids.append(pid)

            def _then_key(h: str) -> int:
                try:
                    if h.startswith("then:"):
                        return int(h.split(":", 1)[1])
                except Exception:
                    pass
                return 10**9

            then_handles = sorted([h for h in exec_ids if h.startswith("then:")], key=_then_key)
            cfg = {"then_handles": then_handles}
            if type_str == "parallel":
                cfg["completed_handle"] = "completed"
            effect_config = cfg
        elif type_str == "join_exec":
            # Internal execution fan-in node.
            effect_type = "join_exec"
            internal = False
            try:
                internal = bool(node.data.get("_internal")) if isinstance(node.data, dict) else False
            except Exception:
                internal = False
            effect_config = {"_internal": True} if internal else {}
        elif type_str == "loop":
            # Control-flow scheduler node (Blueprint-style foreach).
            # Runtime semantics are handled in `abstractflow.adapters.control_adapter`.
            effect_type = type_str
            effect_config = {}
        elif type_str == "while":
            # Control-flow scheduler node (Blueprint-style while).
            # Runtime semantics are handled in `abstractflow.adapters.control_adapter`.
            effect_type = type_str
            effect_config = {}
        elif type_str == "for":
            # Control-flow scheduler node (Blueprint-style numeric for).
            # Runtime semantics are handled in `abstractflow.adapters.control_adapter`.
            effect_type = type_str
            effect_config = {}
        elif type_str == "subflow":
            effect_type = "start_subworkflow"
            subflow_id = node.data.get("subflowId") or node.data.get("flowId")
            output_pin_ids: list[str] = []
            outs = node.data.get("outputs")
            if isinstance(outs, list):
                for p in outs:
                    if not isinstance(p, dict):
                        continue
                    if p.get("type") == "execution":
                        continue
                    pid = p.get("id")
                    if isinstance(pid, str) and pid and pid != "output":
                        output_pin_ids.append(pid)
            effect_config = {"workflow_id": subflow_id, "output_pins": output_pin_ids}

        # Always attach minimal visual metadata for downstream compilation/wrapping.
        meta_cfg: Dict[str, Any] = {"_visual_type": type_str}
        if isinstance(effect_config, dict):
            meta_cfg.update(effect_config)
        effect_config = meta_cfg

        flow.add_node(
            node_id=node.id,
            handler=wrapped_handler,
            input_key=input_key,
            output_key=output_key,
            effect_type=effect_type,
            effect_config=effect_config,
        )

    for edge in visual.edges:
        if edge.targetHandle == "exec-in":
            if edge.source in flow.nodes and edge.target in flow.nodes:
                flow.add_edge(edge.source, edge.target, source_handle=edge.sourceHandle)

    if visual.entryNode and visual.entryNode in flow.nodes:
        flow.set_entry(visual.entryNode)
    else:
        targets = {e.target for e in visual.edges if e.targetHandle == "exec-in"}
        for node_id in flow.nodes:
            if node_id not in targets:
                flow.set_entry(node_id)
                break
        if not flow.entry_node and flow.nodes:
            flow.set_entry(next(iter(flow.nodes)))

    # Pure (no-exec) nodes are cached in the run's node outputs for data-edge resolution.
    # Some schedulers (While, On Event, On Schedule) must invalidate these caches between iterations.
    flow._pure_node_ids = pure_node_ids  # type: ignore[attr-defined]

    return flow


def _sanitize_python_identifier(raw: Any) -> str:
    name = str(raw or "").strip()
    if not name:
        return "param"
    out = re.sub(r"[^A-Za-z0-9_]", "_", name)
    if not out:
        out = "param"
    if not re.match(r"^[A-Za-z_]", out):
        out = f"p_{out}"
    if keyword.iskeyword(out):
        out = f"{out}_"
    return out


def _generate_code_from_body(data: Dict[str, Any], function_name: str) -> str:
    body = textwrap.dedent(str(data.get("codeBody") or "")).strip()
    lines = [f"def {function_name}(_input):"]

    inputs = data.get("inputs")
    if isinstance(inputs, list):
        for pin in inputs:
            if not isinstance(pin, dict):
                continue
            pin_id = pin.get("id")
            if not isinstance(pin_id, str) or not pin_id:
                continue
            if pin_id == "permissions" or pin.get("type") == "execution":
                continue
            name = _sanitize_python_identifier(pin_id)
            lines.append(f"    {name} = _input.get({json.dumps(pin_id)})")

    if not body:
        lines.append("    return _input")
    else:
        for line in body.replace("\r\n", "\n").split("\n"):
            lines.append(f"    {line}")
    lines.append("")
    return "\n".join(lines)


def _create_code_runtime_handler(data: Dict[str, Any]):
    """Create a Code-node handler that honors the resolved permissions pin."""
    function_name = data.get("functionName", "transform")
    if not isinstance(function_name, str) or not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", function_name) or keyword.iskeyword(function_name):
        function_name = "transform"
    if isinstance(data.get("codeBody"), str):
        code = _generate_code_from_body(data, function_name)
    else:
        code = data.get("code", "def transform(_input):\n    return _input")
    pin_defaults = data.get("pinDefaults") if isinstance(data.get("pinDefaults"), dict) else {}
    configured_permissions = pin_defaults.get("permissions") if isinstance(pin_defaults, dict) else None
    # The node's source compiled for a permission mode, the first time a run asks for that mode.
    # It depends on the source and the mode only: the same for every run, never a run's own data.
    # (The one thing a compiled workflow fills in after it is compiled.)
    compiled_by_mode: Dict[str, Any] = {}

    def requested_permissions(input_data: Any) -> Any:
        permissions = configured_permissions or "sandbox"
        if isinstance(input_data, dict):
            raw_permissions = input_data.get("permissions")
            if raw_permissions is not None:
                permissions = raw_permissions
        return permissions

    def handler(input_data: Any) -> Any:
        permissions = requested_permissions(input_data)
        payload = input_data
        if isinstance(input_data, dict):
            payload = {k: v for k, v in input_data.items() if k != "permissions"}

        key = normalize_code_permissions(permissions)
        ensure_code_permissions_allowed(key)
        if key not in compiled_by_mode:
            compiled_by_mode[key] = create_code_handler(code, function_name, permissions=permissions)
        return compiled_by_mode[key](payload)

    def permissions_mode(input_data: Any) -> Optional[str]:
        """The permission mode an execution on `input_data` runs with (None: not a known mode).

        The execution record asks for it with the input it executed: this handler is one
        object for every run of the workflow, so it remembers nothing about its last call.
        """
        try:
            return normalize_code_permissions(requested_permissions(input_data))
        except Exception:
            return None

    setattr(handler, "_permissions_mode", permissions_mode)
    return handler


def _create_data_aware_handler(
    node_id: str,
    node_type: str,
    base_handler,
    data_edges: Dict[str, tuple[str, str]],
    pin_defaults: Optional[Dict[str, Any]],
    input_pin_ids: Optional[set[str]],
    literal_node_ids: set[str],
    *,
    ensure_node_output=None,
    volatile_node_ids: Optional[set[str]] = None,
    pin_expressions: Optional[Dict[str, PinExpressionEvaluator]] = None,
):
    """Wrap a handler to resolve data edge inputs before execution.

    The wrapped node function is called `(input_data, run_data)`: `run_data` is the `RunData`
    of the run it executes for (`Flow.run_data(run)`), handed over by the node handler that
    calls it. The node outputs it reads and writes are that run's own.
    """

    volatile: set[str] = volatile_node_ids if isinstance(volatile_node_ids, set) else set()
    permissions_mode = getattr(base_handler, "_permissions_mode", None)
    reads_run_vars = bool(getattr(base_handler, "_reads_run_vars", False))
    declared_input_pin_ids: set[str] = input_pin_ids if isinstance(input_pin_ids, set) else set()

    def output_record_for_pins(
        result: Any,
        execution: Optional[Dict[str, Any]] = None,
        *,
        success: bool = True,
        error: Optional[str] = None,
    ) -> Any:
        if node_type != "code":
            return result
        record: Dict[str, Any] = {}
        if isinstance(result, dict):
            record.update(result)
        record["success"] = success
        record["output"] = result
        record["result"] = result
        if error:
            record["error"] = error
        if execution is not None:
            record["execution"] = execution
        return record

    def wrapped_handler(input_data, run_data: RunData):
        node_outputs = run_data.node_outputs
        resolved_input: Dict[str, Any] = {}

        if isinstance(input_data, dict):
            resolved_input.update(input_data)

        for target_pin, (source_node, source_pin) in data_edges.items():
            if ensure_node_output is not None and (source_node not in node_outputs or source_node in volatile):
                ensure_node_output(run_data, source_node)
            if source_node in node_outputs:
                source_output = node_outputs[source_node]
                if isinstance(source_output, dict) and source_pin in source_output:
                    value = source_output[source_pin]
                elif source_pin in ("result", "output"):
                    value = source_output
                else:
                    continue
                # A literal node's value belongs to the compiled workflow (one object for every
                # run): a run gets its own copy, so nothing it does to it reaches another run.
                if source_node in literal_node_ids and isinstance(value, (dict, list)):
                    value = deepcopy(value)
                resolved_input[target_pin] = value

        if pin_defaults:
            for pin_id, value in pin_defaults.items():
                # Connected pins always win (even if the upstream value is None).
                if pin_id in data_edges:
                    continue
                # Declared input-pin defaults are authored node configuration, so
                # they override same-named keys carried by the ambient exec payload.
                if pin_id not in declared_input_pin_ids and pin_id in resolved_input:
                    continue
                # A start-pin default never stands in for a DECLARED iteration
                # budget (request / host default): the event handler applies
                # that one first. A seeded budget does not hide the default.
                if (
                    pin_id == "max_iterations"
                    and node_type == "on_flow_start"
                    and declared_max_iterations(resolved_input.get("_limits")) is not None
                ):
                    continue
                # Clone object/array defaults so handlers can't mutate the shared default.
                if isinstance(value, (dict, list)):
                    resolved_input[pin_id] = deepcopy(value)
                else:
                    resolved_input[pin_id] = value

        if pin_expressions:
            # Expressions apply LAST (wire/default become `value`), evaluated
            # per execution — a while-condition expression re-reads run vars
            # every iteration, matching the volatile pure lane it replaces.
            apply_pin_expressions(
                resolved_input,
                pin_expressions,
                run_data.run_vars,
            )

        # The host's built-in workspace protection is authoritative: whatever a
        # wire, default or expression put in these inputs, the run's deny
        # prefixes stay, its allow list cannot be widened, and a read-only
        # run's workspace stays read-only (`workspace_read_only`).
        if any(k in resolved_input for k in (BUILTIN_DENY_KEY, BUILTIN_ALLOW_KEY, READ_ONLY_KEY, READ_ONLY_PATHS_KEY)):
            run_vars = run_data.run_vars
            if isinstance(run_vars, dict):
                resolved_input.update(merge_builtin_workspace_protection(run_vars, resolved_input))

        execution: Optional[Dict[str, Any]] = None
        if node_type == "code":
            code_input = resolved_input if resolved_input else input_data
            permissions = permissions_mode(code_input) if callable(permissions_mode) else None
            execution_start = capture_execution_start()
            try:
                result = base_handler(code_input)
                execution = finish_execution_metrics(execution_start)
                if isinstance(permissions, str) and permissions:
                    execution["permissions"] = permissions
            except Exception as exc:
                execution = finish_execution_metrics(execution_start)
                if isinstance(permissions, str) and permissions:
                    execution["permissions"] = permissions
                failure_record = output_record_for_pins(None, execution, success=False, error=str(exc))
                node_outputs[node_id] = failure_record
                # The record of THIS failure travels with the exception to whoever reports it
                # (the compiler's function-node handler): this wrapper is one object for every
                # run of the workflow, so it remembers nothing about its last call.
                setattr(exc, "_visual_node_output", failure_record)
                raise
        elif reads_run_vars:
            result = base_handler(resolved_input if resolved_input else input_data, run_data.run_vars)
        else:
            result = base_handler(resolved_input if resolved_input else input_data)
        node_output = output_record_for_pins(result, execution)
        node_outputs[node_id] = node_output
        return result

    setattr(wrapped_handler, "_visual_node_type", node_type)
    return wrapped_handler
