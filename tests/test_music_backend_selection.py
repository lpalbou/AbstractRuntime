"""Music backends and models are whatever AbstractCore's registry holds (no list in the runtime).

A stub plugin registers two music backends the runtime has never heard of
(`stubmusic:alpha`, `stubmusic:beta-song`), the way AbstractMusic registers its seven.
Through every runtime entry point:

(a) discovery lists the registered backends and their models, a backend named by full id
    or short name;
(b) a request names a backend (full id or short name) and/or a model and reaches exactly it;
(c) an unknown or mismatched name, or a stored preference that no longer resolves, fails the
    run with an error naming it (no substitution, no swallowed exception);
(d) the request's fields (lyrics, duration, seed, model-specific options) reach the backend
    unchanged, and what the backend reports (`model_id`, `model_id_source`, backend,
    runtime) is kept with the stored artifact.
"""

from __future__ import annotations

import sys
from typing import Any, Dict, List

import pytest

from abstractruntime import Runtime, RunStatus, StepPlan, WorkflowSpec
from abstractruntime.core.models import Effect, EffectType, RunState
from abstractruntime.integrations.abstractcore import get_abstractcore_run_facade
from abstractruntime.integrations.abstractcore import discovery_queries
from abstractruntime.integrations.abstractcore.effect_handlers import build_effect_handlers
from abstractruntime.integrations.abstractcore.llm_client import (
    HttpBinaryResponse,
    MultiLocalAbstractCoreLLMClient,
    RemoteAbstractCoreLLMClient,
    _normalize_multimodal_response,
)
from abstractruntime.storage.artifacts import InMemoryArtifactStore
from abstractruntime.storage.in_memory import InMemoryLedgerStore, InMemoryRunStore
from abstractruntime.visualflow_compiler import compile_visualflow

pytestmark = pytest.mark.basic

STUB_BACKENDS: Dict[str, Dict[str, Any]] = {
    "stubmusic:alpha": {"priority": 10, "models": ["Stub/alpha-1"]},
    "stubmusic:beta-song": {"priority": 5, "models": ["Stub/beta-8bit", "Stub/beta-full"]},
}
WAV = b"RIFF\x24\x00\x00\x00WAVEfmt "


class _StubRequestRefusal(ValueError):
    """A refusal of the request as asked, declared by the contract's attributes (no package class)."""

    request_refused = True
    named_by = "request"
    named_by_source = "lyrics_language"


class _StubMusicBackend:
    """One plugin's music capability; like AbstractMusic, any instance answers discovery
    for every backend of the plugin, and runs only its own models."""

    def __init__(self, backend_id: str, calls: List[Dict[str, Any]]) -> None:
        self.backend_id = backend_id
        self._calls = calls

    @staticmethod
    def _records() -> List[Dict[str, Any]]:
        return [
            {
                "provider_id": bid.split(":", 1)[1],
                "backend_id": bid,
                "tasks": ["text_to_music"],
                "usable": True,
                "metadata": {"models": list(spec["models"])},
            }
            for bid, spec in STUB_BACKENDS.items()
        ]

    def available_providers(self, task: Any = None) -> List[Dict[str, Any]]:
        return self._records()

    def provider_details(self, task: Any = None) -> List[Dict[str, Any]]:
        return self._records()

    def list_models(self, task: Any = None, provider: Any = None, provider_id: Any = None) -> List[Dict[str, Any]]:
        return [
            {"model_id": model, "provider_id": bid.split(":", 1)[1], "backend_id": bid, "tasks": ["text_to_music"]}
            for bid, spec in STUB_BACKENDS.items()
            for model in spec["models"]
        ]

    def generate(self, prompt: str, *, task: Any = None, **kwargs: Any) -> Dict[str, Any]:
        self._calls.append({"backend_id": self.backend_id, "prompt": prompt, "task": task, **kwargs})
        if prompt == "the device fails":
            raise RuntimeError("stub device failure while generating")
        if prompt == "refuse this request":
            raise _StubRequestRefusal("stub backend refuses lyrics_language='xx'")
        if prompt == "refuse it underneath":
            try:
                raise _StubRequestRefusal("stub backend refuses lyrics_language='xx'")
            except _StubRequestRefusal as inner:
                raise RuntimeError("a wrapper around the refusal") from inner
        models = STUB_BACKENDS[self.backend_id]["models"]
        named = kwargs.get("model")
        if named and named not in models:
            raise ValueError(f"{self.backend_id} does not run model {named!r}; it runs {', '.join(models)}.")
        return {
            "data": WAV,
            "content_type": "audio/wav",
            "backend": self.backend_id,
            "model_id": named or models[0],
            "model_id_source": "request" if named else "backend default",
            "runtime": "stub-runtime",
        }


@pytest.fixture
def stub_music(monkeypatch, tmp_path) -> List[Dict[str, Any]]:
    import abstractcore
    from abstractcore.capabilities.registry import CapabilityRegistry
    from abstractcore.core import factory

    calls: List[Dict[str, Any]] = []

    def plugins(registry: Any) -> None:
        for bid, spec in STUB_BACKENDS.items():
            registry.register_music_backend(
                backend_id=bid,
                factory=lambda owner, bid=bid: _StubMusicBackend(bid, calls),
                priority=spec["priority"],
            )
            # A plugin declares its models at registration (AbstractCore routes by model from these only).
            registry.declare_models("music", bid, spec["models"], remote=False)

    monkeypatch.setattr(CapabilityRegistry, "_ensure_plugins_loaded", plugins)

    def no_text_model(provider: Any, model: Any = None, **_kw: Any) -> Any:
        raise ImportError("a music request never builds a text model")

    monkeypatch.setattr(abstractcore, "create_llm", no_text_model)
    monkeypatch.setattr(factory, "create_llm", no_text_model)
    # The machine's AbstractCore config (its own `output.music` route) never reaches these runs.
    monkeypatch.setattr(sys.modules[__name__], "CORE_CONFIG_FILE", str(tmp_path / "abstractcore.json"))
    return calls


CORE_CONFIG_FILE = ""


def _client(store: InMemoryArtifactStore, **client_kwargs: Any) -> MultiLocalAbstractCoreLLMClient:
    return MultiLocalAbstractCoreLLMClient(
        provider="mlx", model="text-model", artifact_store=store, core_config_file=CORE_CONFIG_FILE, **client_kwargs
    )


def _runtime(store: InMemoryArtifactStore, *, effect_policy: Any = None, **client_kwargs: Any):
    client = _client(store, **client_kwargs)
    rt = Runtime(
        run_store=InMemoryRunStore(),
        ledger_store=InMemoryLedgerStore(),
        artifact_store=store,
        effect_handlers=build_effect_handlers(llm=client, artifact_store=store),
        effect_policy=effect_policy,
    )
    parent = WorkflowSpec("wf_parent", "done", {"done": lambda run, ctx: StepPlan(node_id="done", complete_output={"ok": True})})
    rid = rt.start(workflow=parent, vars={})
    rt.tick(workflow=parent, run_id=rid)
    return rt, rid


def _music_item(child: Any) -> Dict[str, Any]:
    assert child.status == RunStatus.COMPLETED, child.error
    return child.output["result"]["outputs"]["music"][0]


# --------------------------------------------------------------------------- (a) discovery


def test_discovery_lists_every_registered_music_backend(stub_music) -> None:
    payload = discovery_queries.local_list_music_providers()

    assert payload["error"] is None
    assert {(row["backend_id"], row["name"]) for row in payload["registered_backends"]} == {
        ("stubmusic:alpha", "alpha"),
        ("stubmusic:beta-song", "beta-song"),
    }
    assert payload["providers"] == ["alpha", "beta-song"]


@pytest.mark.parametrize("selector", ["stubmusic:beta-song", "beta-song", "Beta_Song"])
def test_discovery_models_of_one_backend_by_full_id_or_short_name(stub_music, selector) -> None:
    payload = discovery_queries.local_list_music_models(provider=selector)

    assert payload["error"] is None
    assert payload["backend_id"] == "stubmusic:beta-song"
    assert payload["models_by_provider"] == {"beta-song": ["Stub/beta-8bit", "Stub/beta-full"]}


def test_discovery_of_an_unknown_backend_is_an_error_naming_the_registered_ones(stub_music) -> None:
    payload = discovery_queries.local_list_music_models(provider="no-such-backend")

    assert payload["available"] is False
    assert payload["models"] == []
    assert "no-such-backend" in payload["error"]
    assert "stubmusic:alpha" in payload["error"] and "stubmusic:beta-song" in payload["error"]


def test_discovery_reads_no_music_backend_or_model_from_the_environment(stub_music, monkeypatch) -> None:
    for name in ("ABSTRACTCORE_MUSIC_BACKEND", "ABSTRACTMUSIC_BACKEND"):
        monkeypatch.setenv(name, "a-backend-that-is-gone")
    monkeypatch.setenv("ABSTRACTMUSIC_MODEL_ID", "Some/model")
    monkeypatch.setenv("ABSTRACTMUSIC_BASE_URL", "http://env.invalid")

    payload = discovery_queries.local_list_music_providers()
    cfg = discovery_queries._runtime_capability_owner_config()

    assert payload["error"] is None and payload["providers"] == ["alpha", "beta-song"]
    assert not {"music_backend", "music_model_id", "music_acemusic_base_url"} & set(cfg)


def test_remote_music_models_select_a_backend_by_full_id_or_short_name() -> None:
    class _Sender:
        def get(self, url, *, headers, timeout):
            return {
                "models": [
                    {"model_id": "Stub/alpha-1", "provider_id": "alpha", "backend_id": "stubmusic:alpha"},
                    {"model_id": "Stub/beta-8bit", "provider_id": "beta-song", "backend_id": "stubmusic:beta-song"},
                ]
            }

    client = RemoteAbstractCoreLLMClient(server_base_url="http://core.test", model="m", request_sender=_Sender())
    for selector, expected in (
        ("stubmusic:alpha", {"alpha": ["Stub/alpha-1"]}),
        ("alpha", {"alpha": ["Stub/alpha-1"]}),
        ("stubmusic:beta-song", {"beta-song": ["Stub/beta-8bit"]}),
        ("beta-song", {"beta-song": ["Stub/beta-8bit"]}),
        ("Beta_Song", {"beta-song": ["Stub/beta-8bit"]}),
    ):
        assert client.list_music_models(provider=selector)["models_by_provider"] == expected, selector


# --------------------------------------------------------------------------- (b) selection


@pytest.mark.parametrize("selector", ["stubmusic:beta-song", "beta-song"])
def test_run_facade_reaches_the_named_backend(stub_music, selector) -> None:
    store = InMemoryArtifactStore()
    rt, rid = _runtime(store)

    item = _music_item(get_abstractcore_run_facade(rt).generate_music(rid, prompt="a song", output={"provider": selector}))

    assert [c["backend_id"] for c in stub_music] == ["stubmusic:beta-song"]
    assert item["backend_id"] == "stubmusic:beta-song"
    assert item["model"] == "Stub/beta-8bit"


def test_run_facade_reaches_the_named_backend_and_model(stub_music) -> None:
    store = InMemoryArtifactStore()
    rt, rid = _runtime(store)

    item = _music_item(
        get_abstractcore_run_facade(rt).generate_music(
            rid, prompt="a song", output={"provider": "beta-song", "model": "Stub/beta-full"}
        )
    )

    assert [(c["backend_id"], c.get("model")) for c in stub_music] == [("stubmusic:beta-song", "Stub/beta-full")]
    assert item["model"] == "Stub/beta-full"


def test_a_model_named_without_a_backend_reaches_the_backend_that_declares_it(stub_music) -> None:
    """The runtime sends the model as named and no backend: AbstractCore selects the one
    registered backend that declares it (`stubmusic:beta-song`, not the highest priority)."""
    store = InMemoryArtifactStore()
    rt, rid = _runtime(store)

    item = _music_item(get_abstractcore_run_facade(rt).generate_music(rid, prompt="a song", output={"model": "Stub/beta-full"}))

    assert [(c["backend_id"], c.get("model")) for c in stub_music] == [("stubmusic:beta-song", "Stub/beta-full")]
    assert item["backend_id"] == "stubmusic:beta-song"


def test_an_llm_call_effect_with_a_music_output_reaches_the_named_backend(stub_music) -> None:
    store = InMemoryArtifactStore()
    client = _client(store)
    handler = build_effect_handlers(llm=client, artifact_store=store)[EffectType.LLM_CALL]
    run = RunState.new(workflow_id="wf", entry_node="n")
    effect = Effect(
        type=EffectType.LLM_CALL,
        payload={"prompt": "a song", "output": {"modality": "music", "provider": "stubmusic:alpha"}},
    )

    outcome = handler(run, effect, None)

    assert outcome.status == "completed", outcome.error
    assert [c["backend_id"] for c in stub_music] == ["stubmusic:alpha"]
    assert outcome.result["outputs"]["music"][0]["backend_id"] == "stubmusic:alpha"


def _music_flow(effect_config: Dict[str, Any]) -> Any:
    return compile_visualflow(
        {
            "id": "vf_music",
            "name": "vf_music",
            "entryNode": "music",
            "nodes": [
                {"id": "music", "type": "generate_music", "data": {"nodeType": "generate_music", "effectConfig": effect_config}}
            ],
            "edges": [],
        }
    )


def test_a_visual_flow_generate_music_node_reaches_the_named_backend_and_model(stub_music) -> None:
    store = InMemoryArtifactStore()
    rt, _rid = _runtime(store)
    flow = _music_flow(
        {
            "prompt": "a song",
            "music_provider": "beta-song",
            "music_model": "Stub/beta-full",
            "lyrics": "[verse]\nla la",
            "duration_s": 10,
            "seed": 7,
            "extra": {"fade_out_s": 1.5, "allow_early_end": True},
        }
    )
    rid = rt.start(workflow=flow, vars={})
    state = rt.tick(workflow=flow, run_id=rid)

    assert state.status == RunStatus.COMPLETED, state.error
    (call,) = stub_music
    assert call["backend_id"] == "stubmusic:beta-song" and call["model"] == "Stub/beta-full"
    # Model-specific options arrive as request fields of their own, not nested under `extra`.
    assert call["fade_out_s"] == 1.5 and call["allow_early_end"] is True and "extra" not in call
    assert call["lyrics"] == "[verse]\nla la" and call["duration_s"] == 10.0 and call["seed"] == 7


def test_the_generate_music_node_sends_no_format_unless_one_is_named() -> None:
    flow = _music_flow({"prompt": "a song"})
    run = RunState(run_id="r", workflow_id=flow.workflow_id, status=RunStatus.RUNNING, current_node="music", vars={"_temp": {}})
    plan = flow.nodes["music"](run, None)

    assert "format" not in plan.effect.payload["output"]


def test_the_generate_music_node_refuses_extra_keys_that_select_or_overwrite() -> None:
    def plan(config: Dict[str, Any]) -> Any:
        flow = _music_flow(config)
        run = RunState(run_id="r", workflow_id=flow.workflow_id, status=RunStatus.RUNNING, current_node="music", vars={"_temp": {}})
        return flow.nodes["music"](run, None)

    with pytest.raises(ValueError, match="music_provider"):
        plan({"prompt": "a song", "extra": {"provider": "alpha"}})
    with pytest.raises(ValueError, match="seed"):
        plan({"prompt": "a song", "seed": 1, "extra": {"seed": 2}})


def test_a_remote_music_request_sends_the_selector_model_and_fields_unchanged() -> None:
    class _Sender:
        calls: List[Dict[str, Any]] = []

        def post_bytes(self, url, *, headers, json, timeout):
            self.calls.append(json)
            return HttpBinaryResponse(content=WAV, headers={"content-type": "audio/wav"})

    sender = _Sender()
    store = InMemoryArtifactStore()
    client = RemoteAbstractCoreLLMClient(server_base_url="http://core.test", model="m", request_sender=sender, artifact_store=store)
    client.generate(
        prompt="a song",
        params={
            "output": {
                "modality": "music",
                "provider": "abstractmusic:minimax-music3",
                "model": "AbstractFramework/minimax-music3-4bit",
                "lyrics": "[verse]\nla",
                "duration_s": 10,
                "seed": 3,
                "fade_out_s": 1.0,
            }
        },
    )

    (body,) = sender.calls
    assert body["provider"] == "abstractmusic:minimax-music3"
    assert body["model"] == "AbstractFramework/minimax-music3-4bit"
    assert (body["lyrics"], body["duration_s"], body["seed"], body["fade_out_s"]) == ("[verse]\nla", 10, 3, 1.0)
    assert "format" not in body


# --------------------------------------------------------------------------- (c) errors


def test_an_unknown_backend_fails_the_run_naming_it_and_the_registered_backends(stub_music) -> None:
    store = InMemoryArtifactStore()
    rt, rid = _runtime(store)

    child = get_abstractcore_run_facade(rt).generate_music(rid, prompt="a song", output={"provider": "no-such-backend"})

    assert child.status == RunStatus.FAILED
    assert "no-such-backend" in child.error
    assert "stubmusic:alpha" in child.error and "stubmusic:beta-song" in child.error
    assert stub_music == []


def test_a_model_the_named_backend_does_not_run_fails_the_run(stub_music) -> None:
    store = InMemoryArtifactStore()
    rt, rid = _runtime(store)

    child = get_abstractcore_run_facade(rt).generate_music(
        rid, prompt="a song", output={"provider": "alpha", "model": "Stub/beta-full"}
    )

    assert child.status == RunStatus.FAILED
    assert "Stub/beta-full" in child.error and "stubmusic:alpha" in child.error
    # Refused by AbstractCore or by the backend itself; never re-routed to the backend that runs it.
    assert all(c["backend_id"] == "stubmusic:alpha" for c in stub_music)


def test_a_stored_music_route_that_no_longer_resolves_fails_the_run(stub_music) -> None:
    store = InMemoryArtifactStore()
    rt, rid = _runtime(store, capability_defaults={"output.music": {"provider": "a-backend-that-is-gone"}})

    child = get_abstractcore_run_facade(rt).generate_music(rid, prompt="a song")

    assert child.status == RunStatus.FAILED
    assert "a-backend-that-is-gone" in child.error and "stubmusic:alpha" in child.error
    assert stub_music == []


def test_a_stored_music_backend_setting_that_no_longer_resolves_fails_the_run(stub_music) -> None:
    store = InMemoryArtifactStore()
    rt, rid = _runtime(store, llm_kwargs={"music_backend": "a-backend-that-is-gone"})

    child = get_abstractcore_run_facade(rt).generate_music(rid, prompt="a song")

    assert child.status == RunStatus.FAILED
    assert "a-backend-that-is-gone" in child.error and "music_backend" in child.error
    assert stub_music == []


# --------------------------------------------------------------------------- (d) fields and metadata


def test_request_fields_pass_unchanged_and_the_backend_report_is_stored(stub_music) -> None:
    store = InMemoryArtifactStore()
    rt, rid = _runtime(store)
    output = {
        "provider": "beta-song",
        "lyrics": "[verse]\nhello\n[chorus]\nla la",
        "duration_s": 10,
        "seed": 42,
        "allow_early_end": True,
        "fade_out_s": 1.5,
        "ar_temperature": 0.9,
    }

    child = get_abstractcore_run_facade(rt).generate_music(rid, prompt="a pop song", output=dict(output))
    item = _music_item(child)

    (call,) = stub_music
    for key in ("lyrics", "duration_s", "seed", "allow_early_end", "fade_out_s", "ar_temperature"):
        assert call[key] == output[key], key
    assert call["prompt"] == "a pop song"

    artifact = store.load(item["artifact_id"])
    assert artifact.content == WAV and artifact.metadata.content_type == "audio/wav"
    stored = artifact.metadata.metadata
    reported = stored["capability_metadata"]
    assert reported["model_id"] == "Stub/beta-8bit"
    assert reported["model_id_source"] == "backend default"
    assert reported["backend"] == "stubmusic:beta-song"
    assert reported["runtime"] == "stub-runtime"
    assert stored["producer"]["backend"] == "stubmusic:beta-song"
    # The model is the one that ran, never the capability host's placeholder text model.
    assert stored["producer"]["model"] == "Stub/beta-8bit"
    assert item["model"] == "Stub/beta-8bit"


def test_a_backend_report_carried_on_the_artifact_ref_is_kept_with_the_artifact() -> None:
    """A plugin that stored the bytes itself returns its report on the ref (AbstractMusic does)."""
    store = InMemoryArtifactStore()
    meta = store.store(WAV, content_type="audio/wav", run_id="r")
    ref = {
        "$artifact": meta.artifact_id,
        "content_type": "audio/wav",
        "metadata": {"model_id": "Stub/beta-full", "model_id_source": "request", "backend": "stubmusic:beta-song", "runtime": "mlx"},
    }
    result = _normalize_multimodal_response(
        {"outputs": {"music": [{"modality": "music", "task": "music_generation", "artifact_ref": ref, "backend_id": "stubmusic:beta-song"}]}},
        artifact_store=store,
        run_id="r",
        default_tags={"provider": "abstractcore-capabilities", "model": "media-only"},
    )

    item = result["outputs"]["music"][0]
    stored = store.get_metadata(item["artifact_id"]).metadata
    assert item["model"] == "Stub/beta-full" and result["model"] == "Stub/beta-full"
    assert stored["capability_metadata"]["model_id_source"] == "request"
    assert stored["capability_metadata"]["runtime"] == "mlx"
    assert stored["producer"]["model"] == "Stub/beta-full"
    assert stored["producer"]["runtime_model"] == "media-only"


# --------------------------------------------------------------------------- typed failures


def _retry_three_times() -> Any:
    from abstractruntime.core.policy import RetryPolicy

    return RetryPolicy(llm_max_attempts=3, backoff_base=0.0, backoff_max=0.0)


def _llm_call_attempts(rt: Any, run_id: str) -> int:
    return sum(
        1
        for rec in rt.ledger_store.list(run_id)
        if (rec.get("effect") or {}).get("type") == "llm_call" and rec.get("status") == "failed"
    )


@pytest.mark.parametrize(
    "output, client_kwargs, named_by, source",
    [
        ({"provider": "no-such-backend"}, {}, "request", "provider"),
        ({"provider": "alpha", "model": "Stub/beta-full"}, {}, "request", "model"),
        ({}, {"capability_defaults": {"output.music": {"provider": "a-backend-that-is-gone"}}}, "stored_route", "output.music route"),
        ({}, {"llm_kwargs": {"music_backend": "a-backend-that-is-gone"}}, "host", "music_backend"),
    ],
    ids=["unknown-backend", "model-of-another-backend", "stale-stored-route", "stale-host-setting"],
)
def test_a_refusal_is_typed_and_never_retried(stub_music, output, client_kwargs, named_by, source) -> None:
    store = InMemoryArtifactStore()
    rt, rid = _runtime(store, effect_policy=_retry_three_times(), **client_kwargs)

    child = get_abstractcore_run_facade(rt).generate_music(rid, prompt="a song", output=output)

    assert child.status == RunStatus.FAILED
    details = child.error_details
    assert details["failure_kind"] == "request_refused"
    assert details["message"] == child.error  # the sentence from below, unchanged
    assert details["exception"].startswith("abstractcore.capabilities.")
    assert details.get("named_by") == named_by
    assert details.get("named_by_source") == source
    assert _llm_call_attempts(rt, child.run_id) == 1
    assert not child.error.startswith("Effect failed after")
    # The typed fields survive a reload of the run.
    assert rt.run_store.load(child.run_id).error_details == details


@pytest.mark.parametrize("prompt", ["refuse this request", "refuse it underneath"])
def test_an_exception_declaring_request_refused_is_typed_and_never_retried(stub_music, prompt) -> None:
    store = InMemoryArtifactStore()
    rt, rid = _runtime(store, effect_policy=_retry_three_times())

    child = get_abstractcore_run_facade(rt).generate_music(rid, prompt=prompt, output={"provider": "alpha"})

    assert child.status == RunStatus.FAILED
    details = child.error_details
    assert details["failure_kind"] == "request_refused"
    # The raised type; the refusal itself may sit below it on the explicit cause chain.
    assert details["exception"] == ("builtins.RuntimeError" if prompt == "refuse it underneath" else f"{__name__}._StubRequestRefusal")
    assert (details["named_by"], details["named_by_source"]) == ("request", "lyrics_language")
    assert details["message"] == child.error
    assert len(stub_music) == 1 and _llm_call_attempts(rt, child.run_id) == 1
    assert rt.run_store.load(child.run_id).error_details == details


def test_only_a_true_request_refused_attribute_on_the_explicit_cause_chain_refuses() -> None:
    from abstractruntime.integrations.abstractcore.capability_failures import capability_failure_details

    class _Truthy(RuntimeError):
        request_refused = "yes"  # not `True`: not the contract

    instance = RuntimeError("refused by instance attribute")
    instance.request_refused = True
    assert capability_failure_details(instance)["failure_kind"] == "request_refused"
    assert "named_by" not in capability_failure_details(instance)
    assert capability_failure_details(_Truthy("x"))["failure_kind"] == "generation_failed"
    assert capability_failure_details(ValueError("x"))["failure_kind"] == "generation_failed"
    try:
        try:
            raise _StubRequestRefusal("refused")
        except _StubRequestRefusal:
            raise RuntimeError("raised while handling, not from it")  # implicit context only
    except RuntimeError as exc:
        assert capability_failure_details(exc)["failure_kind"] == "generation_failed"


def test_a_generation_failure_is_typed_and_keeps_the_retry_policy(stub_music) -> None:
    store = InMemoryArtifactStore()
    rt, rid = _runtime(store, effect_policy=_retry_three_times())

    child = get_abstractcore_run_facade(rt).generate_music(rid, prompt="the device fails", output={"provider": "alpha"})

    assert child.status == RunStatus.FAILED
    assert child.error_details["failure_kind"] == "generation_failed"
    assert child.error_details["exception"] == "builtins.RuntimeError"
    assert "named_by" not in child.error_details
    assert len(stub_music) == 3 and _llm_call_attempts(rt, child.run_id) == 3


def test_the_model_call_node_types_are_the_ones_the_compiler_lowers() -> None:
    from abstractruntime.visualflow_compiler import LLM_CALL_NODE_TYPES, MODEL_CALL_NODE_TYPES

    assert "generate_music" in LLM_CALL_NODE_TYPES
    assert MODEL_CALL_NODE_TYPES == LLM_CALL_NODE_TYPES | {"agent", "model_residency"}
    for node_type in sorted(LLM_CALL_NODE_TYPES):
        flow = compile_visualflow(
            {
                "id": f"vf_{node_type}",
                "name": node_type,
                "entryNode": "n",
                "nodes": [{"id": "n", "type": node_type, "data": {"nodeType": node_type, "effectConfig": {"prompt": "x"}}}],
                "edges": [],
            }
        )
        run = RunState(run_id="r", workflow_id=flow.workflow_id, status=RunStatus.RUNNING, current_node="n", vars={"_temp": {}})
        try:
            plan = flow.nodes["n"](run, None)
        except ValueError:
            continue  # a node that needs more inputs than a prompt still compiled to its LLM_CALL handler
        assert plan.effect is not None and plan.effect.type == EffectType.LLM_CALL, node_type


def test_a_stored_route_model_the_selected_backend_does_not_declare_is_not_handed_to_it(stub_music) -> None:
    """The request names `alpha`; the stored route names only a model, which `beta-song` declares.
    AbstractCore selects `alpha` (the request's level) and does not hand it the route's model, so
    the backend never sees a model it cannot run (it used to, and its error was retried)."""
    store = InMemoryArtifactStore()
    rt, rid = _runtime(
        store,
        effect_policy=_retry_three_times(),
        capability_defaults={"output.music": {"model": "Stub/beta-full"}},
    )

    item = _music_item(get_abstractcore_run_facade(rt).generate_music(rid, prompt="a song", output={"provider": "alpha"}))

    (call,) = stub_music
    assert call["backend_id"] == "stubmusic:alpha" and call.get("model") is None
    assert item["backend_id"] == "stubmusic:alpha" and item["model"] == "Stub/alpha-1"


# --------------------------------------------------------------------------- remote: what the server says


class _MusicServer:
    """A stub sender answering like AbstractCore's `/v1/audio/music` (no socket)."""

    def __init__(self, status: int = 200, error: Dict[str, Any] | None = None, **header_overrides: Any) -> None:
        self.status, self.error, self.calls = status, error, 0
        self.header_overrides = header_overrides  # header name -> value, or None to leave it out

    def post_bytes(self, url, *, headers, json, timeout):
        import httpx

        self.calls += 1
        if self.status != 200:
            response = httpx.Response(self.status, request=httpx.Request("POST", url), json={"error": self.error or {}})
            response.raise_for_status()
        headers = {
            "content-type": "audio/wav",
            "x-abstractcore-music-backend": "abstractmusic:minimax-music3",
            "x-abstractcore-music-model": "AbstractFramework/minimax-music3-8bit",
            "x-abstractcore-music-metadata": (
                '{"backend":"abstractmusic:minimax-music3","model_id":"AbstractFramework/minimax-music3-8bit",'
                '"model_id_source":"default","runtime":"mlx","caption":"caf%C3%A9"}'
            ),
        }
        for name, value in self.header_overrides.items():
            if value is None:
                headers.pop(name, None)
            else:
                headers[name] = value
        return HttpBinaryResponse(content=WAV, headers=headers)


def _remote_runtime(server: _MusicServer):
    store = InMemoryArtifactStore()
    client = RemoteAbstractCoreLLMClient(server_base_url="http://core.test", model="m", request_sender=server, artifact_store=store)
    rt = Runtime(
        run_store=InMemoryRunStore(),
        ledger_store=InMemoryLedgerStore(),
        artifact_store=store,
        effect_handlers=build_effect_handlers(llm=client, artifact_store=store),
        effect_policy=_retry_three_times(),
    )
    parent = WorkflowSpec("wf_parent", "done", {"done": lambda run, ctx: StepPlan(node_id="done", complete_output={"ok": True})})
    rid = rt.start(workflow=parent, vars={})
    rt.tick(workflow=parent, run_id=rid)
    return rt, rid, store


def test_a_remote_result_records_what_the_server_says_ran() -> None:
    rt, rid, store = _remote_runtime(_MusicServer())

    item = _music_item(get_abstractcore_run_facade(rt).generate_music(rid, prompt="a song", output={"provider": "minimax-music3"}))

    assert item["backend_id"] == "abstractmusic:minimax-music3"
    assert item["model"] == "AbstractFramework/minimax-music3-8bit"
    assert item["metadata"]["model_id_source"] == "default" and item["metadata"]["runtime"] == "mlx"
    assert item["metadata"]["caption"] == "café"  # percent-decoded
    stored = store.get_metadata(item["artifact_id"]).metadata
    assert stored["producer"]["model"] == "AbstractFramework/minimax-music3-8bit"
    assert stored["capability_metadata"]["model_id_source"] == "default"


@pytest.mark.parametrize(
    "status, named_by, source",
    [(400, "request", "provider"), (409, "host", "music_backend"), (409, "stored_route", "output.music route")],
)
def test_a_remote_refusal_is_typed_with_the_servers_sentence_and_never_retried(status, named_by, source) -> None:
    sentence = "Unknown music backend selector: 'typo'. Registered music backends: abstractmusic:minimax-music3."
    server = _MusicServer(
        status,
        {
            "message": sentence,
            "type": "request_refused",
            "code": "bad_request",
            "request_refused": True,
            "named_by": named_by,
            "named_by_source": source,
        },
    )
    rt, rid, _store = _remote_runtime(server)

    child = get_abstractcore_run_facade(rt).generate_music(rid, prompt="a song", output={"provider": "typo"})

    assert child.status == RunStatus.FAILED
    assert child.error == sentence and server.calls == 1
    details = child.error_details
    assert details["failure_kind"] == "request_refused"
    assert (details["named_by"], details["named_by_source"]) == (named_by, source)


def test_a_remote_server_error_without_the_refusal_flag_keeps_the_retry_policy() -> None:
    server = _MusicServer(503, {"message": "busy", "type": "http_error", "code": "service_unavailable"})
    rt, rid, _store = _remote_runtime(server)

    child = get_abstractcore_run_facade(rt).generate_music(rid, prompt="a song", output={"provider": "minimax-music3"})

    assert child.status == RunStatus.FAILED
    assert child.error_details["failure_kind"] == "generation_failed" and server.calls == 3


@pytest.mark.parametrize(
    "overrides, backend, model, problem_key",
    [
        # A proxy truncated the metadata header.
        ({"x-abstractcore-music-metadata": '{"backend":"abstractmusic:minimax-mus'}, "abstractmusic:minimax-music3",
         "AbstractFramework/minimax-music3-8bit", "metadata_error"),
        ({"x-abstractcore-music-metadata": '["not", "an", "object"]'}, "abstractmusic:minimax-music3",
         "AbstractFramework/minimax-music3-8bit", "metadata_error"),
        ({"x-abstractcore-music-metadata": None}, "abstractmusic:minimax-music3",
         "AbstractFramework/minimax-music3-8bit", "metadata_error"),
        ({"x-abstractcore-music-backend": "abstractmusic%FF%FEminimax"}, None,
         "AbstractFramework/minimax-music3-8bit", "backend_error"),
        ({"x-abstractcore-music-backend": None}, None, "AbstractFramework/minimax-music3-8bit", "backend_error"),
        # The model header cannot be read: the backend's own report (`model_id` in the metadata) still names it.
        ({"x-abstractcore-music-model": "AbstractFramework/minimax%0Amusic3"}, "abstractmusic:minimax-music3",
         "AbstractFramework/minimax-music3-8bit", "model_error"),
        ({"x-abstractcore-music-model": "AbstractFramework/minimax%0Amusic3",
          "x-abstractcore-music-metadata": '{"runtime":"mlx"}'}, "abstractmusic:minimax-music3", None, "model_error"),
    ],
    ids=["metadata-truncated", "metadata-not-an-object", "metadata-absent", "backend-unreadable", "backend-absent",
         "model-unreadable", "model-unreadable-no-report"],
)
def test_a_reporting_problem_never_fails_a_finished_remote_generation(overrides, backend, model, problem_key) -> None:
    server = _MusicServer(**overrides)
    rt, rid, store = _remote_runtime(server)

    item = _music_item(get_abstractcore_run_facade(rt).generate_music(rid, prompt="a song", output={"provider": "minimax-music3"}))

    assert server.calls == 1  # completed on the first post: nothing retried
    assert store.load(item["artifact_id"]).content == WAV
    assert item.get("backend_id") == backend and item.get("model") == model
    assert isinstance(item["metadata"][problem_key], str) and item["metadata"][problem_key]
    assert {"backend_error", "model_error", "metadata_error"} & set(item["metadata"]) == {problem_key}


def test_an_absent_model_header_means_the_backend_reported_no_model() -> None:
    rt, rid, _store = _remote_runtime(
        _MusicServer(**{"x-abstractcore-music-model": None, "x-abstractcore-music-metadata": '{"runtime":"mlx"}'})
    )

    item = _music_item(get_abstractcore_run_facade(rt).generate_music(rid, prompt="a song", output={"provider": "minimax-music3"}))

    assert item.get("model") is None and item["backend_id"] == "abstractmusic:minimax-music3"
    assert not {"backend_error", "model_error", "metadata_error"} & set(item["metadata"])
