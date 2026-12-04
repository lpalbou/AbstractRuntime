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


class _StubWeightsNotDownloaded(RuntimeError):
    """How AbstractMusic marks "the named model's weights are not on this machine": a refusal
    named by the HOST (its machine), not by the request; the same request fails until someone
    downloads the weights, so retrying it only repeats the failure."""

    request_refused = True
    named_by = "host"
    named_by_source = "model weights"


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
        if prompt == "the weights are not here":
            raise _StubWeightsNotDownloaded(f"{self.backend_id}: the weights of Stub/beta-full are not downloaded.")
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


class _HttpError(Exception):
    def __init__(self, status: int, body: Dict[str, Any]) -> None:
        super().__init__(f"HTTP {status}")
        self.response = type("R", (), {"status_code": status, "body": body, "json": lambda self: body})()


class _DiscoveryServer:
    """An AbstractCore 2.42.0 server's music discovery routes, as `server/app.py` answers them:
    `/v1/audio/music/models` filters by `provider` and answers an EMPTY list for a name it does
    not register; only `/v1/capabilities` lists the registered backends."""

    def __init__(self, *, refuse: Any = (), selection_route: bool = False) -> None:
        self.refuse = set(refuse)
        self.urls: List[str] = []
        # The next server (core worktree): `GET /v1/capabilities/{cap}/selection` and the
        # registry's `declared_models` in `GET /v1/capabilities`. Emulated with the stub plugin's
        # real CapabilityRegistry (the `stub_music` fixture must be active).
        self.selection_route = selection_route

    def get(self, url, *, headers, timeout):
        from urllib.parse import parse_qs, urlsplit

        self.urls.append(url)
        path = url.split("http://core.test", 1)[1].split("?", 1)[0]
        if path in self.refuse:
            raise _HttpError(401, {"detail": "Server-held credentials are configured, but inbound server auth was not used."})
        if path == "/v1/capabilities":
            out: Dict[str, Any] = {
                "ok": True,
                "backends": [{"capability": "music", "backend_id": bid, "priority": spec["priority"]} for bid, spec in STUB_BACKENDS.items()]
                + [{"capability": "voice", "backend_id": "stubvoice:one", "priority": 0}],
            }
            if self.selection_route:
                registry = discovery_queries._runtime_capability_registry(host_preferences=False)
                out["declared_models"] = {"music": registry.declared_models("music")}
            return out
        if path == "/v1/capabilities/music/selection":
            if not self.selection_route:
                raise _HttpError(404, {"error": {"message": "Not Found", "type": "http_error", "code": "not_found"}})
            names = {k: v[0] for k, v in parse_qs(urlsplit(url).query).items()}
            answer = discovery_queries.local_resolve_capability_selection("music", **names)
            if answer["available"] is False:
                details = answer["error_details"]
                raise _HttpError(
                    409 if details.get("named_by") == "stored_route" else 400,
                    {"error": {"message": answer["error"], "type": "request_refused", "request_refused": True,
                               "named_by": details.get("named_by"), "named_by_source": details.get("named_by_source")}},
                )
            return {"ok": True, "operation": "capability_selection", **{k: answer[k] for k in (
                "capability", "provider", "model", "route_backend", "route_model", "backend_id", "selected_model",
                "declaring_backends")},
                "registered_backends": [{k: v for k, v in r.items() if k != "name"} for r in answer["registered_backends"]]}
        records = _StubMusicBackend._records()
        if path == "/v1/audio/music/providers":
            return {"ok": True, "providers": [{"provider_id": r["provider_id"], "backend_id": r["backend_id"]} for r in records]}
        if path == "/v1/audio/music/provider-details":
            return {"ok": True, "provider_details": records}
        if path == "/v1/audio/music/models":
            wanted = (parse_qs(urlsplit(url).query).get("provider") or [None])[0]
            models = _StubMusicBackend(next(iter(STUB_BACKENDS)), []).list_models()
            if wanted:
                models = [m for m in models if wanted.lower().replace("_", "-") in {m["backend_id"], m["provider_id"]}]
            return {"ok": True, "models": models}
        raise AssertionError(url)


def _remote_discovery_client(server: _DiscoveryServer) -> RemoteAbstractCoreLLMClient:
    return RemoteAbstractCoreLLMClient(server_base_url="http://core.test", model="m", request_sender=server)


@pytest.mark.parametrize(
    "selector, backend_id, expected",
    [
        ("stubmusic:alpha", "stubmusic:alpha", {"alpha": ["Stub/alpha-1"]}),
        ("alpha", "stubmusic:alpha", {"alpha": ["Stub/alpha-1"]}),
        ("stubmusic:beta-song", "stubmusic:beta-song", {"beta-song": ["Stub/beta-8bit", "Stub/beta-full"]}),
        ("beta-song", "stubmusic:beta-song", {"beta-song": ["Stub/beta-8bit", "Stub/beta-full"]}),
        ("Beta_Song", "stubmusic:beta-song", {"beta-song": ["Stub/beta-8bit", "Stub/beta-full"]}),
    ],
)
def test_remote_music_models_select_a_backend_by_full_id_or_short_name(selector, backend_id, expected) -> None:
    payload = _remote_discovery_client(_DiscoveryServer()).list_music_models(provider=selector)

    assert payload["error"] is None and payload["error_details"] is None
    assert payload["backend_id"] == backend_id
    assert payload["models_by_provider"] == expected
    assert {row["backend_id"] for row in payload["registered_backends"]} == set(STUB_BACKENDS)


# ------------------------------------------------- (a) a listing's failure is typed like a run's


def test_a_listing_naming_an_unknown_backend_carries_the_typed_refusal(stub_music) -> None:
    payload = discovery_queries.local_list_music_models(provider="no-such-backend")

    details = payload["error_details"]
    assert details["failure_kind"] == "request_refused"
    assert details["named_by"] == "request" and details["named_by_source"] == "provider"
    assert details["message"] == payload["error"]  # the registry's sentence, unchanged
    assert payload["backend_id"] is None and payload["available"] is False
    assert {row["backend_id"] for row in payload["registered_backends"]} == set(STUB_BACKENDS)


def test_a_listing_that_succeeds_carries_no_failure_record(stub_music) -> None:
    assert discovery_queries.local_list_music_models(provider="alpha")["error_details"] is None
    assert discovery_queries.local_list_music_providers()["error_details"] is None


def test_a_listing_that_fails_below_is_a_generation_failure(stub_music, monkeypatch) -> None:
    def broken(*_a: Any, **_kw: Any) -> Any:
        raise RuntimeError("the plugin's discovery crashed")

    monkeypatch.setattr(_StubMusicBackend, "provider_details", broken)
    payload = discovery_queries.local_list_music_providers()

    assert payload["available"] is False
    assert payload["error_details"]["failure_kind"] == "generation_failed"
    assert payload["error_details"]["message"] == payload["error"] == "the plugin's discovery crashed"


def test_a_remote_listing_naming_an_unknown_backend_is_the_same_typed_refusal() -> None:
    """The server answers `/v1/audio/music/models?provider=<unknown>` with an empty list; the
    runtime resolves the name against the server's registered backends instead of reading
    that as "no models"."""
    payload = _remote_discovery_client(_DiscoveryServer()).list_music_models(provider="no-such-backend")

    assert payload["available"] is False and payload["models"] == []
    details = payload["error_details"]
    assert details["failure_kind"] == "request_refused"
    assert details["named_by"] == "request" and details["named_by_source"] == "provider"
    assert "'no-such-backend'" in payload["error"]
    assert "stubmusic:alpha" in payload["error"] and "stubmusic:beta-song" in payload["error"]


def test_a_remote_listing_whose_backends_cannot_be_read_says_so() -> None:
    server = _DiscoveryServer(refuse={"/v1/capabilities"})
    payload = _remote_discovery_client(server).list_music_models(provider="alpha")

    assert payload["available"] is False and payload["models"] == []
    assert payload["error_details"]["failure_kind"] == "generation_failed"
    assert "/v1/capabilities" in payload["error"] and payload["status_code"] == 401
    assert not any("/v1/audio/music/models" in url for url in server.urls)


# ------------------------------------------------- (b) the remote answer has the local fields


def test_remote_music_providers_carry_the_local_fields() -> None:
    remote = _remote_discovery_client(_DiscoveryServer()).list_music_providers()

    assert remote["error"] is None and remote["error_details"] is None
    assert remote["providers"] == ["alpha", "beta-song"]
    assert [r["backend_id"] for r in remote["provider_details"]] == list(STUB_BACKENDS)
    assert {(r["backend_id"], r["name"]) for r in remote["registered_backends"]} == {
        ("stubmusic:alpha", "alpha"),
        ("stubmusic:beta-song", "beta-song"),
    }
    assert [(r["backend_id"], r["model_id"]) for r in remote["declared_models"]] == [
        ("stubmusic:alpha", "Stub/alpha-1"),
        ("stubmusic:beta-song", "Stub/beta-8bit"),
        ("stubmusic:beta-song", "Stub/beta-full"),
    ]


def test_remote_music_providers_equal_the_local_answer(stub_music) -> None:
    local = discovery_queries.local_list_music_providers()
    remote = _remote_discovery_client(_DiscoveryServer()).list_music_providers()

    assert remote["providers"] == local["providers"]
    # The same models; locally they are the registry's declarations (`declared: true`), remotely
    # the models the plugin's records list (the server reports no declarations: `declared: null`).
    assert [(r["backend_id"], r["model_id"]) for r in remote["declared_models"]] == [
        (r["backend_id"], r["model_id"]) for r in local["declared_models"]
    ]
    assert {r["declared"] for r in local["declared_models"]} == {True}
    assert {r["declared"] for r in remote["declared_models"]} == {None}
    assert [(r["backend_id"], r["name"]) for r in remote["registered_backends"]] == [
        (r["backend_id"], r["name"]) for r in local["registered_backends"]
    ]


def test_a_remote_route_that_fails_makes_the_provider_listing_say_which() -> None:
    payload = _remote_discovery_client(_DiscoveryServer(refuse={"/v1/audio/music/provider-details"})).list_music_providers()

    assert payload["available"] is False
    assert "GET /v1/audio/music/provider-details" in payload["error"]
    assert payload["error_details"]["failure_kind"] == "generation_failed"
    assert payload["providers"] == ["alpha", "beta-song"]  # what the other routes said is kept
    assert payload["provider_details"] == [] and payload["declared_models"] == []


# ------------------------------------------------- (c) what the names a request gives select


@pytest.mark.parametrize("selector", ["stubmusic:beta-song", "beta-song", "BETA_SONG"])
def test_selection_of_a_backend_name(stub_music, selector) -> None:
    payload = discovery_queries.local_resolve_capability_selection("music", provider=selector)

    assert payload["available"] is True and payload["error_details"] is None
    assert payload["backend_id"] == "stubmusic:beta-song" and payload["selected_model"] is None
    assert payload["declaring_backends"] == []
    assert {row["backend_id"] for row in payload["registered_backends"]} == set(STUB_BACKENDS)


def test_selection_of_a_model_names_the_backend_that_declares_it(stub_music) -> None:
    payload = discovery_queries.local_resolve_capability_selection("music", model="stub/BETA-full")

    assert payload["backend_id"] == "stubmusic:beta-song"
    assert payload["selected_model"] == "Stub/beta-full"  # the backend's own spelling
    assert payload["declaring_backends"] == ["stubmusic:beta-song"]


@pytest.mark.parametrize(
    "provider, model, source",
    [
        ("no-such-backend", None, "provider"),
        ("alpha", "Stub/beta-8bit", "model"),
        (None, "Nobody/declares-this", "model"),
    ],
)
def test_selection_of_names_that_select_nothing_is_a_typed_refusal(stub_music, provider, model, source) -> None:
    payload = discovery_queries.local_resolve_capability_selection("music", provider=provider, model=model)

    assert payload["available"] is False and payload["backend_id"] is None
    details = payload["error_details"]
    assert details["failure_kind"] == "request_refused"
    assert details["named_by"] == "request" and details["named_by_source"] == source
    assert details["message"] == payload["error"]


def test_selection_of_a_model_two_backends_declare_lists_both(stub_music, monkeypatch) -> None:
    monkeypatch.setitem(STUB_BACKENDS["stubmusic:alpha"], "models", ["Stub/alpha-1", "Stub/beta-8bit"])
    payload = discovery_queries.local_resolve_capability_selection("music", model="Stub/beta-8bit")

    assert payload["error_details"]["failure_kind"] == "request_refused"
    assert payload["declaring_backends"] == ["stubmusic:alpha", "stubmusic:beta-song"]


def test_selection_needs_a_name() -> None:
    with pytest.raises(ValueError, match="provider"):
        discovery_queries.local_resolve_capability_selection("music", provider=" ", model=None)


def test_selection_ignores_a_host_preference_for_another_backend(stub_music, monkeypatch) -> None:
    # Discovery's voice/vision preferences come from the environment; a request's own names
    # are answered without them (they apply to what a request leaves unnamed).
    seen: List[Any] = []
    original = discovery_queries._runtime_capability_registry

    def spy(**kwargs: Any) -> Any:
        seen.append(kwargs)
        return original(**kwargs)

    monkeypatch.setattr(discovery_queries, "_runtime_capability_registry", spy)
    discovery_queries.local_resolve_capability_selection("music", provider="alpha")
    assert seen == [{"host_preferences": False}]


def test_selection_through_the_discovery_facade(stub_music) -> None:
    from types import SimpleNamespace

    from abstractruntime.integrations.abstractcore import get_abstractcore_discovery_facade

    runtime = SimpleNamespace(_abstractcore_llm_client=_client(InMemoryArtifactStore()))
    facade = get_abstractcore_discovery_facade(runtime)

    assert facade.resolve_capability_selection("music", provider="alpha")["backend_id"] == "stubmusic:alpha"
    refused = facade.resolve_capability_selection("music", provider="gamma")
    assert refused["error_details"]["failure_kind"] == "request_refused"


@pytest.mark.parametrize("selector", ["stubmusic:alpha", "Alpha"])
def test_remote_selection_of_a_backend_name(selector) -> None:
    payload = _remote_discovery_client(_DiscoveryServer()).resolve_capability_selection("music", provider=selector)

    assert payload["available"] is True and payload["backend_id"] == "stubmusic:alpha"
    assert payload["source"] == "abstractcore.remote"


def test_remote_selection_of_an_unknown_backend_is_the_local_refusal(stub_music) -> None:
    remote = _remote_discovery_client(_DiscoveryServer()).resolve_capability_selection("music", provider="gamma")
    local = discovery_queries.local_resolve_capability_selection("music", provider="gamma")

    for answer in (remote, local):
        assert answer["error_details"]["failure_kind"] == "request_refused"
        assert answer["error_details"]["named_by_source"] == "provider"
    assert remote["error"] == local["error"]


def test_remote_selection_of_a_model_is_not_supported_and_not_a_refusal() -> None:
    payload = _remote_discovery_client(_DiscoveryServer()).resolve_capability_selection("music", model="Stub/alpha-1")

    assert payload["available"] is False and payload["supported"] is False
    assert payload["error_details"]["failure_kind"] == "generation_failed"
    assert "does not report which models" in payload["error"]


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


def _node_output(config: Dict[str, Any]) -> Dict[str, Any]:
    flow = _music_flow(config)
    run = RunState(run_id="r", workflow_id=flow.workflow_id, status=RunStatus.RUNNING, current_node="music", vars={"_temp": {}})
    return flow.nodes["music"](run, None).effect.payload["output"]


LYRICS = "[intro]\n(instrumental)\n\n[verse]\nCity lights, I'm walking home\n  under the rain, \n\n[chorus]\nLa la la — ça va\n"


def test_the_generate_music_node_compiles_every_request_field_with_its_type() -> None:
    output = _node_output(
        {
            "prompt": "an upbeat pop song",
            "music_provider": "minimax-music3",
            "music_model": "AbstractFramework/minimax-music3-8bit",
            "lyrics": LYRICS,
            "duration_s": 360,
            "seed": "12345678901234567891",
            "instrumental": "false",
            "bpm": 92,
            "keyscale": "C major",
            "timesignature": "4/4",
            "vocal_language": "en",
            "extra": {"allow_early_end": True, "fade_out_s": 0},
        }
    )

    assert output["provider"] == "minimax-music3" and output["model"] == "AbstractFramework/minimax-music3-8bit"
    assert output["lyrics"] == LYRICS.strip()  # every line, tag and inner space kept
    assert output["duration_s"] == 360.0
    assert output["seed"] == 12345678901234567891  # every digit (a float round trip loses them)
    assert output["instrumental"] is False
    assert output["bpm"] == 92.0  # a number is sent as a float, as 0.23.0 sent it
    assert (output["keyscale"], output["timesignature"], output["vocal_language"]) == ("C major", "4/4", "en")
    assert output["allow_early_end"] is True and output["fade_out_s"] == 0  # a 0 (no fade) is sent
    assert "extra" not in output and "format" not in output


@pytest.mark.parametrize(
    "key, value, expected",
    [
        ("seed", 7.0, 7),
        ("seed", "42", 42),
        ("duration_s", "12.5", 12.5),
        ("duration_s", 12.5, 12.5),
        ("bpm", "120", 120.0),
        ("seed", "7.0", 7),  # 0.23.0 read it as 7: it still is
        ("duration_s", 30, 30.0),
        ("instrumental", 2, True),  # 0.23.0 read any other number as true: it still is
        ("instrumental", "TRUE", True),
        ("num_inference_steps", 30, 30),
        ("guidance_scale", "1.5", 1.5),
        ("instrumental", True, True),
        ("instrumental", "yes", True),
        ("instrumental", 0, False),
    ],
)
def test_the_generate_music_node_reads_numbers_and_flags_as_stated(key, value, expected) -> None:
    assert _node_output({"prompt": "a song", key: value})[key] == expected


@pytest.mark.parametrize(
    "key, value",
    [
        ("seed", 7.5),  # used to become 7
        ("seed", "abc"),  # used to be dropped: the backend then drew its own seed
        ("duration_s", "long"),
        ("bpm", True),
        ("num_inference_steps", 2.5),
        ("sample_rate", "44.1k"),
        ("instrumental", "maybe"),  # used to be read as false
        ("planning", "sometimes"),
    ],
)
def test_the_generate_music_node_fails_on_a_value_it_cannot_read(key, value) -> None:
    with pytest.raises(ValueError, match=f"`{key}`"):
        _node_output({"prompt": "a song", key: value})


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


def test_weights_that_are_not_downloaded_are_a_host_refusal_never_retried(stub_music) -> None:
    store = InMemoryArtifactStore()
    rt, rid = _runtime(store, effect_policy=_retry_three_times())

    child = get_abstractcore_run_facade(rt).generate_music(rid, prompt="the weights are not here", output={"provider": "beta-song"})

    assert child.status == RunStatus.FAILED
    details = child.error_details
    assert details["failure_kind"] == "request_refused"
    assert (details["named_by"], details["named_by_source"]) == ("host", "model weights")
    assert details["message"] == child.error and "not downloaded" in child.error
    assert len(stub_music) == 1 and _llm_call_attempts(rt, child.run_id) == 1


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


# ------------------------------------------------- every model a backend runs, downloaded or not


def test_declared_models_are_the_registrys_declarations_with_the_plugins_weight_verdict(stub_music, monkeypatch) -> None:
    """A model declared to the registry only (its plugin's record does not list it) is listed;
    `downloaded` is the plugin's verdict where it gives one."""
    records = _StubMusicBackend._records()
    records[1]["metadata"] = {"models": ["Stub/beta-8bit"], "cached_models": ["stub/BETA-8bit"]}
    monkeypatch.setattr(_StubMusicBackend, "provider_details", lambda self, task=None: records)

    rows = discovery_queries.local_list_music_providers()["declared_models"]

    assert [(r["backend_id"], r["model_id"], r["downloaded"], r["declared"]) for r in rows] == [
        ("stubmusic:alpha", "Stub/alpha-1", None, True),  # its record gives no verdict
        ("stubmusic:beta-song", "Stub/beta-8bit", True, True),
        ("stubmusic:beta-song", "Stub/beta-full", False, True),  # declared only: listed, not downloaded
    ]
    assert {r["remote"] for r in rows} == {False}  # as declared


def test_a_backend_that_runs_any_checkpoint_lists_its_plugins_models_as_not_declared(stub_music, monkeypatch) -> None:
    from abstractcore.capabilities.registry import CapabilityRegistry

    plugins = CapabilityRegistry._ensure_plugins_loaded

    def any_checkpoint(registry: Any) -> None:
        plugins(registry)
        registry.declare_models("music", "stubmusic:alpha", [])

    monkeypatch.setattr(CapabilityRegistry, "_ensure_plugins_loaded", any_checkpoint)
    rows = discovery_queries.local_list_music_providers()["declared_models"]

    assert [(r["model_id"], r["declared"]) for r in rows if r["backend_id"] == "stubmusic:alpha"] == [("Stub/alpha-1", False)]


def test_the_models_of_a_backend_include_every_declared_one_with_whether_it_can_run(stub_music, monkeypatch) -> None:
    """`models` stays "can run now"; `declared_models` adds the ones that cannot yet, from ONE
    discovery round (the plugin's `provider_details` is not asked: it probes remote services)."""
    usable_only = [m for m in _StubMusicBackend(next(iter(STUB_BACKENDS)), []).list_models() if m["model_id"] != "Stub/beta-full"]
    monkeypatch.setattr(_StubMusicBackend, "list_models", lambda self, **_kw: usable_only)

    def not_asked(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("list_music_models runs one discovery round")

    for name in ("provider_details", "available_providers"):
        monkeypatch.setattr(_StubMusicBackend, name, not_asked)

    payload = discovery_queries.local_list_music_models(provider="beta-song")

    assert payload["error"] is None
    assert payload["models_by_provider"] == {"beta-song": ["Stub/beta-8bit"]}
    # Runnable now: its weights are here; the other: not known from this listing.
    assert [(r["model_id"], r["downloaded"], r["usable"], r["declared"]) for r in payload["declared_models"]] == [
        ("Stub/beta-8bit", True, True, True),
        ("Stub/beta-full", None, False, True),
    ]


# ------------------------------------------------- selection reads declarations only


def test_selection_builds_no_backend_and_runs_no_discovery(stub_music, monkeypatch) -> None:
    built: List[str] = []
    original = _StubMusicBackend.__init__

    def counting(self: Any, backend_id: str, calls: List[Dict[str, Any]]) -> None:
        built.append(backend_id)
        original(self, backend_id, calls)

    monkeypatch.setattr(_StubMusicBackend, "__init__", counting)
    for names in ({"provider": "alpha"}, {"model": "Stub/beta-full"}, {"provider": "gamma"}, {"route_backend": "beta-song"}):
        discovery_queries.local_resolve_capability_selection("music", **names)

    assert built == []  # no backend instance: no discovery, no remote probe, no model


@pytest.mark.parametrize(
    "names, backend_id, model",
    [
        ({"route_backend": "beta-song"}, "stubmusic:beta-song", None),
        ({"route_model": "Stub/beta-full"}, "stubmusic:beta-song", "Stub/beta-full"),
        ({"route_backend": "beta-song", "route_model": "Stub/beta-8bit"}, "stubmusic:beta-song", "Stub/beta-8bit"),
        # The request's names decide; the route only fills what they leave unnamed.
        ({"provider": "alpha", "route_backend": "a-backend-that-is-gone"}, "stubmusic:alpha", None),
        ({"provider": "beta-song", "route_model": "Stub/beta-full"}, "stubmusic:beta-song", "Stub/beta-full"),
    ],
)
def test_selection_judges_a_stored_route_as_a_request_inherits_it(stub_music, names, backend_id, model) -> None:
    payload = discovery_queries.local_resolve_capability_selection("music", **names)

    assert payload["available"] is True, payload["error"]
    assert (payload["backend_id"], payload["selected_model"]) == (backend_id, model)


@pytest.mark.parametrize(
    "names",
    [{"route_backend": "a-backend-that-is-gone"}, {"route_backend": "alpha", "route_model": "Stub/beta-full"}],
)
def test_a_stale_stored_route_is_a_refusal_named_by_the_route(stub_music, names) -> None:
    payload = discovery_queries.local_resolve_capability_selection("music", **names)

    details = payload["error_details"]
    assert details["failure_kind"] == "request_refused"
    assert (details["named_by"], details["named_by_source"]) == ("stored_route", "output.music route")


def test_a_remote_stale_stored_route_is_the_local_refusal(stub_music) -> None:
    local = discovery_queries.local_resolve_capability_selection("music", route_backend="gone")
    remote = _remote_discovery_client(_DiscoveryServer()).resolve_capability_selection("music", route_backend="gone")

    assert remote["error"] == local["error"]
    assert remote["error_details"]["named_by"] == "stored_route"
    assert remote["error_details"]["named_by_source"] == "output.music route"


# ------------------------------------------------- the node: every key it carries is read


@pytest.mark.parametrize(
    "key, value, expected",
    [
        ("allow_early_end", True, True),
        ("allow_early_end", "false", False),
        ("structure_fill", False, False),
        ("silence_after_song_end", "yes", True),
        ("fade_out_s", 2.5, 2.5),
        ("fade_out_s", 0, 0),
    ],
)
def test_the_generate_music_node_sends_minimax_options_as_inputs_of_their_own(key, value, expected) -> None:
    output = _node_output({"prompt": "a song", key: value})

    assert output[key] == expected


def test_an_input_set_both_as_a_field_and_in_extra_is_refused() -> None:
    with pytest.raises(ValueError, match="fade_out_s"):
        _node_output({"prompt": "a song", "fade_out_s": 1, "extra": {"fade_out_s": 2}})


def _music_flow_with(data: Dict[str, Any]) -> Any:
    return compile_visualflow(
        {
            "id": "vf_music",
            "name": "vf_music",
            "entryNode": "music",
            "nodes": [{"id": "music", "type": "generate_music", "data": {"nodeType": "generate_music", **data}}],
            "edges": [],
        }
    )


@pytest.mark.parametrize(
    "data, key",
    [
        ({"effectConfig": {"prompt": "a song", "music_providr": "acestep"}}, "music_providr"),
        ({"effectConfig": {"prompt": "a song", "fade_out": 2}}, "fade_out"),
        ({"effectConfig": {}, "pinDefaults": {"ar_temperature": 0.9}}, "ar_temperature"),
        (
            {"effectConfig": {}, "inputs": [{"id": "exec-in", "type": "execution"}, {"id": "allow_early_ending", "type": "boolean"}]},
            "allow_early_ending",
        ),
    ],
    ids=["config-key", "config-typo", "pin-default", "declared-pin"],
)
def test_a_key_the_node_carries_and_does_not_read_fails_that_node_when_it_runs(stub_music, data, key) -> None:
    """The flow compiles (a host that loads saved flows keeps it listed); the node fails when it
    runs, as a typed refusal naming the key and the keys it reads; nothing is generated."""
    flow = _music_flow_with(data)  # compiles
    rt, _rid = _runtime(InMemoryArtifactStore(), effect_policy=_retry_three_times())
    rid = rt.start(workflow=flow, vars={})
    state = rt.tick(workflow=flow, run_id=rid, max_steps=100)

    stored = rt.run_store.load(rid)
    assert state.status == RunStatus.FAILED and stored.status == RunStatus.FAILED
    assert f"generate_music does not read '{key}'" in stored.error and "music_provider" in stored.error
    details = stored.error_details
    assert details["failure_kind"] == "request_refused"
    assert (details["named_by"], details["named_by_source"]) == ("request", key)
    assert stub_music == []
    assert len([r for r in rt.ledger_store.list(rid) if r.get("status") == "failed"]) == 1


def test_a_node_with_an_unknown_key_does_not_affect_the_nodes_before_it(stub_music) -> None:
    flow = compile_visualflow(
        {
            "id": "vf_two",
            "name": "vf_two",
            "entryNode": "first",
            "nodes": [
                {"id": "first", "type": "generate_music", "data": {"nodeType": "generate_music",
                 "effectConfig": {"prompt": "one", "music_provider": "alpha"}}},
                {"id": "second", "type": "generate_music", "data": {"nodeType": "generate_music",
                 "effectConfig": {"prompt": "two", "music_providr": "alpha"}}},
            ],
            "edges": [{"id": "e", "source": "first", "sourceHandle": "exec-out", "target": "second", "targetHandle": "exec-in"}],
        }
    )
    rt, _rid = _runtime(InMemoryArtifactStore())
    state = rt.tick(workflow=flow, run_id=rt.start(workflow=flow, vars={}), max_steps=100)

    assert [c["prompt"] for c in stub_music] == ["one"]  # the first node ran
    assert state.status == RunStatus.FAILED and state.error_details["named_by_source"] == "music_providr"


def test_every_pin_of_the_editors_generate_music_node_is_read() -> None:
    pins = [
        "prompt", "music_provider", "music_model", "lyrics", "duration_s", "format", "seed", "num_inference_steps",
        "guidance_scale", "instrumental", "enhance_prompt", "structure_prompt", "auto_lyrics", "text_planner_mode",
        "vocal_language", "negative_prompt", "sample_rate", "bpm", "keyscale", "timesignature", "composition_plan",
        "positive_styles", "negative_styles", "planning", "extra", "allow_early_end", "fade_out_s",
        "structure_fill", "silence_after_song_end",
    ]
    _music_flow_with({"effectConfig": {}, "inputs": [{"id": "exec-in", "type": "execution"}, *({"id": p} for p in pins)]})


@pytest.mark.parametrize(
    "key, value",
    [("lyrics", 12), ("keyscale", ["C", "major"]), ("extra", "fade_out_s=2"), ("composition_plan", "verse, chorus")],
)
def test_a_text_or_object_input_of_the_wrong_type_fails_the_node(key, value) -> None:
    with pytest.raises(ValueError, match=f"`{key}`"):
        _node_output({"prompt": "a song", key: value})


# ------------------------------------------------- what ran, on the node and with the artifact


def test_the_node_output_and_the_artifact_say_which_backend_and_model_ran(stub_music) -> None:
    from abstractruntime.visualflow_compiler.compiler import _sync_effect_results_to_node_outputs, compile_flow
    from abstractruntime.visualflow_compiler.visual.executor import visual_to_flow
    from abstractruntime.visualflow_compiler.visual.models import load_visualflow_json

    store = InMemoryArtifactStore()
    rt, _rid = _runtime(store)
    flow = visual_to_flow(
        load_visualflow_json(
            {
                "id": "vf_music",
                "name": "vf_music",
                "entryNode": "music",
                "nodes": [
                    {
                        "id": "music",
                        "type": "generate_music",
                        "data": {
                            "nodeType": "generate_music",
                            "effectConfig": {"prompt": "a song", "music_provider": "beta-song", "duration_s": 10},
                        },
                    }
                ],
                "edges": [],
            }
        )
    )
    spec = compile_flow(flow)
    rid = rt.start(workflow=spec, vars={})
    state = rt.tick(workflow=spec, run_id=rid)

    assert state.status == RunStatus.COMPLETED, state.error
    _sync_effect_results_to_node_outputs(state, flow)
    out = flow.run_data(state).node_outputs["music"]
    assert out["backend_id"] == "stubmusic:beta-song"
    assert out["model"] == "Stub/beta-8bit"  # what the backend reported running
    assert out["model_id_source"] == "backend default"
    assert {k: out["meta"][k] for k in ("backend_id", "model", "model_id_source")} == {
        "backend_id": "stubmusic:beta-song",
        "model": "Stub/beta-8bit",
        "model_id_source": "backend default",
    }
    producer = store.get_metadata(out["artifact_id"]).metadata["producer"]
    assert (producer["backend"], producer["model"], producer["model_id_source"]) == (
        "stubmusic:beta-song",
        "Stub/beta-8bit",
        "backend default",
    )


# ------------------------------------------------- an explicit download of a declared music model


def test_an_explicit_music_model_download_passes_through_unchanged(monkeypatch) -> None:
    """The host's download and probe calls reach AbstractCore's materializer with the backend
    and model as given, and its answer (the plugin's `download_plan` included) comes back as is."""
    from types import SimpleNamespace

    from abstractruntime.integrations.abstractcore import config_facade

    plan = {"repo_id": "Stub/beta-full", "allow_patterns": ["lm/*", "vae/*"], "revision": None, "size_bytes": 123}
    calls: List[Any] = []

    class _Answer:
        def __init__(self, **fields: Any) -> None:
            self.fields = fields

        def to_dict(self) -> Dict[str, Any]:
            return dict(self.fields)

    def download(provider: str, artifact: str, **kwargs: Any) -> _Answer:
        calls.append(("download", provider, artifact, kwargs))
        return _Answer(provider=provider, artifact=artifact, ok=True, status="planned", download_plan=plan)

    def probe(provider: str, model: str, *, base_url: Any = None) -> _Answer:
        calls.append(("probe", provider, model, base_url))
        return _Answer(provider=provider, artifact=model, status="absent", downloadable=True, download_plan=plan)

    monkeypatch.setattr(config_facade, "_model_materializer", lambda: SimpleNamespace(download=download, probe=probe))

    out = config_facade.download_model_artifact("beta-song", "Stub/beta-full", dry_run=True)
    presence = config_facade.probe_model_presence("stubmusic:beta-song", "Stub/beta-full")

    assert calls == [
        ("download", "beta-song", "Stub/beta-full", {"progress_cb": None, "base_url": None, "dry_run": True}),
        ("probe", "stubmusic:beta-song", "Stub/beta-full", None),
    ]
    assert out["download_plan"] == plan and out["status"] == "planned"
    assert presence["download_plan"] == plan and presence["downloadable"] is True


# ------------------------------------------------- saved flows keep compiling


# A `generate_music` node exactly as the gateway ships it (bundle
# `abstractassistant-orchestrator@0.0.15.flow`, `flows/c53b1579.json`): no config, four data pins
# wired from other nodes.
SHIPPED_GENERATE_MUSIC_NODE: Dict[str, Any] = {
    "data": {
        "headerColor": "#0EA5A4",
        "icon": "&#x1F3B5;",
        "inputs": [
            {"id": "exec-in", "label": "", "type": "execution"},
            {"id": "prompt", "label": "prompt", "type": "string"},
            {"id": "music_provider", "label": "music_provider", "type": "provider_music"},
            {"id": "music_model", "label": "music_model", "type": "model"},
            {"id": "duration_s", "label": "duration_s", "type": "number"},
        ],
        "label": "Generate Music",
        "nodeType": "generate_music",
        "outputs": [
            {"id": "exec-out", "label": "", "type": "execution"},
            {"id": "music_artifact", "label": "music_artifact", "type": "artifact_audio"},
            {"id": "audio_artifact", "label": "audio_artifact", "type": "artifact_audio"},
            {"id": "artifact_ref", "label": "artifact_ref", "type": "artifact"},
            {"id": "artifact_id", "label": "artifact_id", "type": "string"},
            {"id": "content_type", "label": "content_type", "type": "string"},
            {"id": "outputs", "label": "outputs", "type": "object"},
            {"id": "meta", "label": "meta", "type": "object"},
            {"id": "success", "label": "success", "type": "boolean"},
        ],
    },
    "headerColor": None,
    "icon": None,
    "id": "generate_music",
    "inputs": [],
    "label": None,
    "outputs": [],
    "position": {"x": 820.0, "y": 1080.0},
    "type": "generate_music",
}


@pytest.mark.parametrize(
    "values, expected",
    [
        ({"prompt": "a song"}, {}),
        (
            {"prompt": "a song", "music_provider": "minimax-music3", "music_model": "AbstractFramework/minimax-music3-8bit", "duration_s": 30},
            {"provider": "minimax-music3", "model": "AbstractFramework/minimax-music3-8bit", "duration_s": 30.0},
        ),
        ({"prompt": "a song", "music_provider": "", "music_model": "", "duration_s": ""}, {}),  # "" = not set
        ({"prompt": "a song", "duration_s": "45"}, {"duration_s": 45.0}),
        ({"prompt": "a song", "duration_s": 0}, {"duration_s": 0.0}),
    ],
)
def test_a_shipped_generate_music_node_compiles_and_sends_what_0_23_0_sent(values, expected) -> None:
    import copy

    node = copy.deepcopy(SHIPPED_GENERATE_MUSIC_NODE)
    node["data"]["pinDefaults"] = dict(values)  # the values its wires carry
    flow = compile_visualflow({"id": "vf", "name": "vf", "entryNode": "generate_music", "nodes": [node], "edges": []})
    run = RunState(run_id="r", workflow_id=flow.workflow_id, status=RunStatus.RUNNING, current_node="generate_music", vars={"_temp": {}})

    output = flow.nodes["generate_music"](run, None).effect.payload["output"]

    assert output == {"modality": "music", "task": "music_generation", **expected}


@pytest.mark.parametrize(
    "data, sent",
    [
        # Legacy conversion of an `llm_call` music node: its text route, never sent.
        ({"effectConfig": {"prompt": "a song", "runtime_provider": "lmstudio", "runtime_model": "qwen"}}, {}),
        # `provider` / `model` are the music backend and model under their older names.
        ({"effectConfig": {"prompt": "a song", "provider": "acestep", "model": "ace-step"}}, {"provider": "acestep", "model": "ace-step"}),
        ({"effectConfig": {}, "pinDefaults": {"prompt": "a song", "provider": "acestep"}}, {"provider": "acestep"}),
        # `music_provider` wins over the older name, as in the editor.
        ({"effectConfig": {"prompt": "a song", "music_provider": "alpha", "provider": "acestep"}}, {"provider": "alpha"}),
    ],
    ids=["legacy-conversion", "legacy-config", "legacy-pin-default", "music-provider-wins"],
)
def test_keys_published_editors_wrote_compile_and_mean_what_the_editor_meant(data, sent) -> None:
    flow = _music_flow_with(data)
    run = RunState(run_id="r", workflow_id=flow.workflow_id, status=RunStatus.RUNNING, current_node="music", vars={"_temp": {}})

    output = flow.nodes["music"](run, None).effect.payload["output"]

    assert {k: output[k] for k in ("provider", "model") if k in output} == sent
    assert not {"runtime_provider", "runtime_model"} & set(output)


def test_a_provider_the_previous_node_passed_along_is_not_the_music_backend() -> None:
    """Only the node's own `provider` (its config, a pin or pin default it declares) is read,
    never a key of the payload the previous node handed on (a text node's `provider`)."""
    flow = _music_flow_with({"effectConfig": {"prompt": "a song"}})
    run = RunState(run_id="r", workflow_id=flow.workflow_id, status=RunStatus.RUNNING, current_node="music",
                   vars={"_temp": {}, "_last_output": {"provider": "lmstudio", "model": "qwen"}})

    output = flow.nodes["music"](run, None).effect.payload["output"]

    assert "provider" not in output and "model" not in output


def test_ignored_keys_stay_named_in_the_node_meta_after_the_run(stub_music) -> None:
    from abstractruntime.visualflow_compiler.compiler import _sync_effect_results_to_node_outputs, compile_flow
    from abstractruntime.visualflow_compiler.visual.executor import visual_to_flow
    from abstractruntime.visualflow_compiler.visual.models import load_visualflow_json

    rt, _rid = _runtime(InMemoryArtifactStore())
    flow = visual_to_flow(
        load_visualflow_json(
            {
                "id": "vf_music",
                "name": "vf_music",
                "entryNode": "music",
                "nodes": [
                    {
                        "id": "music",
                        "type": "generate_music",
                        "data": {
                            "nodeType": "generate_music",
                            "effectConfig": {
                                "prompt": "a song",
                                "music_provider": "alpha",
                                "provider": "beta-song",  # the older name, overridden: named
                                "runtime_provider": "lmstudio",
                            },
                        },
                    }
                ],
                "edges": [],
            }
        )
    )
    spec = compile_flow(flow)
    state = rt.tick(workflow=spec, run_id=rt.start(workflow=spec, vars={}))

    assert state.status == RunStatus.COMPLETED, state.error
    _sync_effect_results_to_node_outputs(state, flow)
    meta = flow.run_data(state).node_outputs["music"]["meta"]
    assert meta["ignored_keys"] == ["provider", "runtime_provider"] and meta["backend_id"] == "stubmusic:alpha"


# ------------------------------------------------- the next server: its own selection route


@pytest.mark.parametrize(
    "names",
    [
        {"provider": "Beta_Song"},
        {"model": "stub/BETA-full"},
        {"provider": "beta-song", "model": "Stub/beta-8bit"},
        {"route_backend": "alpha"},
        {"route_model": "Stub/beta-full"},
        {"provider": "gamma"},
        {"provider": "alpha", "model": "Stub/beta-full"},
        {"model": "Nobody/declares-this"},
        {"route_backend": "gone"},
    ],
)
def test_remote_selection_through_the_servers_route_equals_the_local_answer(stub_music, names) -> None:
    """A model name resolves remotely too when the server has `/v1/capabilities/{cap}/selection`."""
    server = _DiscoveryServer(selection_route=True)
    remote = _remote_discovery_client(server).resolve_capability_selection("music", **names)
    local = discovery_queries.local_resolve_capability_selection("music", **names)

    assert any("/v1/capabilities/music/selection" in url for url in server.urls)
    for key in ("available", "backend_id", "selected_model", "error"):
        assert remote[key] == local[key], key
    # A refusal body carries the sentence only: `declaring_backends` is the server's on success.
    assert remote["declaring_backends"] == (local["declaring_backends"] if local["available"] else [])
    if local["error_details"]:
        for key in ("failure_kind", "named_by", "named_by_source"):
            assert remote["error_details"].get(key) == local["error_details"].get(key), key
    assert "supported" not in remote


def test_remote_listings_use_the_servers_declarations_when_it_gives_them(stub_music) -> None:
    client = _remote_discovery_client(_DiscoveryServer(selection_route=True))
    providers = client.list_music_providers()
    models = client.list_music_models(provider="beta-song")
    local = discovery_queries.local_list_music_providers()

    assert [(r["backend_id"], r["model_id"], r["declared"]) for r in providers["declared_models"]] == [
        (r["backend_id"], r["model_id"], r["declared"]) for r in local["declared_models"]
    ]
    assert [(r["model_id"], r["usable"]) for r in models["declared_models"]] == [
        ("Stub/beta-8bit", True),
        ("Stub/beta-full", True),
    ]


# ------------------------------------------------- the download plan on every declared row


def test_every_declared_row_carries_its_download_plan_or_null(stub_music, monkeypatch) -> None:
    """The plan is read from the backend's one declaration (`declared_models(...)[backend]
    ["downloads"]`); a model with none, and every model with AbstractCore 2.42.0 (whose
    declarations have no `downloads`), says null."""
    from abstractcore.capabilities.registry import CapabilityRegistry

    plugins = CapabilityRegistry._ensure_plugins_loaded
    plan = {"repo_id": "Stub/beta-full", "allow_patterns": ["lm/*"], "size_bytes": 123,
            "requires": [{"repo_id": "Stub/vae", "size_bytes": 5}]}

    def with_plans(registry: Any) -> None:
        plugins(registry)
        # The mapping form states downloads; 2.42.0 reads only its keys (the model ids).
        registry.declare_models("music", "stubmusic:beta-song", {"Stub/beta-8bit": None, "Stub/beta-full": {"download": plan}}, remote=False)

    monkeypatch.setattr(CapabilityRegistry, "_ensure_plugins_loaded", with_plans)
    registry = discovery_queries._runtime_capability_registry(host_preferences=False)
    stated = "downloads" in (registry.declared_models("music").get("stubmusic:beta-song") or {})
    full = None
    if stated:
        full = {"repo_id": "Stub/beta-full", "allow_patterns": ["lm/*"], "revision": None, "size_bytes": 123}
        full["requires"] = registry.declared_models("music")["stubmusic:beta-song"]["downloads"]["Stub/beta-full"]["requires"]
    expected = {"Stub/alpha-1": None, "Stub/beta-8bit": None, "Stub/beta-full": full}

    providers = discovery_queries.local_list_music_providers()["declared_models"]
    models = discovery_queries.local_list_music_models(provider="beta-song")["declared_models"]

    assert {r["model_id"]: r["download"] for r in providers} == expected
    assert {r["model_id"]: r["download"] for r in models} == {k: v for k, v in expected.items() if k != "Stub/alpha-1"}
    if stated:
        assert full["requires"][0]["repo_id"] == "Stub/vae"


def test_remote_rows_carry_the_servers_download_plans() -> None:
    class _Server(_DiscoveryServer):
        def get(self, url, *, headers, timeout):
            out = super().get(url, headers=headers, timeout=timeout)
            if url.endswith("/v1/capabilities"):
                out = dict(out)
                # The server's one declaration per backend (`declared_models`), downloads included.
                out["declared_models"] = {"music": {bid: {"models": spec["models"], "remote": False} for bid, spec in STUB_BACKENDS.items()}}
                out["declared_models"]["music"]["stubmusic:alpha"]["downloads"] = {
                    "Stub/alpha-1": {"repo_id": "Stub/alpha-1", "size_bytes": 7, "requires": ["Stub/vae"]}
                }
            return out

    rows = _remote_discovery_client(_Server()).list_music_providers()["declared_models"]

    assert {r["model_id"]: (r["download"] or {}).get("size_bytes") for r in rows} == {
        "Stub/alpha-1": 7,
        "Stub/beta-8bit": None,
        "Stub/beta-full": None,
    }
    assert [r["declared"] for r in rows] == [True, True, True]
    assert rows[0]["download"]["requires"] == ["Stub/vae"]



# ------------------------------------------------- a value the node cannot use fails the run, typed


def _tick_music_node(stub_music: Any, config: Dict[str, Any]) -> Any:
    """Start and tick a `generate_music` flow as the gateway's runner does
    (`Runtime.tick(workflow=, run_id=, max_steps=)`)."""
    store = InMemoryArtifactStore()
    rt, _rid = _runtime(store, effect_policy=_retry_three_times())
    flow = _music_flow({"prompt": "a song", "music_provider": "alpha", **config})
    rid = rt.start(workflow=flow, vars={})
    state = rt.tick(workflow=flow, run_id=rid, max_steps=100)
    return rt, rid, state


@pytest.mark.parametrize(
    "config, source",
    [
        ({"seed": 7.5}, "seed"),
        ({"seed": "abc"}, "seed"),
        ({"seed": True}, "seed"),
        ({"duration_s": "ten"}, "duration_s"),
        ({"instrumental": "maybe"}, "instrumental"),
        ({"lyrics": 12}, "lyrics"),
        ({"fade_out_s": 1, "extra": {"fade_out_s": 2}}, "extra"),
        ({"music_backend": "acestep"}, "music_backend"),
    ],
)
def test_a_value_the_node_cannot_use_fails_the_run_as_a_typed_refusal(stub_music, config, source) -> None:
    rt, rid, state = _tick_music_node(stub_music, config)

    stored = rt.run_store.load(rid)
    assert state.status == RunStatus.FAILED and stored.status == RunStatus.FAILED
    assert source in stored.error and str(next(iter(config.values()))) in stored.error  # the input and its value
    details = stored.error_details
    assert details["failure_kind"] == "request_refused"
    assert (details["named_by"], details["named_by_source"]) == ("request", source)
    assert details["message"] == stored.error
    assert stub_music == []  # nothing generated
    failed = [r for r in rt.ledger_store.list(rid) if r.get("status") == "failed"]
    assert len(failed) == 1 and failed[0]["result"]["error_details"] == details  # one attempt, on the ledger


def test_another_exception_from_a_node_still_propagates(stub_music) -> None:
    """Only a refusal is turned into a failed run here; anything else keeps today's path (the
    gateway's runner marks the run failed with the exception's text)."""
    store = InMemoryArtifactStore()
    rt, _rid = _runtime(store)

    class _Boom:
        def __call__(self, *_a: Any, **_kw: Any) -> Any:
            raise RuntimeError("a bug in the node")

    flow = _music_flow({"prompt": "a song"})
    flow.nodes["music"] = _Boom()
    rid = rt.start(workflow=flow, vars={})
    with pytest.raises(RuntimeError, match="a bug in the node"):
        rt.tick(workflow=flow, run_id=rid, max_steps=100)


def test_the_models_listing_gives_the_plugins_weight_verdict_when_its_records_carry_it(stub_music, monkeypatch) -> None:
    """A plugin that puts `cached_models` on its model records gives `list_music_models` the
    same true / false as `list_music_providers`, from its single discovery round."""
    def with_verdict(self: Any, **_kw: Any) -> List[Dict[str, Any]]:
        return [
            {"model_id": "Stub/beta-8bit", "provider_id": "beta-song", "backend_id": "stubmusic:beta-song",
             "metadata": {"cached": True, "cached_models": ["Stub/beta-8bit"]}}
        ]

    monkeypatch.setattr(_StubMusicBackend, "list_models", with_verdict)

    rows = discovery_queries.local_list_music_models(provider="beta-song")["declared_models"]

    assert [(r["model_id"], r["downloaded"], r["usable"]) for r in rows] == [
        ("Stub/beta-8bit", True, True),
        ("Stub/beta-full", False, False),
    ]


# ------------------------------------------------- the stored song's tags name what ran


def test_a_stored_songs_tags_name_the_model_that_ran_never_the_capability_host(stub_music) -> None:
    store = InMemoryArtifactStore()
    rt, rid = _runtime(store)

    item = _music_item(get_abstractcore_run_facade(rt).generate_music(rid, prompt="a song", output={"provider": "beta-song"}))

    meta = store.get_metadata(item["artifact_id"])
    assert meta.tags.get("model") == "Stub/beta-8bit"  # what the backend reported running
    assert meta.tags.get("model") != "media-only"
    assert meta.metadata["producer"]["model"] == "Stub/beta-8bit"


# ------------------------------------------------- an unload while a generation holds the model


class _MusicResidency:
    """A music capability's residency answers, as AbstractMusic's `unload_resident_model` gives
    them (`integrations/abstractcore_plugin.py`)."""

    def __init__(self, answer: Dict[str, Any]) -> None:
        self.answer = answer

    def unload_resident_model(self, request: Dict[str, Any]) -> Dict[str, Any]:
        return {"task": request.get("task"), "provider": "minimax-music3", "model": "AbstractFramework/minimax-music3-8bit",
                "load_id": "local:music_generation:minimax-music3:AbstractFramework/minimax-music3-8bit", **self.answer}


def _unload_with(answer: Dict[str, Any]) -> Dict[str, Any]:
    from types import SimpleNamespace

    client = object.__new__(MultiLocalAbstractCoreLLMClient)
    client._default_provider = "mlx"
    client._default_model = "text-model"
    client._clients = {}
    client._capability_residency_core = SimpleNamespace(music=_MusicResidency(answer))
    return client.unload_model_residency(task="music_generation", provider="minimax-music3", model="AbstractFramework/minimax-music3-8bit")


@pytest.mark.parametrize(
    "answer, unloaded, ok, reason",
    [
        # A generation holds the model: refused, nothing unloaded.
        ({"state": "failed", "resident": True, "loaded": True,
          "error": {"code": "in_use", "message": "A generation is running on this model; unload it when it ends."}},
         False, False, "in_use"),
        ({"state": "failed", "resident": False, "loaded": True, "error": {"code": "unload_failed", "message": "boom"}},
         False, False, "unload_failed"),
        ({"state": "not_loaded", "resident": False, "loaded": False, "error": None}, False, True, "not_loaded"),
        ({"state": "unloaded", "resident": False, "loaded": False}, True, True, None),
    ],
    ids=["in-use", "unload-failed", "not-loaded", "unloaded"],
)
def test_an_unload_answer_says_what_the_plugin_said(answer, unloaded, ok, reason) -> None:
    result = _unload_with(answer)

    assert result["unloaded"] is unloaded and result["ok"] is ok
    assert result.get("reason") == reason
    if reason in {"in_use", "unload_failed"}:
        assert result["error"] == answer["error"]["message"]
        assert result["affected_models"][0]["changed"] is False


# ------------------------------------------------- nothing downloaded: listed, never "ready"


def _empty_cache_records(where: str) -> List[Dict[str, Any]]:
    """Three declared models of one backend, none downloaded, none usable, as a plugin that
    lists every declared model states them: the flags as AbstractCore's first-class record
    fields (`top`), or only inside the plugin's metadata (`raw_metadata`, AbstractCore 2.42.0)."""
    out = []
    for model in ("Stub/beta-8bit", "Stub/beta-full", "Stub/beta-4bit"):
        record: Dict[str, Any] = {"model_id": model, "provider_id": "beta-song", "backend_id": "stubmusic:beta-song"}
        flags = {"usable": False, "cached": False}
        if where == "top":
            record.update(flags)
            record["raw_metadata"] = {}
        else:
            record["raw_metadata"] = dict(flags)
        out.append(record)
    return out


@pytest.mark.parametrize("where", ["top", "raw_metadata"])
def test_an_empty_cache_lists_every_declared_model_and_none_as_ready(stub_music, monkeypatch, where) -> None:
    from abstractcore.capabilities.registry import CapabilityRegistry

    plugins = CapabilityRegistry._ensure_plugins_loaded
    plans = {m: {"download": {"repo_id": m, "size_bytes": 100 + i}} for i, m in enumerate(("Stub/beta-8bit", "Stub/beta-full", "Stub/beta-4bit"))}

    def three_models(registry: Any) -> None:
        plugins(registry)
        registry.declare_models("music", "stubmusic:beta-song", plans, remote=False)

    monkeypatch.setattr(CapabilityRegistry, "_ensure_plugins_loaded", three_models)
    # The records as AbstractCore's music facade hands them over (built by hand: independent of
    # which core lifts the flags): the plugin's three declared models, none runnable.
    from abstractcore.capabilities.registry import _MusicFacade

    monkeypatch.setattr(_MusicFacade, "list_models", lambda self, **_kw: _empty_cache_records(where))
    registry = discovery_queries._runtime_capability_registry(host_preferences=False)
    stated = "downloads" in (registry.declared_models("music").get("stubmusic:beta-song") or {})

    payload = discovery_queries.local_list_music_models(provider="beta-song")

    assert payload["available"] is False
    assert payload["models"] == [] and payload["models_by_provider"] == {} and payload["providers"] == []
    rows = payload["declared_models"]
    assert [r["model_id"] for r in rows] == ["Stub/beta-8bit", "Stub/beta-full", "Stub/beta-4bit"]
    assert all(r["usable"] is False and r["downloaded"] is False for r in rows)
    if stated:  # AbstractCore with download plans in the declaration
        assert [r["download"]["size_bytes"] for r in rows] == [100, 101, 102]
    else:
        assert all(r["download"] is None for r in rows)


@pytest.mark.parametrize(
    "answer, expected",
    [
        ({"state": "failed", "loaded": True, "error": {"code": "in_use", "message": "busy"}}, (False, False, "in_use", "busy")),
        ({"error": "boom"}, (False, False, "unload_failed", "boom")),
        ({"state": "failed"}, (False, False, "unload_failed", None)),  # no error object: still a failure
        ({"unloaded": True}, (True, True, None, None)),
        ({"state": "unloaded", "loaded": False}, (True, True, None, None)),
        ({"state": "not_loaded", "unloaded": False}, (False, True, "not_loaded", None)),
        ({"state": "resident", "loaded": True}, (False, False, "still_loaded", None)),
        ({"unloaded": False}, (False, False, "not_unloaded", None)),
        ({}, (False, False, "no_outcome", "x")),
        ({"state": "active", "resident": False}, (False, False, "no_outcome", "x")),
        (None, (False, False, "no_outcome", "x")),
    ],
    ids=["in-use", "error-text", "failed-no-error", "unloaded-flag", "unloaded-state", "not-loaded", "still-loaded",
         "unloaded-false", "empty", "active-not-resident", "not-a-mapping"],
)
def test_the_unload_outcome_table(answer, expected) -> None:
    from abstractruntime.integrations.abstractcore.llm_client import _capability_unload_outcome

    unloaded, ok, reason, message = _capability_unload_outcome(answer)

    assert (unloaded, ok, reason) == expected[:3]
    if expected[3] == "x":
        assert message and "no unload outcome" in message
    else:
        assert message == expected[3]


@pytest.mark.parametrize("answer", [{"state": "failed"}, {}, {"state": "active", "resident": False}])
def test_an_unload_without_positive_evidence_is_not_reported_as_done(answer) -> None:
    result = _unload_with(answer)

    assert result["unloaded"] is False and result["ok"] is False and result["reason"]


# ------------------------------------------------- a row describes a model FOR THE LISTED TASK


def _sfx_records() -> List[Dict[str, Any]]:
    """What the plugin lists for `text_to_music` on a backend whose sound-effects model is on
    disk but is not a music model: only the music models, each with its flags."""
    return [
        {"model_id": "Stub/beta-8bit", "provider_id": "beta-song", "backend_id": "stubmusic:beta-song", "usable": True, "cached": True},
        {"model_id": "Stub/beta-full", "provider_id": "beta-song", "backend_id": "stubmusic:beta-song", "usable": False, "cached": False},
    ]


def test_a_declared_model_the_task_listing_leaves_out_is_not_a_row(stub_music, monkeypatch) -> None:
    from abstractcore.capabilities.registry import CapabilityRegistry, _MusicFacade

    plugins = CapabilityRegistry._ensure_plugins_loaded

    def with_sfx(registry: Any) -> None:
        plugins(registry)
        registry.declare_models("music", "stubmusic:beta-song", ["Stub/beta-8bit", "Stub/beta-full", "Stub/beta-sfx"], remote=False)

    monkeypatch.setattr(CapabilityRegistry, "_ensure_plugins_loaded", with_sfx)
    monkeypatch.setattr(_MusicFacade, "list_models", lambda self, **_kw: [r for r in _sfx_records()])
    # The provider record's verdict covers the TASK's models only (the sfx weights are not in it).
    records = _StubMusicBackend._records()
    records[1]["metadata"] = {"models": ["Stub/beta-8bit", "Stub/beta-full"], "cached_models": ["Stub/beta-8bit"]}
    monkeypatch.setattr(_MusicFacade, "provider_details", lambda self, **_kw: records)

    for rows in (
        discovery_queries.local_list_music_providers()["declared_models"],
        discovery_queries.local_list_music_models(provider="beta-song")["declared_models"],
    ):
        beta = {r["model_id"]: (r["usable"], r["downloaded"], r["declared"]) for r in rows if r["backend_id"] == "stubmusic:beta-song"}
        assert beta == {"Stub/beta-8bit": (True, True, True), "Stub/beta-full": (False, False, True)}  # no sfx row


def test_a_backend_listing_runnable_models_only_keeps_its_declared_rows(stub_music, monkeypatch) -> None:
    """AbstractMusic 0.2.2: no flags on the records; the rows are the declaration, `downloaded`
    the plugin's `cached_models` verdict (or null)."""
    monkeypatch.setattr(
        _StubMusicBackend, "list_models",
        lambda self, **_kw: [{"model_id": "Stub/beta-8bit", "provider_id": "beta-song", "backend_id": "stubmusic:beta-song"}],
    )
    records = _StubMusicBackend._records()
    records[1]["metadata"]["cached_models"] = ["Stub/beta-8bit"]
    monkeypatch.setattr(_StubMusicBackend, "provider_details", lambda self, task=None: records)

    rows = discovery_queries.local_list_music_providers()["declared_models"]

    beta = {r["model_id"]: (r["usable"], r["downloaded"]) for r in rows if r["backend_id"] == "stubmusic:beta-song"}
    assert beta == {"Stub/beta-8bit": (True, True), "Stub/beta-full": (False, False)}


# ------------------------------------------------- residency and generation share one capability world


@pytest.fixture
def resident_stub(stub_music, monkeypatch) -> Dict[str, Any]:
    """The stub music backends with residency: a generation loads the model (memory kept, as
    AbstractMusic's `memory_mode: resident`), a residency load loads it, the listing reports
    what this INSTANCE holds, an unload frees this instance. `loads` counts every model load."""
    import threading
    import weakref

    loads: List[str] = []
    instances: List[Any] = []  # weak references to every backend instance built
    gate = threading.Event()  # cleared: a generation waits (holds its model) until it is set
    gate.set()
    generating = threading.Event()
    unload_errors: List[str] = []  # an entry makes the next unload fail
    generate = _StubMusicBackend.generate

    def ensure_loaded(self: Any, why: str) -> None:
        if not any(ref() is self for ref in instances):
            instances.append(weakref.ref(self))
        if not self.__dict__.get("_loaded"):
            loads.append(f"{self.backend_id}:{why}")
            self.__dict__["_loaded"] = True

    def record(self: Any) -> Dict[str, Any]:
        return {"task": "music_generation", "provider": self.backend_id.split(":", 1)[1], "model": STUB_BACKENDS[self.backend_id]["models"][0],
                "load_id": f"stub:{self.backend_id}", "loaded": True, "resident": True, "state": "resident"}

    def load_resident_model(self: Any, request: Any) -> Dict[str, Any]:
        ensure_loaded(self, "residency")
        return record(self)

    def list_loaded_models(self: Any, filters: Any = None) -> List[Dict[str, Any]]:
        return [record(self)] if self.__dict__.get("_loaded") else []

    def unload_resident_model(self: Any, request: Any) -> Dict[str, Any]:
        if not self.__dict__.get("_loaded"):
            return {"state": "not_loaded", "loaded": False, "resident": False}
        if self.__dict__.get("_busy"):  # as AbstractMusic: a generation holds the model
            return {**record(self), "state": "failed", "error": {"code": "in_use", "message": "A generation is running on this model."}}
        if unload_errors:
            return {**record(self), "state": "failed", "error": {"code": "unload_failed", "message": unload_errors.pop()}}
        self.__dict__["_loaded"] = False
        return {**record(self), "state": "unloaded", "loaded": False, "resident": False}

    def generate_loaded(self: Any, prompt: str, **kwargs: Any) -> Any:
        ensure_loaded(self, "generation")
        self.__dict__["_busy"] = True
        try:
            generating.set()
            gate.wait(10)
            return generate(self, prompt, **kwargs)
        finally:
            self.__dict__["_busy"] = False

    for name, fn in (("load_resident_model", load_resident_model), ("list_loaded_models", list_loaded_models),
                     ("unload_resident_model", unload_resident_model), ("generate", generate_loaded)):
        monkeypatch.setattr(_StubMusicBackend, name, fn, raising=False)
    store = InMemoryArtifactStore()
    client = _client(store)
    rt = Runtime(run_store=InMemoryRunStore(), ledger_store=InMemoryLedgerStore(), artifact_store=store,
                 effect_handlers=build_effect_handlers(llm=client, artifact_store=store))
    parent = WorkflowSpec("wf_parent", "done", {"done": lambda run, ctx: StepPlan(node_id="done", complete_output={"ok": True})})
    rid = rt.start(workflow=parent, vars={})
    rt.tick(workflow=parent, run_id=rid)
    return {"loads": loads, "client": client, "facade": get_abstractcore_run_facade(rt), "rid": rid,
            "gate": gate, "generating": generating, "unload_errors": unload_errors,
            "live_loaded": lambda: sum(1 for ref in instances if ref() is not None and ref().__dict__.get("_loaded"))}


def _loaded_music(client: Any) -> List[str]:
    listed = client.list_model_residency(task="music_generation")
    return [str(row.get("model")) for row in listed.get("models") or [] if row.get("loaded") is True]


def test_a_model_a_generation_loaded_is_listed_and_unloaded_where_it_lives(resident_stub) -> None:
    client = resident_stub["client"]
    child = resident_stub["facade"].generate_music(resident_stub["rid"], prompt="a song", output={"provider": "alpha"})
    assert child.status == RunStatus.COMPLETED, child.error
    assert resident_stub["loads"] == ["stubmusic:alpha:generation"]

    assert _loaded_music(client) == ["Stub/alpha-1"]  # the listing sees what the generation loaded

    result = client.unload_model_residency(task="music_generation", provider="alpha", model="Stub/alpha-1")
    assert result["unloaded"] is True and result["ok"] is True
    assert _loaded_music(client) == []  # the instance generations use was freed


def test_a_preloaded_model_is_the_one_the_next_generation_uses(resident_stub) -> None:
    client = resident_stub["client"]
    loaded = client.load_model_residency(task="music_generation", provider="alpha", model="Stub/alpha-1")
    assert loaded["ok"] is True, loaded

    child = resident_stub["facade"].generate_music(resident_stub["rid"], prompt="a song", output={"provider": "alpha"})

    assert child.status == RunStatus.COMPLETED, child.error
    assert resident_stub["loads"] == ["stubmusic:alpha:residency"]  # exactly one load: no second copy
    assert _loaded_music(client) == ["Stub/alpha-1"]



# ------------------------------------------------- route changes in place; a host rebuild never abandons a model


def _song(resident_stub: Dict[str, Any], provider: Any = "alpha") -> str:
    output = {"provider": provider} if provider else {}
    child = resident_stub["facade"].generate_music(resident_stub["rid"], prompt="a song", output=output)
    return child.status.value


def _ran_on(stub_music: List[Dict[str, Any]]) -> List[str]:
    return [c["backend_id"] for c in stub_music]


@pytest.fixture
def text_models(monkeypatch) -> None:
    """A pool default switch builds its text model: a stand-in (no weights)."""
    from types import SimpleNamespace

    import abstractcore
    from abstractcore.core import factory

    def text_model(provider: Any, model: Any = None, **_kw: Any) -> Any:
        return SimpleNamespace(provider=provider, model=model, unload_model=lambda *a, **k: None)

    monkeypatch.setattr(abstractcore, "create_llm", text_model)
    monkeypatch.setattr(factory, "create_llm", text_model)


def test_a_route_change_reaches_the_running_media_host_in_place(resident_stub, stub_music) -> None:
    client = resident_stub["client"]
    client.set_capability_defaults({"output.music": {"provider": "alpha"}})
    assert _song(resident_stub, provider=None) == "completed" and _ran_on(stub_music) == ["stubmusic:alpha"]
    host = client._media_host_client()

    change = client.set_capability_defaults({"output.music": {"provider": "beta-song"}})

    assert bool(change) is True and change.to_dict()["applied"] == "now" and change.to_dict()["media_host"] is None
    del stub_music[:]
    assert _song(resident_stub, provider=None) == "completed" and _ran_on(stub_music) == ["stubmusic:beta-song"]
    assert client._media_host_client() is host  # the same host, its capabilities and models kept
    assert resident_stub["loads"] == ["stubmusic:alpha:generation", "stubmusic:beta-song:generation"]


def test_a_route_change_during_a_generation_applies_to_the_next_request(resident_stub, stub_music) -> None:
    import threading

    client = resident_stub["client"]
    client.set_capability_defaults({"output.music": {"provider": "alpha"}})
    resident_stub["gate"].clear()
    resident_stub["generating"].clear()
    worker = threading.Thread(target=_song, args=(resident_stub,), kwargs={"provider": None})
    worker.start()
    assert resident_stub["generating"].wait(5)

    change = client.set_capability_defaults({"output.music": {"provider": "beta-song"}})
    resident_stub["gate"].set()
    worker.join(10)

    assert change.to_dict()["applied"] == "now"
    del stub_music[:]
    assert _song(resident_stub, provider=None) == "completed" and _ran_on(stub_music) == ["stubmusic:beta-song"]


def test_a_settings_change_rebuilds_the_media_host_after_unloading_its_models(resident_stub, text_models) -> None:
    client = resident_stub["client"]
    assert _song(resident_stub) == "completed" and resident_stub["live_loaded"]() == 1
    host = client._media_host_client()

    change = client.set_default_provider_model(provider="mlx", model="text-model", llm_kwargs={"timeout": 77})

    answer = change.to_dict()
    assert answer["applied"] == "now" and answer["media_host"]["retired"] is True
    assert resident_stub["live_loaded"]() == 0 and client.__dict__.get("_media_host") is None
    assert _song(resident_stub) == "completed" and resident_stub["live_loaded"]() == 1
    assert client._media_host_client() is not host


def test_a_settings_change_during_a_generation_is_stated_and_applied_when_it_ends(resident_stub, text_models) -> None:
    import threading
    import time

    client = resident_stub["client"]
    assert _song(resident_stub) == "completed"
    host = client._media_host_client()
    resident_stub["gate"].clear()
    resident_stub["generating"].clear()
    worker = threading.Thread(target=_song, args=(resident_stub,))
    worker.start()
    assert resident_stub["generating"].wait(5)

    change = client.set_default_provider_model(provider="mlx", model="text-model", llm_kwargs={"timeout": 77})

    answer = change.to_dict()
    assert bool(change) is True and answer["applied"] == "after_running_generation"
    assert answer["applies_after"] == "the running generation"
    assert client._llm_kwargs.get("timeout") == 77  # saved
    assert client.__dict__.get("_media_host") is host and resident_stub["live_loaded"]() == 1  # not abandoned
    resident_stub["gate"].set()
    worker.join(10)
    deadline = time.time() + 5
    while client.__dict__.get("_media_host") is host and time.time() < deadline:
        time.sleep(0.1)
    assert client.__dict__.get("_media_host") is not host and resident_stub["live_loaded"]() == 0
    assert _song(resident_stub) == "completed" and resident_stub["live_loaded"]() == 1


def test_a_settings_change_whose_model_will_not_unload_is_refused_and_changes_nothing(resident_stub, text_models) -> None:
    client = resident_stub["client"]
    assert _song(resident_stub) == "completed"
    host = client._media_host_client()
    before = dict(client._llm_kwargs)
    resident_stub["unload_errors"].append("device busy")

    change = client.set_default_provider_model(provider="mlx", model="text-model", llm_kwargs={"timeout": 77})

    answer = change.to_dict()
    assert bool(change) is False and answer["applied"] == "refused"
    assert "Stub/alpha-1" in answer["error"] and "unload_failed" in answer["error"] and "device busy" in answer["error"]
    assert client._llm_kwargs == before and client._media_host_client() is host  # both old
    assert resident_stub["live_loaded"]() == 1


def test_a_settings_change_racing_a_request_that_took_the_host_waits_for_it(resident_stub, text_models) -> None:
    """The request has the host but has not reached its model yet: the retire sees it in use
    and waits, so the request never reloads a model in a host that was dropped."""
    import threading
    import time

    client = resident_stub["client"]
    assert _song(resident_stub) == "completed"
    host = client._media_host_client()
    real_host = client._media_host_client
    took, go = threading.Event(), threading.Event()

    def slow_host() -> Any:
        got = real_host()
        if threading.current_thread().name == "starting-generation":
            took.set()
            go.wait(5)
        return got

    client._media_host_client = slow_host  # the request is between taking the host and its model
    worker = threading.Thread(target=_song, args=(resident_stub,), name="starting-generation")
    worker.start()
    assert took.wait(5)
    answer: Dict[str, Any] = {}
    saver = threading.Thread(target=lambda: answer.update(
        change=client.set_default_provider_model(provider="mlx", model="text-model", llm_kwargs={"timeout": 77}).to_dict()))
    saver.start()
    time.sleep(0.3)
    go.set()
    worker.join(10)
    saver.join(10)
    client._media_host_client = real_host

    assert answer["change"]["applied"] == "after_running_generation"
    deadline = time.time() + 5
    while client.__dict__.get("_media_host") is host and time.time() < deadline:
        time.sleep(0.1)
    assert resident_stub["live_loaded"]() == 0  # the old host's model was unloaded after the request
    assert _song(resident_stub) == "completed" and resident_stub["live_loaded"]() == 1  # one copy


def test_a_save_that_changes_nothing_for_media_keeps_the_host(resident_stub, text_models) -> None:
    client = resident_stub["client"]
    assert _song(resident_stub) == "completed"
    host = client._media_host_client()

    assert bool(client.set_capability_defaults(dict(getattr(client, "_capability_defaults", {}) or {}) or None)) is False
    assert bool(client.set_default_provider_model(provider="mlx", model="another-text-model")) is True  # text only

    assert client._media_host_client() is host and resident_stub["live_loaded"]() == 1


def test_a_failed_media_host_rebuild_leaves_no_half_host(resident_stub, text_models, monkeypatch) -> None:
    import abstractcore.providers.capability_host as capability_host

    client = resident_stub["client"]
    assert _song(resident_stub) == "completed"
    client.set_default_provider_model(provider="mlx", model="text-model", llm_kwargs={"timeout": 77})
    real = capability_host.create_capability_host
    monkeypatch.setattr(capability_host, "create_capability_host", lambda **kw: (_ for _ in ()).throw(RuntimeError("cannot build")))

    assert _song(resident_stub) == "failed"  # a typed failed run, no host
    assert client.__dict__.get("_media_host") is None
    monkeypatch.setattr(capability_host, "create_capability_host", real)
    assert _song(resident_stub) == "completed" and resident_stub["live_loaded"]() == 1


@pytest.mark.parametrize(
    "answer, held_before, expected",
    [
        ({"loaded": True, "loaded_new": True}, True, True),  # the plugin's own statement wins
        ({"loaded": True, "loaded_new": False}, False, False),
        ({"loaded": True}, False, True),  # no statement: the listing before (not held) and the answer after
        ({"loaded": True}, True, False),
        ({"loaded": True}, None, False),  # neither says it: never claimed
    ],
    ids=["stated-new", "stated-already", "listing-new", "listing-already", "no-evidence"],
)
def test_loaded_new_reads_the_plugins_statement_else_its_listing(answer, held_before, expected) -> None:
    from abstractruntime.integrations.abstractcore.llm_client import _local_capability_residency_loaded_new

    assert _local_capability_residency_loaded_new(answer, held_before=held_before) is expected


def test_a_plugin_that_states_loaded_new_is_believed_through_the_client(resident_stub, monkeypatch) -> None:
    load = _StubMusicBackend.load_resident_model

    def stating(self: Any, request: Any) -> Dict[str, Any]:
        was = bool(self.__dict__.get("_loaded"))
        out = load(self, request)
        return {**out, "loaded_new": not was}

    monkeypatch.setattr(_StubMusicBackend, "load_resident_model", stating)
    client = resident_stub["client"]
    names = {"task": "music_generation", "provider": "alpha", "model": "Stub/alpha-1"}

    first, again = client.load_model_residency(**names), client.load_model_residency(**names)

    assert (first["loaded_new"], again["loaded_new"]) == (True, False)
