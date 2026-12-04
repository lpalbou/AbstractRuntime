"""Public host-facing AbstractCore discovery facade for Runtime integrations.

Hosts should import this module instead of rebuilding Core catalog queries or
reaching into runtime/client internals directly.

Scope:
- provider discovery
- provider model discovery
- model capability lookup
- audio/voice/TTS/STT catalogs (voice library changes: `voice_facade.AbstractCoreVoiceFacade`)
- music provider/model catalogs
- what the names a request gives select (`resolve_capability_selection`: the backend and model
  AbstractCore's registry selects for `provider` / `model`, or the typed refusal)
- vision provider catalogs
- vision adapter catalogs
- cached vision model snapshots
- the model errors a host tells apart: `ModelNotFoundError` and `ModelNotDownloadedError`
  (AbstractCore's own classes, resolved on first use so importing this module does not import
  AbstractCore; `ModelNotDownloadedError.model` / `.provider` name what to download)

Non-goals:
- durable Runtime effect execution (use `AbstractCoreRunFacade` / `get_abstractcore_run_facade(...)`)
- prompt-cache or residency control operations (use `AbstractCoreHostFacade`)
- provider-private prompt-cache save/load behavior
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Protocol

_RUNTIME_ABSTRACTCORE_CLIENT_ATTR = "_abstractcore_llm_client"
_DISCOVERY_METHODS = (
    "list_providers",
    "list_provider_models",
    "list_embedding_models",
    "get_voice_catalog",
    "list_tts_models",
    "list_stt_models",
    "list_music_providers",
    "list_music_models",
    "list_vision_provider_models",
    "list_vision_adapters",
    "list_cached_vision_models",
)


class AbstractCoreDiscoveryClient(Protocol):
    """Duck-typed discovery client contract implemented by AbstractCore LLM clients."""

    def list_providers(
        self,
        *,
        include_models: bool = False,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        ...

    def list_provider_models(
        self,
        provider_name: str,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        ...

    def list_embedding_models(
        self,
        *,
        base_url: Optional[str] = None,
        provider_api_key: Optional[str] = None,
        provider: Optional[str] = None,
        providers_only: bool = False,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        ...

    def lookup_model_capabilities(
        self,
        model_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        ...

    def get_execution_capabilities(
        self, model_name: Optional[str] = None, *, provider: Optional[str] = None,
    ) -> Dict[str, Any]:
        ...

    def get_voice_catalog(
        self,
        *,
        base_url: Optional[str] = None,
        provider_api_key: Optional[str] = None,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        providers_only: bool = False,
        voice_openai_api_key: Optional[str] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        ...

    def list_tts_models(
        self,
        *,
        base_url: Optional[str] = None,
        provider_api_key: Optional[str] = None,
        provider: Optional[str] = None,
        voice_openai_api_key: Optional[str] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        ...

    def list_stt_models(
        self,
        *,
        base_url: Optional[str] = None,
        provider_api_key: Optional[str] = None,
        provider: Optional[str] = None,
        voice_openai_api_key: Optional[str] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        ...

    def list_music_providers(
        self,
        *,
        task: Optional[str] = None,
        base_url: Optional[str] = None,
        provider_api_key: Optional[str] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        ...

    def list_music_models(
        self,
        *,
        task: Optional[str] = None,
        base_url: Optional[str] = None,
        provider_api_key: Optional[str] = None,
        provider: Optional[str] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        ...

    def resolve_capability_selection(
        self,
        capability: str,
        *,
        provider: Any = None,
        model: Any = None,
        route_backend: Any = None,
        route_model: Any = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        ...

    def list_vision_provider_models(
        self,
        *,
        task: Optional[str] = None,
        base_url: Optional[str] = None,
        provider_api_key: Optional[str] = None,
        provider: Optional[str] = None,
        providers_only: bool = False,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        ...

    def list_cached_vision_models(
        self,
        *,
        task: Optional[str] = None,
        base_url: Optional[str] = None,
        provider_api_key: Optional[str] = None,
        provider: Optional[str] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        ...

    def list_vision_adapters(
        self,
        *,
        model: Optional[str] = None,
        task: Optional[str] = None,
        base_url: Optional[str] = None,
        provider_api_key: Optional[str] = None,
        provider: Optional[str] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        ...


def _coerce_discovery_client(client: Any, *, source: str) -> AbstractCoreDiscoveryClient:
    missing = [name for name in _DISCOVERY_METHODS if not callable(getattr(client, name, None))]
    if not callable(getattr(client, "lookup_model_capabilities", None)) and not callable(
        getattr(client, "get_model_capabilities", None)
    ):
        missing.append("lookup_model_capabilities|get_model_capabilities")
    if missing:
        methods = ", ".join(missing)
        raise TypeError(
            f"{source} does not implement the AbstractCore discovery contract. Missing methods: {methods}."
        )
    return client


def _client_from_runtime(runtime: Any) -> AbstractCoreDiscoveryClient:
    client = getattr(runtime, _RUNTIME_ABSTRACTCORE_CLIENT_ATTR, None)
    if client is None:
        raise RuntimeError(
            "Runtime is not wired to AbstractCore discovery helpers. "
            "Use an AbstractCore runtime factory, then obtain the facade via "
            "`abstractruntime.integrations.abstractcore.get_abstractcore_discovery_facade(runtime)`."
        )
    return _coerce_discovery_client(client, source="Runtime AbstractCore client")


class AbstractCoreDiscoveryFacade:
    """Public host-facing snapshot/query surface for AbstractCore-backed runtimes.

    This facade is intentionally query-oriented. Its methods do not create
    durable Runtime history on their own.
    """

    __slots__ = ("_client",)

    def __init__(self, runtime: Any):
        self._client = _client_from_runtime(runtime)

    @classmethod
    def from_runtime(cls, runtime: Any) -> "AbstractCoreDiscoveryFacade":
        """Bind the public discovery facade to an AbstractCore-wired runtime."""

        return cls(runtime)

    def list_providers(
        self,
        *,
        include_models: bool = False,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        return self._client.list_providers(include_models=include_models, **kwargs)

    def list_provider_models(
        self,
        provider_name: str,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        return self._client.list_provider_models(provider_name, **kwargs)

    def list_embedding_models(
        self,
        *,
        base_url: Optional[str] = None,
        provider_api_key: Optional[str] = None,
        provider: Optional[str] = None,
        providers_only: bool = False,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        return self._client.list_embedding_models(
            base_url=base_url,
            provider_api_key=provider_api_key,
            provider=provider,
            providers_only=providers_only,
            **kwargs,
        )

    def get_model_capabilities(
        self,
        model_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        lookup = getattr(self._client, "lookup_model_capabilities", None)
        if callable(lookup):
            result = lookup(model_name=model_name)
        else:
            result = self._client.get_model_capabilities(model_name=model_name)
        if isinstance(result, dict) and "capabilities" in result:
            return result
        resolved_model = model_name
        if resolved_model is None:
            for attr in ("_model", "_default_model"):
                value = getattr(self._client, attr, None)
                if isinstance(value, str) and value.strip():
                    resolved_model = value.strip()
                    break
        return {
            "model": resolved_model,
            "capabilities": dict(result) if isinstance(result, dict) else {},
        }

    def get_execution_capabilities(
        self, model_name: Optional[str] = None, *, provider: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Ask the execution host, without loading a model or probing weights."""
        query = getattr(self._client, "get_execution_capabilities", None)
        if not callable(query):
            raise RuntimeError("Execution capability discovery requires an updated AbstractCore Runtime client.")
        return query(model_name=model_name, provider=provider)

    def get_voice_catalog(
        self,
        *,
        base_url: Optional[str] = None,
        provider_api_key: Optional[str] = None,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        providers_only: bool = False,
        voice_openai_api_key: Optional[str] = None,
        language: Optional[str] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Voice catalog. `voice_openai_api_key` is the host's OpenAI credential for
        AbstractVoice's `openai` engines (plugin setting of the same name). `language` keeps
        the voices that can speak it, native speakers first (AbstractCore 2.30.0+)."""
        if language is not None:
            kwargs["language"] = language
        return self._client.get_voice_catalog(
            base_url=base_url,
            provider_api_key=provider_api_key,
            provider=provider,
            model=model,
            providers_only=providers_only,
            voice_openai_api_key=voice_openai_api_key,
            **kwargs,
        )

    def list_tts_models(
        self,
        *,
        base_url: Optional[str] = None,
        provider_api_key: Optional[str] = None,
        provider: Optional[str] = None,
        voice_openai_api_key: Optional[str] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        return self._client.list_tts_models(
            base_url=base_url,
            provider_api_key=provider_api_key,
            provider=provider,
            voice_openai_api_key=voice_openai_api_key,
            **kwargs,
        )

    def list_stt_models(
        self,
        *,
        base_url: Optional[str] = None,
        provider_api_key: Optional[str] = None,
        provider: Optional[str] = None,
        voice_openai_api_key: Optional[str] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        return self._client.list_stt_models(
            base_url=base_url,
            provider_api_key=provider_api_key,
            provider=provider,
            voice_openai_api_key=voice_openai_api_key,
            **kwargs,
        )

    def list_music_providers(
        self,
        *,
        task: Optional[str] = None,
        base_url: Optional[str] = None,
        provider_api_key: Optional[str] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """`providers` (usable now), `provider_details` (every provider, usable or not),
        `declared_models` (`backend_id`, `provider_id`, `model_id`, `remote`, `downloaded`),
        `registered_backends`; locally and through a remote AbstractCore server. A failure is
        `available: false`, `error` and `error_details` (the failed run's typed record)."""
        return self._client.list_music_providers(
            task=task,
            base_url=base_url,
            provider_api_key=provider_api_key,
            **kwargs,
        )

    def list_music_models(
        self,
        *,
        task: Optional[str] = None,
        base_url: Optional[str] = None,
        provider_api_key: Optional[str] = None,
        provider: Optional[str] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """The music models that can run now; `provider` (full id or short name) restricts
        them to the backend it selects (`backend_id`). A name that selects no registered
        backend is `available: false` with `error_details.failure_kind == "request_refused"`
        (`named_by: "request"`, `named_by_source: "provider"`), locally and remotely."""
        return self._client.list_music_models(
            task=task,
            base_url=base_url,
            provider_api_key=provider_api_key,
            provider=provider,
            **kwargs,
        )

    def resolve_capability_selection(
        self,
        capability: str,
        *,
        provider: Any = None,
        model: Any = None,
        route_backend: Any = None,
        route_model: Any = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """What names select for `capability` (`music`, `voice`, `vision` ...), decided by
        AbstractCore's registry (`CapabilityRegistry.select`) from the registered backends and
        their model declarations only: no backend is built, no plugin discovery runs, no remote
        service is probed, no model is loaded.

        Names: a request's `provider` (backend id or short name) and/or `model`; a stored
        `output.<capability>` route's `route_backend` / `route_model` (judged as the route a
        request inherits: it fills what the request leaves unnamed). At least one (ValueError).

        Answers `backend_id` (the registered backend selected), `selected_model` (the model it
        would be handed; None: its own default), `declaring_backends` (the registered backends
        that declare `model`, else `route_model`), `registered_backends` (`backend_id`, `name`,
        `priority` ...), and `available` / `error` / `error_details`. Names that select
        nothing are `available: false` with `error_details.failure_kind == "request_refused"`
        and `named_by` / `named_by_source` (`request` + `provider` / `model`, or
        `stored_route` + `output.<capability> route`); anything else that fails is
        `generation_failed`. A host preference (`music_backend`) is not consulted.

        Through a remote AbstractCore server it asks the server's registry
        (`GET /v1/capabilities/{capability}/selection`). A server without that route
        (AbstractCore 2.42.0) resolves backend names from its registered backends and answers
        a model with `available: false`, `supported: false`.
        """
        resolve = getattr(self._client, "resolve_capability_selection", None)
        if not callable(resolve):
            raise RuntimeError(
                f"{type(self._client).__name__} does not implement resolve_capability_selection "
                "(AbstractRuntime's local and remote AbstractCore clients do)."
            )
        return resolve(
            capability, provider=provider, model=model, route_backend=route_backend, route_model=route_model, **kwargs
        )

    def list_vision_provider_models(
        self,
        *,
        task: Optional[str] = None,
        base_url: Optional[str] = None,
        provider_api_key: Optional[str] = None,
        provider: Optional[str] = None,
        providers_only: bool = False,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        return self._client.list_vision_provider_models(
            task=task,
            base_url=base_url,
            provider_api_key=provider_api_key,
            provider=provider,
            providers_only=providers_only,
            **kwargs,
        )

    def list_cached_vision_models(
        self,
        *,
        task: Optional[str] = None,
        base_url: Optional[str] = None,
        provider_api_key: Optional[str] = None,
        provider: Optional[str] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        return self._client.list_cached_vision_models(
            task=task,
            base_url=base_url,
            provider_api_key=provider_api_key,
            provider=provider,
            **kwargs,
        )

    def list_vision_adapters(
        self,
        *,
        model: Optional[str] = None,
        task: Optional[str] = None,
        base_url: Optional[str] = None,
        provider_api_key: Optional[str] = None,
        provider: Optional[str] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        return self._client.list_vision_adapters(
            model=model,
            task=task,
            base_url=base_url,
            provider_api_key=provider_api_key,
            provider=provider,
            **kwargs,
        )


def get_abstractcore_discovery_facade(runtime: Any) -> AbstractCoreDiscoveryFacade:
    """Return the public AbstractCore discovery facade bound to a runtime."""

    return AbstractCoreDiscoveryFacade.from_runtime(runtime)


_CORE_MODEL_ERRORS = ("ModelNotFoundError", "ModelNotDownloadedError")


def __getattr__(name: str) -> Any:
    # AbstractCore's exception classes themselves (not copies), so `except ModelNotDownloadedError`
    # catches exactly what Core raises. Resolved lazily, like `structured_facade.ResponseFormatError`.
    if name in _CORE_MODEL_ERRORS:
        from abstractcore import exceptions as core_exceptions

        return getattr(core_exceptions, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "AbstractCoreDiscoveryFacade",
    "ModelNotDownloadedError",
    "ModelNotFoundError",
    "get_abstractcore_discovery_facade",
]
