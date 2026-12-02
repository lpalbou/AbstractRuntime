"""What kind of failure a capability call ended in, from the exception TYPES raised below.

A run that asks for music (or any non-text output) can end in two kinds of failure:

- `request_refused`: the layers below refused the request AS ASKED. The same request fails
  the same way every time (a backend name no registered backend answers to, a model another
  backend runs, a stored default that no longer resolves, a request field the backend does
  not take). It is never retried, and the caller must change the request (or the stored
  route / host setting that named the refused value): an HTTP host answers 4xx.
- `generation_failed`: anything else (a runtime error while generating, a device failure,
  an unreachable service). The effect's retry policy applies: an HTTP host answers 5xx.

`capability_failure_details(exc)` returns the typed record that a failed `LLM_CALL` with a
non-text output carries as `EffectOutcome.error_details`, the ledger step's
`result.error_details` and the failed run's `RunState.error_details`:

    {
      "failure_kind": "request_refused" | "generation_failed",
      "message": str(exc),                 # the sentence from below, unchanged
      "exception": "<module>.<Class>",     # the type that decided the kind
      "capability": "music",               # when the exception names it
      "named_by": "request" | "stored_route" | "host",   # when known
      "named_by_source": "music_backend",  # the host setting, when known
      "details": {...},                    # AbstractCore's own `details`, when it gave them
    }

The refusal types (read in the trees they come from):

- AbstractCore `capabilities.backend_selectors.BackendSelectorError` and `ModelSelectorError`
  anywhere in the exception's cause chain; AbstractCore wraps both in
  `CapabilityUnavailableError ... from e`.
- AbstractCore `capabilities.errors.CapabilityUnavailableError` whose typed `details` name a
  selection (`registered_backends`, `declared_by`, `declared_models`, `preferred_backend`,
  `route_backend`, `model_source`). AbstractCore raises the SAME type for "no backend is
  installed" and "a backend failed to initialize", which are not refusals of the request, so
  the type alone cannot decide; its `details` keys are the typed half it provides.
- AbstractMusic `errors.MusicRequestError`, `errors.CapabilityNotSupportedError`,
  `errors.MusicConfigError` (subclasses included). Matched by qualified class name in the
  exception's MRO: the runtime never imports a capability plugin.
"""

from __future__ import annotations

from typing import Any, Dict, Iterator, Optional

REQUEST_REFUSED = "request_refused"
GENERATION_FAILED = "generation_failed"

_SELECTOR_ERROR_TYPES = frozenset(
    {
        "abstractcore.capabilities.backend_selectors.BackendSelectorError",
        "abstractcore.capabilities.backend_selectors.ModelSelectorError",
    }
)
_PLUGIN_REFUSAL_TYPES = frozenset(
    {
        "abstractmusic.errors.MusicRequestError",
        "abstractmusic.errors.CapabilityNotSupportedError",
        "abstractmusic.errors.MusicConfigError",
    }
)
_CAPABILITY_UNAVAILABLE = "abstractcore.capabilities.errors.CapabilityUnavailableError"
# `CapabilityUnavailableError.details` keys that only a refused SELECTION carries.
_SELECTION_DETAIL_KEYS = frozenset(
    {"registered_backends", "declared_by", "declared_models", "preferred_backend", "route_backend", "model_source"}
)


def _qualified(cls: type) -> str:
    return f"{cls.__module__}.{cls.__qualname__}"


def _type_names(exc: BaseException) -> set:
    return {_qualified(cls) for cls in type(exc).__mro__}


def _cause_chain(exc: BaseException) -> Iterator[BaseException]:
    seen = set()
    current: Optional[BaseException] = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        current = current.__cause__  # explicit `raise ... from e` only, never an unrelated context


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v) for v in value]
    return repr(value)


def _named_by(details: Dict[str, Any]) -> tuple[Optional[str], Optional[str]]:
    """(who named the refused value, the host setting when known) from AbstractCore's details."""
    if "route_backend" in details:
        return "stored_route", None
    if "preferred_backend" in details:
        source = details.get("preference_source")
        return "host", str(source) if isinstance(source, str) and source.strip() else None
    source = details.get("model_source")
    if isinstance(source, str) and source.strip():
        if source == "the request":
            return "request", None
        if source == "the configured output route":
            return "stored_route", None
        return "host", source
    if "declared_by" in details or "registered_backends" in details:
        # The backend the request named (`provider` / `backend`), or the model it sent with it.
        return "request", None
    return None, None


def capability_failure_details(exc: BaseException) -> Dict[str, Any]:
    """The typed failure record for `exc` (see the module docstring)."""
    out: Dict[str, Any] = {"failure_kind": GENERATION_FAILED, "message": str(exc), "exception": _qualified(type(exc))}
    capability = getattr(exc, "capability", None)
    if isinstance(capability, str) and capability.strip():
        out["capability"] = capability.strip()
    details = getattr(exc, "details", None)
    if isinstance(details, dict) and details:
        out["details"] = _jsonable(details)

    for link in _cause_chain(exc):
        names = _type_names(link)
        if names & _SELECTOR_ERROR_TYPES or names & _PLUGIN_REFUSAL_TYPES:
            out["failure_kind"] = REQUEST_REFUSED
            out["exception"] = _qualified(type(link))
            break
        link_details = getattr(link, "details", None)
        if _CAPABILITY_UNAVAILABLE in names and isinstance(link_details, dict) and _SELECTION_DETAIL_KEYS & set(link_details):
            out["failure_kind"] = REQUEST_REFUSED
            out["exception"] = _qualified(type(link))
            break

    if out["failure_kind"] == REQUEST_REFUSED:
        named_by, source = _named_by(details if isinstance(details, dict) else {})
        if named_by is None:
            names = set().union(*(_type_names(link) for link in _cause_chain(exc)))
            if "abstractmusic.errors.MusicConfigError" in names:
                named_by = "host"  # a host configuration value
            elif names & _PLUGIN_REFUSAL_TYPES:
                named_by = "request"  # a request value the plugin refuses
        if named_by:
            out["named_by"] = named_by
        if source:
            out["named_by_source"] = source
    return out


__all__ = ["GENERATION_FAILED", "REQUEST_REFUSED", "capability_failure_details"]
