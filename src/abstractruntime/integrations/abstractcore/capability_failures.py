"""What kind of failure a capability call ended in, from what the exception declares.

A run that asks for music (or any non-text output) can end in two kinds of failure:

- `request_refused`: the layers below refused the request AS ASKED. The same request fails
  the same way every time (a backend name no registered backend answers to, a model another
  backend runs, a stored default that no longer resolves, a request field the backend does
  not take). It is never retried, and the caller must change the request (or the stored
  route / host setting that named the refused value): an HTTP host answers 4xx.
- `generation_failed`: anything else (a runtime error while generating, a device failure,
  an unreachable service, a plugin not installed). The effect's retry policy applies: 5xx.

THE CONTRACT (owned by AbstractCore, implemented by it and by the capability plugins): an
exception that refuses the request as asked carries the attribute `request_refused = True`
(class or instance), and may carry `named_by` (`"request"`, `"host"`, `"stored_route"`) and
`named_by_source` (the setting or argument name). AbstractCore sets it on its selector errors
and on a `CapabilityUnavailableError` that wraps a refusal; AbstractMusic on its request and
configuration errors. The runtime names no exception class of any package: it walks the
explicit cause chain (`raise ... from e`) and the first link with `request_refused is True`
decides, its own `named_by` / `named_by_source` included (absent = not known).

`capability_failure_details(exc)` returns the typed record that a failed `LLM_CALL` with a
non-text output carries as `EffectOutcome.error_details`, the ledger step's
`result.error_details` and the failed run's `RunState.error_details`:

    {
      "failure_kind": "request_refused" | "generation_failed",
      "message": str(exc),                 # the sentence from below, unchanged
      "exception": "<module>.<Class>",     # the raised type (the refusing link's, when refused)
      "capability": "music",               # when the exception names it
      "named_by": "request" | "stored_route" | "host",   # when the refusing link says
      "named_by_source": "music_backend",  # when the refusing link says
      "details": {...},                    # the exception's own `details`, when it gave them
    }
"""

from __future__ import annotations

from typing import Any, Dict, Iterator, Optional

REQUEST_REFUSED = "request_refused"
GENERATION_FAILED = "generation_failed"


def _qualified(cls: type) -> str:
    return f"{cls.__module__}.{cls.__qualname__}"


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


def _text(value: Any) -> Optional[str]:
    return value.strip() if isinstance(value, str) and value.strip() else None


def capability_failure_details(exc: BaseException) -> Dict[str, Any]:
    """The typed failure record for `exc` (see the module docstring)."""
    out: Dict[str, Any] = {"failure_kind": GENERATION_FAILED, "message": str(exc), "exception": _qualified(type(exc))}
    capability = _text(getattr(exc, "capability", None))
    if capability:
        out["capability"] = capability
    details = getattr(exc, "details", None)
    if isinstance(details, dict) and details:
        out["details"] = _jsonable(details)

    refusing = next((link for link in _cause_chain(exc) if getattr(link, "request_refused", False) is True), None)
    if refusing is not None:
        out["failure_kind"] = REQUEST_REFUSED
        out["exception"] = _qualified(type(refusing))
        named_by = _text(getattr(refusing, "named_by", None))
        source = _text(getattr(refusing, "named_by_source", None))
        if named_by:
            out["named_by"] = named_by
        if source:
            out["named_by_source"] = source
    return out


__all__ = ["GENERATION_FAILED", "REQUEST_REFUSED", "capability_failure_details"]
