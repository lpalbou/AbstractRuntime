"""Per-run counters of a ledger: the one rule every store and every caller counts with.

`SqliteLedgerStore.metrics_many` computes these in SQL; `JsonlLedgerStore.metrics_many` keeps them beside each
ledger file; a store without the query is counted from its records with `metrics_of_records`.

- only COMPLETED records count; each is one step;
- an `llm_call` effect counts one call and its `result.usage` tokens: `total_tokens`, input = `input_tokens`
  else `prompt_tokens`, output = `output_tokens` else `completion_tokens`;
- a `tool_calls` effect counts the calls it carries (`effect.payload.tool_calls`, entries that are not null).
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, Mapping, Tuple

LEDGER_METRIC_KEYS: Tuple[str, ...] = ("steps", "llm_calls", "tool_calls", "tokens_total", "tokens_input", "tokens_output")


def _int(value: Any) -> int:
    try:
        return int(value or 0)
    except Exception:
        return 0


def _first_int(*values: Any) -> int:
    """The first value that is a number (SQL `COALESCE`), as an int; 0 when none is."""
    for value in values:
        if value is None:
            continue
        try:
            return int(value)
        except Exception:
            continue
    return 0


def add_record_metrics(counts: Dict[str, int], record: Any) -> None:
    """Add one ledger record to `counts` (in place)."""
    if not isinstance(record, Mapping):
        return
    status = record.get("status")
    # In-memory ledgers keep the enum; persisted ones its value.
    if str(getattr(status, "value", status) or "") != "completed":
        return
    counts["steps"] += 1
    effect = record.get("effect")
    if not isinstance(effect, Mapping):
        return
    kind = str(effect.get("type") or "")
    if kind == "llm_call":
        counts["llm_calls"] += 1
        result = record.get("result")
        usage = result.get("usage") if isinstance(result, Mapping) else None
        if isinstance(usage, Mapping):
            counts["tokens_total"] += _int(usage.get("total_tokens"))
            counts["tokens_input"] += _first_int(usage.get("input_tokens"), usage.get("prompt_tokens"))
            counts["tokens_output"] += _first_int(usage.get("output_tokens"), usage.get("completion_tokens"))
    elif kind == "tool_calls":
        payload = effect.get("payload")
        calls = payload.get("tool_calls") if isinstance(payload, Mapping) else None
        if isinstance(calls, list):
            counts["tool_calls"] += sum(1 for call in calls if call is not None)


def metrics_of_records(records: Iterable[Any]) -> Dict[str, int]:
    """The counters of a run's ledger records."""
    counts = {key: 0 for key in LEDGER_METRIC_KEYS}
    for record in records or []:
        add_record_metrics(counts, record)
    return counts
