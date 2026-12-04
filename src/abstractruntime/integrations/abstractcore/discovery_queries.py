"""Shared snapshot discovery helpers for AbstractCore-backed runtimes.

These helpers keep host-facing discovery/catalog logic inside Runtime instead of
duplicating Core integration code in hosts like Gateway.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Tuple

from .logging import get_logger

logger = get_logger(__name__)

# DISCOVERY IS A LOOKUP, NOT A WORKLOAD (operator ruling 2026-08-03).
#
# Asking "which providers are up, and what models do they have" must answer
# quickly or not at all: it populates pickers, and a picker that hangs is worse
# than a picker that says "nothing found". Callers that pass no timeout used to
# pass NO `timeout` kwarg at all, so the probe inherited the provider's own
# budget -- `timeouts.default_timeout` is 7200s -- and one unreachable host
# could stall a whole catalog. Five seconds is the operator's number.
#
# This bounds DISCOVERY ONLY. Inference, generation and downloads run through
# different call paths and keep their own (long, correct) budgets. Override per
# call by passing `timeout_s`, or globally with ABSTRACTRUNTIME_DISCOVERY_TIMEOUT_S.
_DISCOVERY_TIMEOUT_S_DEFAULT = 5.0


def _discovery_timeout_s(timeout_s: Optional[float] = None) -> float:
    """The probe budget for one discovery call. Never None, never unbounded."""
    if timeout_s is not None:
        try:
            value = float(timeout_s)
            if value > 0:
                return value
        except (TypeError, ValueError):
            pass
    raw = os.environ.get("ABSTRACTRUNTIME_DISCOVERY_TIMEOUT_S")
    if raw:
        try:
            value = float(raw)
            if value > 0:
                return value
        except (TypeError, ValueError):
            pass
    return _DISCOVERY_TIMEOUT_S_DEFAULT


# ONE BUDGET FOR THE CATALOG, NOT ONE PER PROVIDER (operator ruling 2026-08-03).
#
# Providers in a catalog listing are INDEPENDENT: each is a separate host and a
# separate round trip, and none of them reads the others' answers. Probed one
# after another, a catalog costs the SUM of the probe budgets -- measured at
# 26.5s for the seven embedding providers, every one of them bounded correctly
# at 5s. Probed together it costs the SLOWEST provider: 5.1s for the same seven.
#
# The pool is bounded (a catalog must not spawn a thread per provider on a box
# already running inference), and results are merged back in the caller's
# ORIGINAL order -- concurrency must never reorder a picker.
_DISCOVERY_MAX_WORKERS = 8


def _probe_in_parallel(items: list[Any], probe: Any) -> list[tuple[Any, Any, Optional[BaseException]]]:
    """Run ``probe(item)`` for every item at once, preserving input order.

    Returns ``[(item, result, error)]`` with one row per input, in the SAME
    order as ``items``. A probe that raises reports its exception in ``error``
    with ``result`` None, so callers reproduce their serial ``except`` branch
    exactly -- including the error text, which several catalogs surface.
    """
    if not items:
        return []
    if len(items) == 1:
        try:
            return [(items[0], probe(items[0]), None)]
        except Exception as exc:  # noqa: BLE001 - mirrors the serial except branch
            return [(items[0], None, exc)]

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=min(len(items), _DISCOVERY_MAX_WORKERS)) as pool:
        futures = [pool.submit(probe, item) for item in items]
        out: list[tuple[Any, Any, Optional[BaseException]]] = []
        for item, future in zip(items, futures):
            try:
                out.append((item, future.result(), None))
            except Exception as exc:  # noqa: BLE001 - mirrors the serial except branch
                out.append((item, None, exc))
    return out


_VISION_TASKS = {"text_to_image", "image_to_image", "image_upscale", "text_to_video", "image_to_video"}
_VISION_TASKS_MESSAGE = "task must be one of: text_to_image, image_to_image, image_upscale, text_to_video, image_to_video"
_VISION_ADAPTER_TASKS = {"text_to_image", "image_to_image", "text_to_video", "image_to_video"}
_VISION_ADAPTER_TASKS_MESSAGE = "task must be one of: text_to_image, image_to_image, text_to_video, image_to_video"


def _embedding_provider_details(provider: Optional[str] = None) -> list[Dict[str, Any]]:
    wanted = str(provider or "").strip().lower()
    out: list[Dict[str, Any]] = []
    try:
        from abstractcore.embeddings.models import list_provider_details
    except Exception as exc:
        logger.warning("#FALLBACK: AbstractCore embedding provider discovery unavailable: %s", exc)
        return out

    for raw_item in list_provider_details(wanted or None):
        if not isinstance(raw_item, dict):
            continue
        item = dict(raw_item)
        provider_id = str(item.get("provider") or item.get("id") or "").strip()
        if not provider_id:
            continue
        if wanted and provider_id.lower() != wanted:
            continue
        item.setdefault("id", provider_id)
        item["provider"] = provider_id
        out.append(dict(item))
    return out


def _embedding_provider_ids(provider: Optional[str] = None) -> list[str]:
    return [str(item["provider"]) for item in _embedding_provider_details(provider)]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _dedupe_strings(values: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = str(value or "").strip()
        key = text.lower()
        if not text or key in seen:
            continue
        seen.add(key)
        out.append(text)
    return out


def _provider_string_map(value: Any) -> Dict[str, list[str]]:
    out: Dict[str, list[str]] = {}
    if not isinstance(value, dict):
        return out
    for provider, raw_values in value.items():
        provider_id = str(provider or "").strip()
        if not provider_id:
            continue
        values: list[str] = []
        if isinstance(raw_values, str):
            values = [raw_values]
        elif isinstance(raw_values, list):
            for item in raw_values:
                if isinstance(item, str) and item.strip():
                    values.append(item.strip())
                elif isinstance(item, dict):
                    for key in ("model", "model_id", "id", "name"):
                        model_id = item.get(key)
                        if isinstance(model_id, str) and model_id.strip():
                            values.append(model_id.strip())
                            break
        cleaned = _dedupe_strings(values)
        if cleaned:
            out[provider_id] = cleaned
    return out


def _provider_models_from_mapping(mapping: Dict[str, list[str]]) -> list[Dict[str, str]]:
    rows: list[Dict[str, str]] = []
    for provider, models in mapping.items():
        provider_id = str(provider or "").strip()
        if not provider_id:
            continue
        for model in models:
            model_id = str(model or "").strip()
            if model_id:
                rows.append({"provider": provider_id, "model": model_id, "id": f"{provider_id}/{model_id}"})
    return rows


def _music_provider_id(value: Any) -> str:
    if isinstance(value, str) and value.strip():
        return value.strip()
    if not isinstance(value, dict):
        return ""
    for key in ("provider", "provider_id", "backend_id", "id", "name"):
        raw = value.get(key)
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
    return ""


def _music_model_provider(value: Any) -> str:
    if not isinstance(value, dict):
        return ""
    for key in ("provider", "provider_id", "owned_by", "backend", "backend_id"):
        raw = value.get(key)
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
    return ""


def _music_model_id(value: Any) -> str:
    if isinstance(value, str) and value.strip():
        return value.strip()
    if not isinstance(value, dict):
        return ""
    for key in ("model", "model_id", "id", "name"):
        raw = value.get(key)
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
    return ""


def _music_record_matches_selector(item: Any, selector: Any) -> bool:
    """True when a provider/model record belongs to the backend `selector` names.

    A record names its backend twice, by full id (`backend_id`, `abstractmusic:minimax-music3`)
    and by short name (`provider_id`, `minimax-music3`), so either spelling of the selector
    matches one of them. The spelling rule (case and `_`/`-`) is AbstractCore's
    (`normalize_backend_selector`); which backend a name selects is decided by AbstractCore
    (`resolve_backend_id` locally, the server remotely), never here.
    """
    from abstractcore.capabilities.backend_selectors import normalize_backend_selector

    wanted = normalize_backend_selector(selector)
    if not wanted or not isinstance(item, dict):
        return False
    return wanted in {normalize_backend_selector(item.get(key)) for key in ("backend_id", "provider_id", "provider")}


def _registered_backend_rows(infos: Any, capability: str) -> list[Dict[str, Any]]:
    """One row per registered backend of `capability`, from AbstractCore backend records
    (`CapabilityBackendInfo.to_dict()`, as the registry gives them locally and the server's
    `GET /v1/capabilities` returns them): `backend_id`, `name` (the short name a request
    may use as `provider`), `priority`, and the plugin's description/hints when it gave them.
    """
    rows: list[Dict[str, Any]] = []
    for info in list(infos or []):
        row = dict(info.to_dict()) if callable(getattr(info, "to_dict", None)) else dict(info) if isinstance(info, dict) else {}
        if str(row.get("capability") or capability).strip() != capability:
            continue
        backend_id = str(row.get("backend_id") or "").strip()
        if not backend_id:
            continue
        row["name"] = backend_id.rsplit(":", 1)[-1]
        rows.append(row)
    return rows


def _music_registered_backends(registry: Any) -> list[Dict[str, Any]]:
    """Every music backend the AbstractCore registry holds (no backend is instantiated).

    This is what makes a backend a plugin adds visible to a host with no change here:
    the registry is the list (`_registered_backend_rows`).
    """
    return _registered_backend_rows(registry.list_backend_infos("music"), "music")


def _failed_listing(payload: Dict[str, Any], *, source: str, exc: BaseException) -> Dict[str, Any]:
    """A listing or selection answer that failed: `available: false`, `error` (the sentence
    from below, unchanged) and `error_details`, the same typed record a failed run carries
    (`capability_failures.capability_failure_details`: `failure_kind` `request_refused`
    when the names the caller gave select nothing, else `generation_failed`; `named_by`,
    `named_by_source`, `message`, `exception`, `details`)."""
    from .capability_failures import capability_failure_details

    out = _with_status(payload, source=source, available=False, error=str(exc))
    out["error_details"] = capability_failure_details(exc)
    return out


def _music_models_by_provider(models: list[Dict[str, Any]]) -> Dict[str, list[str]]:
    out: Dict[str, list[str]] = {}
    seen: Dict[str, set[str]] = {}
    for item in models:
        provider = _music_model_provider(item)
        model = _music_model_id(item)
        if not provider or not model:
            continue
        provider_seen = seen.setdefault(provider.lower(), set())
        if model.lower() in provider_seen:
            continue
        provider_seen.add(model.lower())
        out.setdefault(provider, []).append(model)
    return out


def _voice_record_provider(item: Any) -> str:
    if not isinstance(item, dict):
        return ""
    for key in ("provider", "engine_id", "engine", "backend"):
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    params = item.get("params")
    if isinstance(params, dict):
        for key in ("provider", "engine"):
            value = params.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    tags = item.get("tags")
    if isinstance(tags, dict):
        for key in ("provider", "engine_id"):
            value = tags.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return ""


def _voice_record_model(item: Any) -> str:
    if not isinstance(item, dict):
        return ""
    for key in ("model", "model_id", "voice_model", "language"):
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    params = item.get("params")
    if isinstance(params, dict):
        for key in ("model", "model_id"):
            value = params.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return ""


def _voice_record_key(item: Any) -> str:
    if not isinstance(item, dict):
        return str(item)
    key_parts = [
        _voice_record_provider(item),
        _voice_record_model(item),
        str(item.get("id") or item.get("profile_id") or item.get("voice_id") or item.get("qualified_id") or "").strip(),
    ]
    return "|".join(part for part in key_parts if part)


def _voice_catalog_controls() -> Dict[str, Any]:
    return {
        "speed": {"supported": True, "min": 0.5, "max": 2.0, "default": 1.0},
        "quality_preset": {"supported": True, "values": ["low", "standard", "high"], "default": "standard"},
        "instructions": {"supported": True},
        "profile": {"supported": True},
        "voice_clone": {"supported": True},
    }


def _vision_models_by_provider(models: list[Dict[str, Any]]) -> Dict[str, list[str]]:
    out: Dict[str, list[str]] = {}
    seen: Dict[str, set[str]] = {}
    for item in models:
        provider = str(item.get("provider") or item.get("owned_by") or item.get("backend") or "").strip()
        model = str(item.get("model") or item.get("routed_model") or item.get("model_id") or item.get("id") or "").strip()
        if not provider or not model:
            continue
        provider_seen = seen.setdefault(provider.lower(), set())
        if model.lower() in provider_seen:
            continue
        provider_seen.add(model.lower())
        out.setdefault(provider, []).append(model)
    return out


def _provider_filtered_values(payload: Dict[str, Any], provider: Optional[str], *map_keys: str) -> list[str]:
    wanted = str(provider or "").strip().lower()
    values: list[str] = []
    for key in map_keys:
        mapping = payload.get(key)
        if not isinstance(mapping, dict):
            continue
        if wanted:
            for map_provider, map_values in mapping.items():
                if str(map_provider or "").strip().lower() != wanted:
                    continue
                values.extend(str(x).strip() for x in (map_values or []) if isinstance(x, str) and str(x).strip())
        else:
            for map_values in mapping.values():
                values.extend(str(x).strip() for x in (map_values or []) if isinstance(x, str) and str(x).strip())
    return _dedupe_strings(values)


def _filter_provider_model_catalog_response(
    response: Dict[str, Any],
    *,
    provider: Optional[str],
    model_keys: tuple[str, ...],
) -> Dict[str, Any]:
    wanted = str(provider or "").strip()
    if not wanted:
        return response
    models = _provider_filtered_values(response, wanted, *model_keys)
    if not models:
        active = str(response.get("active_provider") or response.get("provider") or "").strip().lower()
        if active == wanted.lower():
            raw = response.get("models")
            if isinstance(raw, list):
                models = _dedupe_strings([str(x).strip() for x in raw if isinstance(x, str) and str(x).strip()])
    out = dict(response)
    out["provider"] = wanted
    out["providers"] = [wanted] if models else []
    out["models"] = models
    out["available"] = bool(models)
    return out


def _filter_voice_catalog_response(
    response: Dict[str, Any],
    *,
    provider: Optional[str],
    model: Optional[str],
    providers_only: bool,
) -> Dict[str, Any]:
    wanted_provider = str(provider or "").strip().lower()
    wanted_model = str(model or "").strip().lower()
    out = dict(response)
    record_values: list[Any] = []
    for key in ("profiles", "voices", "cloned_voices"):
        values = response.get(key)
        if isinstance(values, list):
            record_values.extend(values)
    derived_providers = [
        _voice_record_provider(item)
        for item in record_values
        if isinstance(item, dict) and _voice_record_provider(item)
    ]
    map_providers: list[str] = []
    for key in ("tts_models_by_provider", "tts_voices_by_provider", "tts_profiles_by_provider"):
        mapping = response.get(key)
        if isinstance(mapping, dict):
            map_providers.extend(str(k).strip() for k in mapping.keys() if str(k).strip())
    providers = _dedupe_strings(
        [
            str(x).strip()
            for x in list(response.get("tts_providers") or response.get("providers") or []) + derived_providers + map_providers
            if isinstance(x, str) and str(x).strip()
        ]
    )
    stt_providers = _dedupe_strings(
        [str(x).strip() for x in (response.get("stt_providers") or []) if isinstance(x, str) and str(x).strip()]
    )
    if wanted_provider:
        providers = [p for p in providers if p.lower() == wanted_provider]
        stt_providers = [p for p in stt_providers if p.lower() == wanted_provider]

    def keep_record(item: Any) -> bool:
        if not isinstance(item, dict):
            return not wanted_provider and not wanted_model
        item_provider = _voice_record_provider(item).lower()
        item_model = _voice_record_model(item).lower()
        if wanted_provider and item_provider and item_provider != wanted_provider:
            return False
        if wanted_model and item_model and item_model != wanted_model:
            return False
        return True

    if providers_only:
        out["providers"] = providers
        out["tts_providers"] = providers
        out["stt_providers"] = stt_providers
        out["profiles"] = []
        out["voices"] = []
        out["cloned_voices"] = []
        out["available"] = bool(providers or stt_providers)
        return out

    for key in ("profiles", "voices", "cloned_voices"):
        values = response.get(key)
        if isinstance(values, list):
            out[key] = [item for item in values if keep_record(item)]
    for key in ("tts_models_by_provider", "stt_models_by_provider", "tts_voices_by_provider", "tts_profiles_by_provider"):
        mapping = response.get(key)
        if isinstance(mapping, dict) and wanted_provider:
            out[key] = {k: v for k, v in mapping.items() if str(k).strip().lower() == wanted_provider}
    if wanted_provider:
        tts_models = _provider_filtered_values(response, wanted_provider, "tts_models_by_provider", "models_by_provider")
        stt_models = _provider_filtered_values(response, wanted_provider, "stt_models_by_provider")
        if not tts_models and str(response.get("active_provider") or response.get("provider") or "").strip().lower() == wanted_provider:
            raw = response.get("tts_models") or response.get("models")
            if isinstance(raw, list):
                tts_models = _dedupe_strings([str(x).strip() for x in raw if isinstance(x, str) and str(x).strip()])
        if not stt_models and str(response.get("active_stt_provider") or "").strip().lower() == wanted_provider:
            raw = response.get("stt_models")
            if isinstance(raw, list):
                stt_models = _dedupe_strings([str(x).strip() for x in raw if isinstance(x, str) and str(x).strip()])
        out["models"] = tts_models
        out["tts_models"] = tts_models
        if "stt_models" in out or stt_models:
            out["stt_models"] = stt_models
    out["providers"] = providers or out.get("providers") or []
    out["tts_providers"] = providers or out.get("tts_providers") or []
    out["stt_providers"] = stt_providers or out.get("stt_providers") or []
    return out


def _filter_vision_provider_models_response(
    response: Dict[str, Any],
    *,
    provider: Optional[str],
    providers_only: bool,
) -> Dict[str, Any]:
    wanted = str(provider or "").strip().lower()
    items = response.get("models")
    models = [dict(x) for x in items if isinstance(x, dict)] if isinstance(items, list) else []
    models_by_provider = _provider_string_map(response.get("models_by_provider"))
    if not models_by_provider:
        models_by_provider = _vision_models_by_provider(models)
    if wanted:
        by_provider = [
            item
            for item in models
            if str(item.get("provider") or item.get("owned_by") or "").strip().lower() == wanted
        ]
        if by_provider or any(str(key or "").strip().lower() == wanted for key in models_by_provider):
            models = by_provider
            models_by_provider = {
                key: values for key, values in models_by_provider.items() if str(key or "").strip().lower() == wanted
            }
        else:
            # A route may name the ENGINE where the catalog names its provider: the recommended
            # image route of an NVIDIA host is (`diffusers`, `black-forest-labs/FLUX.2-klein-4B`),
            # which the catalog lists as (`huggingface`, `diffusers/black-forest-labs/...`).
            # Asked by engine, answer that engine's models the way the route names them: under
            # the name asked for, `model` being the id without the engine in front (the routed
            # name stays in `routed_model`). The console said a downloaded FLUX.2 klein "is not
            # currently in the discovered image generation catalog for diffusers", and a model
            # picked from this list is stored as the recommendation would store it.
            asked = str(provider).strip()

            def engine(item: Dict[str, Any]) -> str:
                raw = item.get("raw") if isinstance(item.get("raw"), dict) else {}
                return str(item.get("backend") or raw.get("backend") or "").strip().lower()

            # Listed under the name asked for, so a client that filters by it keeps them.
            models = [
                dict(item, provider=asked, owned_by=asked, model=str(item.get("id") or item.get("model") or ""))
                for item in models
                if engine(item) == wanted
            ]
            models_by_provider = _vision_models_by_provider(models)
            response = dict(response, providers=[], available_providers=[])
    providers = _dedupe_strings(
        [str(x) for x in response.get("providers") or [] if isinstance(x, str)]
        + [str(x) for x in response.get("available_providers") or [] if isinstance(x, str)]
        + list(models_by_provider.keys())
        + [
            str(item.get("provider") or item.get("owned_by") or "").strip()
            for item in models
            if str(item.get("provider") or item.get("owned_by") or "").strip()
        ]
    )
    if wanted:
        providers = [p for p in providers if p.lower() == wanted]
    out = dict(response)
    out["providers"] = providers
    out["available_providers"] = [
        p
        for p in _dedupe_strings([str(x) for x in response.get("available_providers") or [] if isinstance(x, str)] or providers)
        if not wanted or p.lower() == wanted
    ] or providers
    out["models_by_provider"] = models_by_provider
    out["provider_models"] = _provider_models_from_mapping(models_by_provider)
    if providers_only:
        out["models"] = []
        out["available"] = bool(providers or out.get("available_providers"))
    else:
        out["models"] = models
        out["available"] = bool(models or models_by_provider)
    return out


def _vision_provider_model_item(*, provider: str, model_id: str, raw: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    provider_s = str(provider or "").strip() or "unknown"
    model_s = str(model_id or "").strip()
    item = {
        "id": model_s,
        "model": model_s,
        "provider": provider_s,
        "backend": provider_s,
        "routed_model": model_s,
        "object": "model",
        "owned_by": provider_s,
    }
    if isinstance(raw, dict):
        item["raw"] = dict(raw)
    return item


def _provider_models_from_cached_vision_response(cached: Optional[Dict[str, Any]], *, task: Optional[str]) -> Dict[str, Any]:
    models: list[Dict[str, Any]] = []
    values = cached.get("models") if isinstance(cached, dict) else None
    if isinstance(values, list):
        for item in values:
            if not isinstance(item, dict):
                continue
            model_id = str(item.get("id") or item.get("model") or "").strip()
            if not model_id:
                continue
            tasks = item.get("tasks")
            if task and isinstance(tasks, list) and task not in [str(t) for t in tasks]:
                continue
            provider = str(item.get("provider") or "huggingface").strip() or "huggingface"
            models.append(_vision_provider_model_item(provider=provider, model_id=model_id, raw=item))
    models_by_provider = _vision_models_by_provider(models)
    return {
        "available": bool(models),
        "route_available": True,
        "models": models,
        "models_by_provider": models_by_provider,
        "provider_models": _provider_models_from_mapping(models_by_provider),
        "providers": list(models_by_provider.keys()),
        "available_providers": list(models_by_provider.keys()),
        "task": task,
        "source": "abstractvision_local_cache",
        "stale": False,
        "refreshed_at": _utc_now_iso(),
        "error": None,
    }


def _merge_vision_provider_model_responses(*responses: Optional[Dict[str, Any]], task: Optional[str]) -> Dict[str, Any]:
    models: list[Dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    errors: list[str] = []
    providers: list[str] = []
    available_providers: list[str] = []
    for response in responses:
        if not isinstance(response, dict):
            continue
        err = response.get("error")
        if isinstance(err, str) and err.strip():
            errors.append(err.strip())
        providers.extend(str(x) for x in response.get("providers") or [] if isinstance(x, str))
        available_providers.extend(str(x) for x in response.get("available_providers") or [] if isinstance(x, str))
        items = response.get("models")
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            provider = str(item.get("provider") or item.get("owned_by") or "").strip()
            model = str(item.get("model") or item.get("routed_model") or item.get("id") or "").strip()
            if not model:
                continue
            key = (provider.lower(), model.lower())
            if key in seen:
                continue
            seen.add(key)
            models.append(dict(item))
    models_by_provider = _vision_models_by_provider(models)
    providers = _dedupe_strings(providers + list(models_by_provider.keys()))
    available_providers = _dedupe_strings(available_providers) or providers
    return {
        "available": bool(models or providers or available_providers),
        "route_available": True,
        "models": models,
        "models_by_provider": models_by_provider,
        "provider_models": _provider_models_from_mapping(models_by_provider),
        "providers": providers or available_providers,
        "available_providers": available_providers or providers,
        "task": task,
        "source": "abstractruntime.discovery",
        "stale": False,
        "refreshed_at": _utc_now_iso(),
        "error": "; ".join(errors) if errors and not models else None,
    }


def _with_status(
    payload: Dict[str, Any],
    *,
    source: str,
    available: Optional[bool] = None,
    error: Optional[str] = None,
) -> Dict[str, Any]:
    out = dict(payload)
    out["route_available"] = True
    out["source"] = source
    out.setdefault("stale", False)
    out["refreshed_at"] = _utc_now_iso()
    out["error"] = error
    if available is not None:
        out["available"] = bool(available)
    else:
        out.setdefault("available", True)
    return out


def _env_first(*names: str, default: Optional[str] = None) -> Optional[str]:
    for name in names:
        value = os.getenv(name)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return default


def _runtime_capability_owner_config(
    *,
    voice_base_url: Optional[str] = None,
    voice_api_key: Optional[str] = None,
    voice_openai_api_key: Optional[str] = None,
    vision_base_url: Optional[str] = None,
    vision_api_key: Optional[str] = None,
    music_base_url: Optional[str] = None,
    music_api_key: Optional[str] = None,
    voice_store_dir: Optional[str] = None,
    voice_library_dirs: Optional[list] = None,
) -> Dict[str, Any]:
    cfg: Dict[str, Any] = {}
    # The runtime's voice stores (AbstractVoice 0.19.0 plugin settings; runtime backlog 0851):
    # a personal store in front of read-only libraries, so this runtime lists and manages the
    # voices its own synthesis speaks with.
    if isinstance(voice_store_dir, str) and voice_store_dir.strip():
        cfg["voice_store_dir"] = voice_store_dir.strip()
    if voice_library_dirs:
        cfg["voice_library_dirs"] = [str(d) for d in voice_library_dirs if str(d or "").strip()]
    if isinstance(voice_base_url, str) and voice_base_url.strip():
        cfg["voice_remote_base_url"] = voice_base_url.strip()
    if isinstance(voice_api_key, str) and voice_api_key.strip():
        cfg["voice_remote_api_key"] = voice_api_key.strip()
    if isinstance(voice_openai_api_key, str) and voice_openai_api_key.strip():
        # Host-supplied OpenAI credential for AbstractVoice's `openai` engines
        # (plugin setting `voice_openai_api_key`; the plugin reads no env var for it).
        cfg["voice_openai_api_key"] = voice_openai_api_key.strip()
    if isinstance(vision_base_url, str) and vision_base_url.strip():
        cfg["vision_base_url"] = vision_base_url.strip()
        cfg.setdefault("vision_backend", "openai-compatible")
    if isinstance(vision_api_key, str) and vision_api_key.strip():
        cfg["vision_api_key"] = vision_api_key.strip()
    if isinstance(music_base_url, str) and music_base_url.strip():
        cfg["music_acemusic_base_url"] = music_base_url.strip()
    if isinstance(music_api_key, str) and music_api_key.strip():
        cfg["music_acemusic_api_key"] = music_api_key.strip()
    for env_key, cfg_key in {
        "ABSTRACTVOICE_TTS_ENGINE": "voice_tts_engine",
        "ABSTRACTVOICE_STT_ENGINE": "voice_stt_engine",
        "ABSTRACTVOICE_TTS_MODEL": "voice_tts_model",
        "ABSTRACTVOICE_STT_MODEL": "voice_stt_model",
        "ABSTRACTVOICE_REMOTE_BASE_URL": "voice_remote_base_url",
        "ABSTRACTVOICE_REMOTE_API_KEY": "voice_remote_api_key",
        "ABSTRACTVISION_BACKEND": "vision_backend",
        "ABSTRACTVISION_BASE_URL": "vision_base_url",
        "ABSTRACTVISION_API_KEY": "vision_api_key",
        # Mapped so an operator-set budget still wins over the discovery
        # default applied below; the plugin reads this env var itself, and
        # without the mapping our default would silently shadow it.
        "ABSTRACTVISION_TIMEOUT_S": "vision_timeout_s",
        "ABSTRACTVISION_MODEL_ID": "vision_model_id",
        "ABSTRACTVISION_DIFFUSERS_MODEL_ID": "vision_model_id",
        "ABSTRACTVISION_MFLUX_MODEL": "vision_mflux_model",
        "ABSTRACTVISION_MFLUX_BASE_MODEL": "vision_mflux_base_model",
        "ABSTRACTVISION_MODEL_DIR": "vision_model_dir",
        "ABSTRACTVISION_MFLUX_ALLOW_DOWNLOAD": "vision_mflux_allow_download",
        "ABSTRACTVISION_DIFFUSERS_DEVICE": "vision_device",
        "ABSTRACTVISION_DIFFUSERS_TORCH_DTYPE": "vision_torch_dtype",
        "ABSTRACTVISION_SDCPP_MODEL": "vision_sdcpp_model",
        "ABSTRACTVISION_SDCPP_DIFFUSION_MODEL": "vision_sdcpp_diffusion_model",
        "ABSTRACTVISION_SDCPP_BIN": "vision_sdcpp_bin",
        # Music: credentials only. The backend, the model and the endpoint are never read
        # from the environment (AbstractMusic 0.2 retired those variables itself; mapping
        # them here re-enabled them, and a stale ABSTRACTMUSIC_BACKEND now makes AbstractCore
        # refuse every music lookup). A host passes them as arguments.
        "ABSTRACTMUSIC_API_KEY": "music_acemusic_api_key",
        "ACEMUSIC_API_KEY": "music_acemusic_api_key",
    }.items():
        value = os.getenv(env_key)
        if isinstance(value, str) and value.strip() and cfg_key not in cfg:
            cfg[cfg_key] = value.strip()
    # BOUND THE REMOTE ENGINES, AND ONLY THE REMOTE ONES (operator ruling
    # 2026-08-03). This owner config is built for DISCOVERY only -- every caller
    # lives in this module -- so the budget here never reaches synthesis.
    #
    # `voice_remote_timeout_s` is the plugin's own knob for calls that leave the
    # machine; it defaulted to unbounded, so one unreachable TTS endpoint stalled
    # the whole voice catalog. Measured: 66s and then a DROPPED connection (no
    # HTTP status at all), against ~1s when reachable. Local engines never read
    # it -- they load weights from disk, which is legitimately slow and must not
    # be cut off at 5s.
    cfg.setdefault("voice_remote_timeout_s", _discovery_timeout_s())
    # `vision_timeout_s` is the SAME knob for AbstractVision, and it was the
    # single biggest number in the whole discovery family. Unset, the
    # OpenAI-compatible vision backend builds its catalog client with
    # timeout_s=300.0; against an unreachable host the kernel's own TCP
    # connect ceiling lands first, so `local_list_vision_provider_models`
    # measured 82.5s of which ONE socket.connect was 75.00s (91% of wall,
    # cProfile + connect census). Not fifteen providers -- one connect nobody
    # had bounded.
    #
    # On this backend timeout_s reaches the CATALOG path only: it feeds
    # `_control_timeout()`, used by `_get_json` (GET /models), while
    # `_generation_timeout()` returns None and stays unbounded. And this owner
    # config is discovery-only regardless -- every caller lives in this module.
    cfg.setdefault("vision_timeout_s", _discovery_timeout_s())
    return cfg


def _runtime_capability_registry(
    *,
    voice_base_url: Optional[str] = None,
    voice_api_key: Optional[str] = None,
    voice_openai_api_key: Optional[str] = None,
    vision_base_url: Optional[str] = None,
    vision_api_key: Optional[str] = None,
    music_base_url: Optional[str] = None,
    music_api_key: Optional[str] = None,
    voice_store_dir: Optional[str] = None,
    voice_library_dirs: Optional[list] = None,
    host_preferences: bool = True,
) -> Any:
    """The capability registry discovery reads. `host_preferences=False`: none of the
    preferences below (selection answers for a request's own names)."""
    from abstractcore.capabilities import CapabilityRegistry

    preferred_backends: Dict[str, str] = {}
    # No music preference from the environment: discovery lists every music backend the
    # registry holds, and a request names its backend itself (`provider`). Voice, audio and
    # vision still read `ABSTRACTCORE_<CAPABILITY>_BACKEND` here (same defect, not music's lane).
    for capability in ("voice", "audio", "vision") if host_preferences else ():
        value = _env_first(f"ABSTRACTCORE_{capability.upper()}_BACKEND")
        if value:
            preferred_backends[capability] = value
    owner = type(
        "_RuntimeCapabilityOwner",
        (),
        {
            "config": _runtime_capability_owner_config(
                voice_base_url=voice_base_url,
                voice_api_key=voice_api_key,
                voice_openai_api_key=voice_openai_api_key,
                vision_base_url=vision_base_url,
                vision_api_key=vision_api_key,
                music_base_url=music_base_url,
                music_api_key=music_api_key,
                voice_store_dir=voice_store_dir,
                voice_library_dirs=voice_library_dirs,
            )
        },
    )()
    return CapabilityRegistry(owner, preferred_backends=preferred_backends)


def local_list_providers(
    *,
    include_models: bool = False,
    default_provider: Optional[str] = None,
    default_model: Optional[str] = None,
) -> Dict[str, Any]:
    try:
        from abstractcore.providers.registry import get_all_providers_with_models

        providers = get_all_providers_with_models(include_models=bool(include_models))
    except Exception as exc:
        return _with_status(
            {
                "items": [],
                "default_provider": default_provider,
                "default_model": default_model,
            },
            source="abstractcore.local",
            available=False,
            error=str(exc),
        )

    items: list[Dict[str, Any]] = []
    if isinstance(providers, list):
        for provider in providers:
            if isinstance(provider, dict):
                name = provider.get("name")
                if isinstance(name, str) and name.strip():
                    items.append(dict(provider))
    items.sort(key=lambda item: str(item.get("name") or ""))
    return _with_status(
        {
            "items": items,
            "default_provider": default_provider,
            "default_model": default_model,
        },
        source="abstractcore.local",
        available=bool(items),
        error=None,
    )


def local_list_provider_models(
    provider_name: str,
    *,
    base_url: Optional[str] = None,
    provider_api_key: Optional[str] = None,
    input_type: Optional[str] = None,
    output_type: Optional[str] = None,
    capability_route: Optional[Any] = None,
    timeout_s: Optional[float] = None,
) -> Dict[str, Any]:
    provider_text = str(provider_name or "").strip()
    if not provider_text:
        return _with_status(
            {"provider": None, "models": []},
            source="abstractcore.local",
            available=False,
            error="provider_name is required",
        )
    kwargs: Dict[str, Any] = {}
    if isinstance(base_url, str) and base_url.strip():
        kwargs["base_url"] = base_url.strip()
    if isinstance(provider_api_key, str) and provider_api_key.strip():
        kwargs["api_key"] = provider_api_key.strip()
    kwargs["timeout"] = _discovery_timeout_s(timeout_s)
    try:
        input_capabilities = _provider_model_input_capabilities(input_type)
        output_capabilities = _provider_model_output_capabilities(output_type)
        capability_routes = _provider_model_capability_routes(capability_route)
    except ValueError as exc:
        return _with_status(
            {"provider": provider_text, "models": []},
            source="abstractcore.local",
            available=False,
            error=str(exc),
        )
    if input_capabilities:
        kwargs["input_capabilities"] = input_capabilities
    if output_capabilities:
        kwargs["output_capabilities"] = output_capabilities
    if capability_routes:
        kwargs["capability_routes"] = capability_routes
    try:
        from abstractcore.providers.registry import get_available_models_for_provider

        models = get_available_models_for_provider(
            provider_text,
            raise_on_error=True,
            **kwargs,
        )
    except Exception as exc:
        return _with_status(
            {"provider": provider_text, "models": []},
            source="abstractcore.local",
            available=False,
            error=str(exc),
        )
    out = [str(model).strip() for model in list(models or []) if isinstance(model, str) and str(model).strip()]
    out.sort()
    return _with_status(
        {"provider": provider_text, "models": out},
        source="abstractcore.local",
        available=bool(out),
        error=None,
    )


def _provider_model_input_capabilities(value: Optional[str]) -> Optional[list[Any]]:
    raw = str(value or "").strip().lower()
    if not raw:
        return None
    try:
        from abstractcore.providers.model_capabilities import ModelInputCapability

        return [ModelInputCapability(raw)]
    except Exception as exc:
        raise ValueError(f"Unsupported input_type filter: {raw}") from exc


def _provider_model_output_capabilities(value: Optional[str]) -> Optional[list[Any]]:
    raw = str(value or "").strip().lower()
    if not raw:
        return None
    try:
        from abstractcore.providers.model_capabilities import ModelOutputCapability

        return [ModelOutputCapability(raw)]
    except Exception as exc:
        raise ValueError(f"Unsupported output_type filter: {raw}") from exc


def _provider_model_capability_routes(value: Optional[Any]) -> Optional[list[str]]:
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    try:
        from abstractcore.providers.model_capabilities import normalize_capability_route_filter

        routes = normalize_capability_route_filter(value)
        return routes or None
    except Exception as exc:
        raise ValueError(f"Unsupported capability_route filter: {value}") from exc


def local_list_embedding_models(
    *,
    base_url: Optional[str] = None,
    provider_api_key: Optional[str] = None,
    provider: Optional[str] = None,
    providers_only: bool = False,
    timeout_s: Optional[float] = None,
) -> Dict[str, Any]:
    provider_text = str(provider or "").strip().lower()
    provider_details = _embedding_provider_details(provider_text or None)
    providers = _embedding_provider_ids(provider_text or None)
    if provider_text and not provider_details:
        return _with_status(
            {
                "kind": "embedding_providers" if providers_only else "embedding_models",
                "scope": "embedding.text",
                "provider": provider_text,
                "providers": [],
                "available_providers": [],
                "embedding_providers": [],
                "provider_details": [],
                "models": [],
                "embedding_models": [],
                "models_by_provider": {},
                "embedding_models_by_provider": {},
                "provider_models": [],
            },
            source="abstractcore.embeddings",
            available=False,
            error=f"Unsupported embedding provider: {provider_text}",
        )

    if providers_only:
        return _with_status(
            {
                "kind": "embedding_providers",
                "scope": "embedding.text",
                "provider": provider_text or None,
                "providers": providers,
                "available_providers": providers,
                "embedding_providers": providers,
                "provider_details": provider_details,
                "models": [],
                "embedding_models": [],
                "models_by_provider": {},
                "embedding_models_by_provider": {},
                "provider_models": [],
            },
            source="abstractcore.embeddings",
            available=bool(providers),
            error=None,
        )

    models_by_provider: Dict[str, list[str]] = {}
    errors: list[str] = []

    def add_models(provider_id: str, values: list[str]) -> None:
        cleaned = _dedupe_strings([str(item).strip() for item in values if isinstance(item, str) and str(item).strip()])
        if cleaned:
            models_by_provider[provider_id] = cleaned

    if provider_text in {"", "huggingface"}:
        try:
            from abstractcore.embeddings import list_available_models

            add_models("huggingface", list(list_available_models() or []))
        except Exception as exc:
            errors.append(f"huggingface: {exc}")

    remote_like = [p for p in providers if p != "huggingface"]
    if provider_text and provider_text != "huggingface":
        remote_like = [provider_text]

    # THE EMBEDDING PROVIDERS ARE PROBED TOGETHER, NOT ONE AFTER ANOTHER.
    # Measured serially against one unreachable host: lmstudio 5.14s, ollama
    # 5.02s, vllm 5.02s, openai 1.29s, openai-compatible 5.02s, openrouter
    # 0.02s, portkey 5.02s -- 26.5s of wall for a picker, with every single
    # probe already correctly bounded at 5s. The budget was never the problem;
    # the summation was.
    #
    # Safe to thread: `get_available_models_for_provider` builds a FRESH
    # provider instance per call and shares nothing mutable between distinct
    # provider names -- the registry's only write is the idempotent lazy
    # `provider_info.provider_class` assignment, which is per-provider and
    # guarded underneath by the import lock. The imports and the config/registry
    # singletons below are warmed on THIS thread first, so no worker races to
    # construct them.
    if remote_like:
        try:
            from abstractcore.providers.model_capabilities import ModelOutputCapability
            from abstractcore.providers.registry import (
                get_available_models_for_provider,
                get_provider_registry,
            )

            try:
                get_provider_registry()
            except Exception:  # noqa: BLE001 - warming is best effort; probes report their own errors
                pass

            base_kwargs: Dict[str, Any] = {"output_capabilities": [ModelOutputCapability.EMBEDDINGS]}
            if isinstance(base_url, str) and base_url.strip():
                base_kwargs["base_url"] = base_url.strip()
            if isinstance(provider_api_key, str) and provider_api_key.strip():
                base_kwargs["api_key"] = provider_api_key.strip()
            base_kwargs["timeout"] = _discovery_timeout_s(timeout_s)

            def _probe_embedding_provider(provider_id: str) -> list[str]:
                return list(get_available_models_for_provider(provider_id, **dict(base_kwargs)) or [])

            probed = _probe_in_parallel(list(remote_like), _probe_embedding_provider)
        except Exception as exc:  # noqa: BLE001 - an import failure used to fail every provider
            probed = [(provider_id, None, exc) for provider_id in remote_like]

        for provider_id, models, error in probed:
            if error is not None:
                errors.append(f"{provider_id}: {error}")
                continue
            add_models(provider_id, list(models or []))

    if provider_text:
        models_by_provider = {
            key: value
            for key, value in models_by_provider.items()
            if key.strip().lower() == provider_text
        }
    models = _dedupe_strings([model for values in models_by_provider.values() for model in values])
    model_providers = _dedupe_strings(list(models_by_provider.keys()))
    return _with_status(
        {
            "kind": "embedding_models",
            "scope": "embedding.text",
            "provider": provider_text or None,
            "providers": model_providers or providers,
            "available_providers": providers,
            "embedding_providers": providers,
            "provider_details": provider_details,
            "models": models,
            "embedding_models": models,
            "models_by_provider": models_by_provider,
            "embedding_models_by_provider": models_by_provider,
            "provider_models": _provider_models_from_mapping(models_by_provider),
        },
        source="abstractcore.embeddings",
        available=bool(models_by_provider),
        error="; ".join(errors) if errors and not models_by_provider else None,
    )


def local_get_model_capabilities(model_name: str) -> Dict[str, Any]:
    model_text = str(model_name or "").strip()
    if not model_text:
        return _with_status(
            {"model": None, "capabilities": {}},
            source="abstractcore.local",
            available=False,
            error="model_name is required",
        )
    try:
        from abstractcore.architectures.detection import get_model_capabilities

        capabilities = get_model_capabilities(model_text)
    except Exception as exc:
        return _with_status(
            {"model": model_text, "capabilities": {}},
            source="abstractcore.local",
            available=False,
            error=str(exc),
        )
    if not isinstance(capabilities, dict):
        capabilities = {}
    return _with_status(
        {"model": model_text, "capabilities": dict(capabilities)},
        source="abstractcore.local",
        available=bool(capabilities),
        error=None,
    )


def local_get_voice_catalog(
    *,
    base_url: Optional[str] = None,
    provider_api_key: Optional[str] = None,
    voice_openai_api_key: Optional[str] = None,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    providers_only: bool = False,
    language: Optional[str] = None,
    voice_store_dir: Optional[str] = None,
    voice_library_dirs: Optional[list] = None,
) -> Dict[str, Any]:
    try:
        voice = _runtime_capability_registry(
            voice_base_url=base_url,
            voice_api_key=provider_api_key,
            voice_openai_api_key=voice_openai_api_key,
            voice_store_dir=voice_store_dir,
            voice_library_dirs=voice_library_dirs,
        ).voice
        # `language` (AbstractCore 2.30.0+) keeps the voices that speak it, natives first; it is
        # passed only when asked, and AbstractCore raises if its backend cannot filter.
        lang = str(language or "").strip() or None
        catalog = (
            voice.voice_catalog(
                provider=provider, model=model, providers_only=providers_only, **({"language": lang} if lang else {})
            )
            if hasattr(voice, "voice_catalog")
            else {}
        )
    except Exception as exc:
        payload = _with_status(
            {
                "kind": "tts",
                "profiles": [],
                "voices": [],
                "cloned_voices": [],
                "models": [],
                "tts_models": [],
                "stt_models": [],
                "providers": [],
                "tts_providers": [],
                "stt_providers": [],
                "controls": _voice_catalog_controls(),
            },
            source="abstractvoice.local",
            available=False,
            error=str(exc),
        )
        return _filter_voice_catalog_response(payload, provider=provider, model=model, providers_only=providers_only)

    out = dict(catalog) if isinstance(catalog, dict) else {}
    out.setdefault("kind", "tts")
    out.setdefault("profiles", [])
    out.setdefault("voices", out.get("profiles") if isinstance(out.get("profiles"), list) else [])
    out.setdefault("cloned_voices", [])
    out.setdefault("models", out.get("tts_models") if isinstance(out.get("tts_models"), list) else [])
    out.setdefault("tts_models", out.get("models") if isinstance(out.get("models"), list) else [])
    out.setdefault("stt_models", [])
    out.setdefault("controls", _voice_catalog_controls())
    payload = _with_status(
        out,
        source="abstractvoice.local",
        available=bool(
            out.get("profiles")
            or out.get("voices")
            or out.get("cloned_voices")
            or out.get("tts_models")
            or out.get("stt_models")
            or out.get("tts_providers")
            or out.get("stt_providers")
        ),
        error=None,
    )
    return _filter_voice_catalog_response(payload, provider=provider, model=model, providers_only=providers_only)


def _catalog_unavailable_reason(catalog: Any) -> Optional[str]:
    reason = catalog.get("unavailable_reason") if isinstance(catalog, dict) else None
    return reason.strip() if isinstance(reason, str) and reason.strip() else None


def _tts_listing_failure_reason(voice: Any, catalog: Any, *, provider: Optional[str], exc: Exception) -> str:
    """The `error` of a TTS listing whose engine raised: AbstractVoice's own reason first (0968).

    A voice engine that cannot run often raises while it is being built, before any
    catalog comes back, so the bare exception text ("No module named ...") used to be
    the whole answer. The catalog it already returned, or else the engine-free
    providers-only catalog, says why in plain words (`unavailable_reason`); the
    exception is kept, worded for a person, only when neither does.
    """
    reason = _catalog_unavailable_reason(catalog)
    if reason is None and voice is not None and hasattr(voice, "voice_catalog"):
        try:
            reason = _catalog_unavailable_reason(voice.voice_catalog(provider=provider, providers_only=True))
        except Exception:
            reason = None
    if reason is not None:
        return reason
    detail = str(exc).strip() or type(exc).__name__
    return f"the text-to-speech engine could not list its models: {detail}"


def local_list_tts_models(
    *,
    base_url: Optional[str] = None,
    provider_api_key: Optional[str] = None,
    voice_openai_api_key: Optional[str] = None,
    provider: Optional[str] = None,
) -> Dict[str, Any]:
    voice: Any = None
    catalog: Any = {}
    try:
        voice = _runtime_capability_registry(
            voice_base_url=base_url,
            voice_api_key=provider_api_key,
            voice_openai_api_key=voice_openai_api_key,
        ).voice
        catalog = voice.voice_catalog(provider=provider) if hasattr(voice, "voice_catalog") else {}
        models = voice.list_tts_models(provider=provider)
    except Exception as exc:
        return _filter_provider_model_catalog_response(
            _with_status(
                {
                    "models": [],
                    "providers": [],
                    "available_providers": [],
                    "active_provider": None,
                    "models_by_provider": {},
                    "tts_models_by_provider": {},
                    "provider_models": [],
                    "controls": _voice_catalog_controls(),
                },
                source="abstractvoice.local",
                available=False,
                error=_tts_listing_failure_reason(voice, catalog, provider=provider, exc=exc),
            ),
            provider=provider,
            model_keys=("models_by_provider", "tts_models_by_provider"),
        )

    if not isinstance(catalog, dict):
        catalog = {}
    models_by_provider = _provider_string_map(catalog.get("tts_models_by_provider"))
    cleaned = _dedupe_strings(
        [str(item) for values in models_by_provider.values() for item in values]
        + [str(item) for item in list(models or [])]
    )
    providers = _dedupe_strings(
        [str(item) for item in list(catalog.get("tts_providers") or []) if isinstance(item, str)]
        + list(models_by_provider.keys())
    )
    active_provider = str(catalog.get("active_tts_provider") or catalog.get("engine_id") or "").strip()
    if cleaned and not models_by_provider and (active_provider or providers):
        models_by_provider[active_provider or providers[0]] = cleaned
    payload = _with_status(
        {
            "models": cleaned,
            "active_model": cleaned[0] if cleaned else None,
            "providers": providers,
            "available_providers": list(catalog.get("available_tts_providers") or providers)
            if isinstance(catalog.get("available_tts_providers"), list)
            else providers,
            "active_provider": active_provider or (providers[0] if providers else None),
            "models_by_provider": models_by_provider,
            "tts_models_by_provider": models_by_provider,
            "provider_models": _provider_models_from_mapping(models_by_provider),
            "controls": _voice_catalog_controls(),
        },
        source="abstractvoice.local",
        available=bool(cleaned or providers),
        error=None,
    )
    out = _filter_provider_model_catalog_response(
        payload,
        provider=provider,
        model_keys=("models_by_provider", "tts_models_by_provider"),
    )
    if not out.get("available"):
        # An unavailable listing says WHY: AbstractVoice (>= 0.13) explains it
        # in the catalog's `unavailable_reason` (no OpenAI key, engine not
        # installed, unknown provider); `available: false, error: null` hid it.
        reason = catalog.get("unavailable_reason")
        if isinstance(reason, str) and reason.strip():
            out["error"] = reason.strip()
    return out


def local_list_stt_models(
    *,
    base_url: Optional[str] = None,
    provider_api_key: Optional[str] = None,
    voice_openai_api_key: Optional[str] = None,
    provider: Optional[str] = None,
) -> Dict[str, Any]:
    provider_s = str(provider or "").strip()
    try:
        voice = _runtime_capability_registry(
            voice_base_url=base_url,
            voice_api_key=provider_api_key,
            voice_openai_api_key=voice_openai_api_key,
        ).voice
        if provider_s and hasattr(voice, "list_stt_models"):
            try:
                models = voice.list_stt_models(provider=provider_s)
            except TypeError:
                models = voice.list_stt_models()
            cleaned = _dedupe_strings([str(item) for item in list(models or [])])
            payload = _with_status(
                {
                    "models": cleaned,
                    "active_model": cleaned[0] if cleaned else None,
                    "providers": [provider_s],
                    "available_providers": [provider_s] if cleaned else [],
                    "active_provider": provider_s if cleaned else None,
                    "models_by_provider": {provider_s: cleaned} if cleaned else {},
                    "stt_models_by_provider": {provider_s: cleaned} if cleaned else {},
                    "provider_models": _provider_models_from_mapping({provider_s: cleaned}) if cleaned else [],
                    "controls": _voice_catalog_controls(),
                },
                source="abstractvoice.local",
                available=bool(cleaned),
                error=None,
            )
            return _filter_provider_model_catalog_response(
                payload,
                provider=provider_s,
                model_keys=("models_by_provider", "stt_models_by_provider"),
            )
        catalog = voice.voice_catalog(provider=provider_s or None) if hasattr(voice, "voice_catalog") else {}
        try:
            models = voice.list_stt_models(provider=provider_s or None)
        except TypeError:
            models = voice.list_stt_models()
    except Exception as exc:
        return _filter_provider_model_catalog_response(
            _with_status(
                {
                    "models": [],
                    "providers": [],
                    "available_providers": [],
                    "active_provider": None,
                    "models_by_provider": {},
                    "stt_models_by_provider": {},
                    "provider_models": [],
                },
                source="abstractvoice.local",
                available=False,
                error=str(exc),
            ),
            provider=provider,
            model_keys=("models_by_provider", "stt_models_by_provider"),
        )

    if not isinstance(catalog, dict):
        catalog = {}
    models_by_provider = _provider_string_map(catalog.get("stt_models_by_provider"))
    cleaned = _dedupe_strings(
        [str(item) for values in models_by_provider.values() for item in values]
        + [str(item) for item in list(models or [])]
    )
    providers = _dedupe_strings(
        [str(item) for item in list(catalog.get("stt_providers") or []) if isinstance(item, str)]
        + list(models_by_provider.keys())
    )
    active_provider = str(catalog.get("active_stt_provider") or "").strip()
    if cleaned and not models_by_provider and (active_provider or providers):
        # The catalog carried no per-provider STT map (AbstractVoice's light
        # catalog, e.g. when the default OpenAI engine has no key). The flat
        # list spans every engine, so attributing it to the active provider
        # advertised OpenAI's gpt-4o-transcribe as a faster-whisper model and
        # as the active model (framework backlog 0989). Ask each provider for
        # its own list instead; that call is engine-free.
        for provider_id in _dedupe_strings(([active_provider] if active_provider else []) + providers):
            try:
                provider_models = voice.list_stt_models(provider=provider_id)
            except Exception:
                continue
            provider_cleaned = _dedupe_strings([str(item) for item in list(provider_models or [])])
            if provider_cleaned:
                models_by_provider[provider_id] = provider_cleaned
    active_provider_value = active_provider or (providers[0] if providers else None)
    if active_provider_value and models_by_provider:
        active_provider_models = models_by_provider.get(active_provider_value) or []
        active_model = active_provider_models[0] if active_provider_models else None
    else:
        active_model = cleaned[0] if cleaned else None
    payload = _with_status(
        {
            "models": cleaned,
            "active_model": active_model,
            "providers": providers,
            "available_providers": list(catalog.get("available_stt_providers") or providers)
            if isinstance(catalog.get("available_stt_providers"), list)
            else providers,
            "active_provider": active_provider_value,
            "models_by_provider": models_by_provider,
            "stt_models_by_provider": models_by_provider,
            "provider_models": _provider_models_from_mapping(models_by_provider),
        },
        source="abstractvoice.local",
        available=bool(cleaned or providers),
        error=None,
    )
    return _filter_provider_model_catalog_response(
        payload,
        provider=provider,
        model_keys=("models_by_provider", "stt_models_by_provider"),
    )


def local_list_music_providers(
    *,
    task: Optional[str] = None,
    base_url: Optional[str] = None,
    provider_api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Every music provider the registered backends know, with the models each declares.

    - `providers` / `available_providers`: the provider ids with a model that can run on this
      machine now (`music.list_models` records whose `metadata.usable` is true).
    - `provider_details`: EVERY provider record, usable or not (AbstractCore
      `music.provider_details`, which asks every registered backend group): the plugin's
      record as given -- `usable`, `metadata.models` (every model the provider declares,
      downloaded or not), `metadata.cached_models` (those on this machine), `metadata.reason`.
    - `declared_models`: one row per model a registered backend DECLARES to AbstractCore's
      registry (`CapabilityRegistry.declared_models`: what a request's `model` selects),
      downloaded or not (`_music_declared_model_rows`).
    - `registered_backends`: every registered music backend id with its short name.

    None of these comes from a list kept here.
    """
    task_value = str(task or "").strip() or "text_to_music"
    registered: list[Dict[str, Any]] = []
    try:
        registry = _runtime_capability_registry(
            music_base_url=base_url,
            music_api_key=provider_api_key,
        )
        registered = _music_registered_backends(registry)
        declarations = registry.declared_models("music")
        music = registry.music
        # Two discovery rounds, as before (`available_providers` was the first): the model
        # records say which models can run now (each row's `usable`), and the providers that
        # have one are the usable providers.
        listed = [dict(item) for item in list(music.list_models(task=task_value) or []) if isinstance(item, dict)]
        details = [dict(item) for item in list(music.provider_details(task=task_value) or []) if isinstance(item, dict)]
    except Exception as exc:
        return _failed_listing(
            {
                "task": task_value,
                "providers": [],
                "available_providers": [],
                "provider_details": [],
                "declared_models": [],
                "registered_backends": registered,
            },
            source="abstractmusic.local",
            exc=exc,
        )

    usable = [item for item in listed if _record_usable(item)]
    providers = _dedupe_strings([_music_model_provider(item) for item in usable if _music_model_provider(item)])
    return _with_status(
        {
            "task": task_value,
            "providers": providers,
            "available_providers": providers,
            "provider_details": details,
            "declared_models": _music_declared_model_rows(
                details, registered=registered, declarations=declarations, usable=usable, listed=listed
            ),
            "registered_backends": registered,
            "error_details": None,
        },
        source="abstractmusic.local",
        available=bool(providers or details),
        error=None,
    )


def _declared_download(entry: Any, model_key: Any) -> Optional[Dict[str, Any]]:
    """THE reader of a declared download plan: what an explicit download of a model fetches, as
    its backend's declaration states it (AbstractCore's `CapabilityRegistry.declared_models`
    entry, local, or the server's `GET /v1/capabilities` `declared_models` entry:
    `downloads[model_id]`), as a row shows it: `repo_id`, `allow_patterns` (null: the whole
    repository), `revision`, `size_bytes` (null when not stated) and `requires` (what it needs
    besides; null when nothing). Null when the declaration states no download for the model
    (and from an AbstractCore server before 2.43.0, whose declarations have no `downloads`)."""
    from abstractcore.capabilities.backend_selectors import normalize_model_id

    downloads = entry.get("downloads") if isinstance(entry, dict) else None
    if not isinstance(downloads, dict):
        return None
    plan = next((p for m, p in downloads.items() if normalize_model_id(m) == model_key), None)
    if not isinstance(plan, dict) or not plan.get("repo_id"):
        return None
    patterns, requires = plan.get("allow_patterns"), plan.get("requires")
    return {
        "repo_id": plan.get("repo_id"),
        "allow_patterns": list(patterns) if patterns else None,
        "revision": plan.get("revision"),
        "size_bytes": plan.get("size_bytes") if isinstance(plan.get("size_bytes"), int) else None,
        "requires": list(requires) if requires else None,
    }


def _record_flag(record: Dict[str, Any], name: str) -> Optional[bool]:
    """A model record's `usable` / `cached` flag: AbstractCore's first-class field of the record,
    else (an AbstractCore server before 2.43.0, which does not lift it) the plugin's `metadata` as AbstractCore
    keeps it (`raw_metadata`); None when the record states neither."""
    value = record.get(name)
    if isinstance(value, bool):
        return value
    meta = record.get("raw_metadata") if isinstance(record.get("raw_metadata"), dict) else record.get("metadata")
    value = meta.get(name) if isinstance(meta, dict) else None
    return value if isinstance(value, bool) else None


def _record_usable(record: Dict[str, Any]) -> bool:
    """Whether a model record can run now (`_record_flag(record, "usable")`). A record without
    the flag comes from a listing of runnable models only (AbstractMusic 0.2.2): usable."""
    value = _record_flag(record, "usable")
    return True if value is None else value


def _music_declared_model_rows(
    details: list[Dict[str, Any]],
    *,
    registered: Optional[list[Dict[str, Any]]] = None,
    declarations: Optional[Dict[str, Dict[str, Any]]] = None,
    usable: Optional[list[Dict[str, Any]]] = None,
    listed: Optional[list[Dict[str, Any]]] = None,
    backend_id: Optional[str] = None,
) -> list[Dict[str, Any]]:
    """One row per model a registered music backend runs FOR THE LISTED TASK, downloaded or
    not: `backend_id`, `provider_id`, `model_id`, `remote`, `downloaded`, `declared`,
    `download` (and `usable` when `usable` model records are given).

    Which models are rows: the plugin's task listing is the authority. A backend whose listed
    records carry the plugin's flags (at least one record has `usable`: the plugin lists every
    model of the task, runnable or not) has exactly its listed models as rows, joined with its
    declaration for `declared`, `remote` and `download`; a model it declares but does not list
    for this task (a sound-effects model in a music listing) is not a row. A backend with no
    flag-carrying record (AbstractMusic 0.2.2, or nothing listed for the task) has the rows
    below, from its declaration.

    - With `declarations` (AbstractCore's `CapabilityRegistry.declared_models`, locally):
      every model each registered backend DECLARES (`declared: true`), which is what a
      request's `model` selects; a backend that declares an empty list or nothing runs any
      checkpoint it is given, and its rows are the models its plugin lists
      (`metadata.models`, `declared: false`).
    - Without (a remote AbstractCore server, which does not report declarations): the
      models each provider record lists (`metadata.models`), `declared: null`.
    - `downloaded`: the plugin's own verdict (`metadata.cached_models` of the backend's
      provider record, or of its model records in `listed`): true / false for a local model,
      null for a remote service or when the plugin gives none. With no verdict at all (a
      plugin that lists only runnable models): true for a local model that can run now, else
      null.
    - `usable`: the model can run now (it is among `usable`, the records `_record_usable`
      keeps); present when `usable` is given.
    - `download`: what an explicit download of the model fetches, from the backend's
      declaration (`_declared_download`), or null.
    - `listed`: every model record a `list_models` round returned (usable or not): their
      verdicts, and the models of a backend that runs any checkpoint.
    - `backend_id`: only that backend's rows.
    """
    from abstractcore.capabilities.backend_selectors import normalize_model_id

    records: Dict[str, Dict[str, Any]] = {}
    for record in details:
        bid = str(record.get("backend_id") or "").strip()
        if bid and bid not in records:
            records[bid] = record
    if declarations is not None:
        backend_ids = [str(row.get("backend_id")) for row in registered or [] if row.get("backend_id")]
        backend_ids += [bid for bid in declarations if bid not in backend_ids]
    else:
        backend_ids = list(records)
    # The plugin's weight verdict carried on the runnable models' own records
    # (`metadata.cached_models` of their provider, kept by AbstractCore as `raw_metadata`), so
    # `list_music_models` gives true / false from its single discovery round when the plugin
    # puts it there.
    record_cached: Dict[str, set] = {}
    record_flags: Dict[tuple, bool] = {}
    listed_ids: Dict[str, list] = {}
    task_listed: set = set()  # backends whose listing carries the plugin's flags
    for item in [*(listed or []), *(usable or [])]:
        if not isinstance(item, dict):
            continue
        meta = item.get("raw_metadata") if isinstance(item.get("raw_metadata"), dict) else item.get("metadata")
        cached = meta.get("cached_models") if isinstance(meta, dict) else None
        owner = str(item.get("backend_id") or "").strip().lower()
        if owner and isinstance(cached, list):
            record_cached.setdefault(owner, set()).update(normalize_model_id(m) for m in cached if isinstance(m, str))
        model_id = _music_model_id(item)
        if owner and model_id and model_id not in listed_ids.setdefault(owner, []):
            listed_ids[owner].append(model_id)
        cached_flag = _record_flag(item, "cached")
        if owner and model_id and cached_flag is not None:
            record_flags[(owner, normalize_model_id(model_id))] = cached_flag
        if owner and _record_flag(item, "usable") is not None:
            task_listed.add(owner)
    usable_keys = None
    if usable is not None:
        # A model record names its backend by full id and/or short name (`backend_id`,
        # `provider_id`, `provider`): either spelling joins it to its row.
        usable_keys = {
            (str(item.get(key) or "").strip().lower(), normalize_model_id(_music_model_id(item)))
            for item in usable
            if isinstance(item, dict)
            for key in ("backend_id", "provider_id", "provider")
            if str(item.get(key) or "").strip()
        }
    rows: list[Dict[str, Any]] = []
    for bid in backend_ids:
        if backend_id and bid != backend_id:
            continue
        record = records.get(bid) or {}
        meta = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
        plugin_listed = [m.strip() for m in list(meta.get("models") or []) if isinstance(m, str) and m.strip()]
        if not plugin_listed:
            plugin_listed = list(listed_ids.get(bid.lower()) or [])
        declared: Optional[bool] = None
        remote = record.get("remote") if isinstance(record.get("remote"), bool) else None
        models = plugin_listed
        entry = (declarations or {}).get(bid) or {}
        declared_keys = {normalize_model_id(m) for m in entry.get("models") or [] if isinstance(m, str)}
        if declarations is not None:
            if isinstance(entry.get("remote"), bool):
                remote = entry["remote"]
            declared = bool(entry.get("models"))
            models = list(entry.get("models") or []) if declared else plugin_listed
        if bid.lower() in task_listed:
            # The plugin listed every model of this task: exactly those are rows.
            models = list(listed_ids.get(bid.lower()) or [])
        cached = meta.get("cached_models")
        cached_keys = {normalize_model_id(m) for m in cached if isinstance(m, str)} if isinstance(cached, list) else None
        if cached_keys is None and bid.lower() in record_cached:
            cached_keys = record_cached[bid.lower()]
        provider_id = _music_provider_id(record) or bid.rsplit(":", 1)[-1]
        for model in models:
            key = normalize_model_id(model)
            usable_now = (
                (bid.lower(), key) in usable_keys or (provider_id.lower(), key) in usable_keys
                if usable_keys is not None
                else None
            )
            downloaded: Optional[bool] = None
            if remote is not True and (bid.lower(), key) in record_flags:
                downloaded = record_flags[(bid.lower(), key)]  # the model record's own `cached`
            elif remote is not True and cached_keys is not None:
                downloaded = key in cached_keys
            elif remote is not True and not record and usable_now:
                # No verdict in this round (`list_music_models`, a plugin whose model records do
                # not carry `cached_models`): a local model that can run now has its weights
                # here; for the others this listing does not know.
                downloaded = True
            row: Dict[str, Any] = {
                "backend_id": bid,
                "provider_id": provider_id,
                "model_id": model,
                "remote": remote,
                "downloaded": downloaded,
                "declared": (key in declared_keys) if (declarations is not None and bid.lower() in task_listed) else declared,
                "download": _declared_download(entry, key),
            }
            if usable_now is not None:
                row["usable"] = usable_now
            rows.append(row)
    return rows


def local_list_music_models(
    *,
    task: Optional[str] = None,
    base_url: Optional[str] = None,
    provider_api_key: Optional[str] = None,
    provider: Optional[str] = None,
) -> Dict[str, Any]:
    """The music models that can run now (`models`, `models_by_provider`, `provider_models`:
    unchanged), and every model the backend(s) run, downloaded or not (`declared_models`:
    the `list_music_providers` rows plus `usable`), optionally for one backend.

    `provider` names the backend by full id (`abstractmusic:minimax-music3`) or short name
    (`minimax-music3`). It is resolved by AbstractCore's registry against the REGISTERED
    backends: a name that selects none is an error naming the registered backends
    (`available: false`, `error`, and `error_details` with `failure_kind: "request_refused"`,
    `named_by: "request"`, `named_by_source: "provider"`), never an empty list that reads
    as "no models". `backend_id` is the backend it resolved to.
    """
    task_value = str(task or "").strip() or "text_to_music"
    provider_value = str(provider or "").strip()
    backend_id: Optional[str] = None
    registered: list[Dict[str, Any]] = []
    try:
        registry = _runtime_capability_registry(
            music_base_url=base_url,
            music_api_key=provider_api_key,
        )
        registered = _music_registered_backends(registry)
        if provider_value:
            backend_id = registry.resolve_backend_id("music", provider_value, named_by_source="provider")
        declarations = registry.declared_models("music")
        music = registry.music
        raw = music.list_models(task=task_value, provider=backend_id) if hasattr(music, "list_models") else []
    except Exception as exc:
        return _failed_listing(
            _music_models_payload(task_value, provider_value, backend_id, registered, []),
            source="abstractmusic.local",
            exc=exc,
        )

    payload = _music_models_payload(task_value, provider_value, backend_id, registered, raw)
    # One discovery round, as before: the rows come from the registry's declarations and the
    # records just listed (no second `provider_details` round, which probes remote services).
    payload["declared_models"] = _music_declared_model_rows(
        [],
        registered=registered,
        declarations=declarations,
        usable=payload["models"],
        listed=_music_listed_records(raw, backend_id),
        backend_id=backend_id,
    )
    return _with_status(
        payload,
        source="abstractmusic.local",
        available=bool(payload["models"] or payload["providers"]),
        error=None,
    )


def _music_models_payload(
    task: str, provider: str, backend_id: Optional[str], registered: list[Dict[str, Any]], raw: Any
) -> Dict[str, Any]:
    """The `list_music_models` answer (local and remote): the records of the models that can RUN
    NOW (`_record_usable`), restricted to `backend_id` when the request named a backend, and the
    maps built from them. A model that cannot run yet is in `declared_models` only."""
    models = [item for item in _music_listed_records(raw, backend_id) if _record_usable(item)]
    models_by_provider = _music_models_by_provider(models)
    providers = _dedupe_strings([_music_model_provider(item) for item in models if _music_model_provider(item)])
    return {
        "task": task,
        "provider": provider or None,
        "backend_id": backend_id,
        "registered_backends": registered,
        "models": models,
        "providers": providers,
        "available_providers": providers,
        "models_by_provider": models_by_provider,
        "provider_models": _provider_models_from_mapping(models_by_provider),
        "declared_models": [],
        "error_details": None,
    }


def _music_listed_records(raw: Any, backend_id: Optional[str]) -> list[Dict[str, Any]]:
    """Every model record a `list_models` round returned (usable or not), restricted to
    `backend_id` when one is named."""
    records = [dict(item) for item in list(raw or []) if isinstance(item, dict)]
    if backend_id:
        records = [item for item in records if _music_record_matches_selector(item, backend_id)]
    return records


def _blank_to_none(value: Any) -> Any:
    """A query value that names nothing (None, or a blank string) is None; anything else is
    kept as given, so AbstractCore refuses a non-string by name rather than it being dropped."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    return value.strip() if isinstance(value, str) else value


_SELECTION_NAMES = ("provider", "model", "route_backend", "route_model")


def _selection_names(capability: Any, **names: Any) -> Tuple[str, Dict[str, Any]]:
    cap = str(capability or "").strip()
    if not cap:
        raise ValueError("resolve_capability_selection needs a capability (music, voice, vision ...).")
    values = {key: _blank_to_none(names.get(key)) for key in _SELECTION_NAMES}
    if all(value is None for value in values.values()):
        raise ValueError(
            "resolve_capability_selection resolves names: give `provider` and/or `model` (a request's), "
            "or `route_backend` / `route_model` (a stored output route's)."
        )
    return cap, values


def _selection_payload(capability: str, names: Dict[str, Any], registered: list[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "capability": capability,
        **names,
        "backend_id": None,
        "selected_model": None,
        "declaring_backends": [],
        "registered_backends": registered,
        "error_details": None,
    }


def local_resolve_capability_selection(
    capability: str,
    *,
    provider: Any = None,
    model: Any = None,
    route_backend: Any = None,
    route_model: Any = None,
) -> Dict[str, Any]:
    """What the names given select, as AbstractCore's registry decides it
    (`CapabilityRegistry.select(capability, backend=provider, model=model,
    route_backend=route_backend, route_model=route_model)`). It reads the registered backends
    and their model declarations only: no backend is built, no plugin discovery runs, no
    remote service is probed, no model is loaded.

    - `provider` / `model`: a request's names; `route_backend` / `route_model`: a stored
      `output.<capability>` route's (judged as the route a request inherits: it applies to
      what the request leaves unnamed).
    - `backend_id`: the registered backend the names select; `selected_model`: the model
      it would be handed (its own spelling of a model it declares), None when none is named
      (the backend's own default).
    - `declaring_backends`: the registered backends whose declarations carry `model` (else
      `route_model`); empty when no model is named, or none declares it.
    - `registered_backends`: every registered backend of `capability` (`backend_id`, `name`,
      `priority` ...).
    - Names that select nothing (an unknown backend, a model the named backend does not run,
      a model no single backend declares) are `available: false`, `error` (the registry's
      sentence) and `error_details` (`failure_kind: "request_refused"`, `named_by`:
      `"request"` with `named_by_source` `"provider"` / `"model"`, or `"stored_route"` with
      `"output.<capability> route"`).

    A host preference (`music_backend`) is not consulted: the answer is for the names given.
    At least one name is needed (ValueError).
    """
    cap, names = _selection_names(capability, provider=provider, model=model, route_backend=route_backend, route_model=route_model)
    payload = _selection_payload(cap, names, [])
    try:
        from abstractcore.capabilities.backend_selectors import backends_declaring_model

        # No host preference: this answers for the names given (see above).
        registry = _runtime_capability_registry(host_preferences=False)
        payload["registered_backends"] = _registered_backend_rows(registry.list_backend_infos(cap), cap)
        deciding_model = names["model"] if names["model"] is not None else names["route_model"]
        if isinstance(deciding_model, str):
            declared = registry.declared_models(cap)
            payload["declaring_backends"] = backends_declaring_model(
                deciding_model, {bid: entry.get("models") or [] for bid, entry in declared.items()}
            )
        selection = registry.select(
            cap,
            backend=names["provider"],
            model=names["model"],
            route_backend=names["route_backend"],
            route_model=names["route_model"],
        )
    except Exception as exc:
        return _failed_listing(payload, source="abstractcore.local", exc=exc)
    payload["backend_id"] = selection.backend_id
    payload["selected_model"] = selection.model
    return _with_status(payload, source="abstractcore.local", available=True, error=None)


def _server_declarations(capabilities_payload: Dict[str, Any], capability: str) -> Optional[Dict[str, Dict[str, Any]]]:
    """The model declarations an AbstractCore server reports for `capability` in
    `GET /v1/capabilities` (`declared_models`: `{backend_id: {"models", "remote"}}`), or None
    when it reports none (AbstractCore 2.42.0)."""
    declared = capabilities_payload.get("declared_models") if isinstance(capabilities_payload, dict) else None
    entry = declared.get(capability) if isinstance(declared, dict) else None
    if not isinstance(entry, dict):
        return None
    return {
        str(bid): {
            "models": [m for m in list(d.get("models") or []) if isinstance(m, str)],
            "remote": d.get("remote"),
            "downloads": dict(d.get("downloads")) if isinstance(d.get("downloads"), dict) else {},
        }
        for bid, d in entry.items()
        if isinstance(d, dict)
    }


def remote_selection_answer(capability: str, names: Dict[str, Any], answer: Dict[str, Any], *, server: str) -> Dict[str, Any]:
    """The local answer's shape from the server's `GET /v1/capabilities/{capability}/selection`
    (`answer`, as `_discovery_get` returns it): its fields on success; on failure its sentence
    as `error` and the typed record (`request_refused` when its error body carries the refusal
    contract, with `named_by` / `named_by_source`; else `generation_failed`)."""
    source = "abstractcore.remote"
    registered = _registered_backend_rows(answer.get("registered_backends"), capability)
    payload = _selection_payload(capability, names, registered)
    if answer.get("available") is False:
        from .capability_failures import capability_failure_details

        body = answer.get("upstream_error")
        error = body.get("error") if isinstance(body, dict) else None
        message = str((error or {}).get("message") or answer.get("error") or f"selection failed on {server}")
        if isinstance(error, dict) and error.get("request_refused") is True:
            exc: BaseException = _ServerRefusal(message, named_by=error.get("named_by"), named_by_source=error.get("named_by_source"))
        else:
            exc = RuntimeError(message)
        out = _with_status(payload, source=source, available=False, error=message)
        out["error_details"] = capability_failure_details(exc)
        out["error_details"]["capability"] = capability
        for key in ("status_code", "upstream_error"):
            if key in answer:
                out[key] = answer[key]
        return out
    payload["backend_id"] = answer.get("backend_id")
    payload["selected_model"] = answer.get("selected_model")
    payload["declaring_backends"] = [str(b) for b in list(answer.get("declaring_backends") or [])]
    return _with_status(payload, source=source, available=True, error=None)


class _ServerRefusal(RuntimeError):
    """A server's refusal (its error body's `request_refused: true`), carrying the contract's
    attributes so `capability_failure_details` types it."""

    request_refused = True

    def __init__(self, message: str, *, named_by: Any = None, named_by_source: Any = None) -> None:
        super().__init__(message)
        self.named_by = named_by if isinstance(named_by, str) and named_by.strip() else None
        self.named_by_source = named_by_source if isinstance(named_by_source, str) and named_by_source.strip() else None


def remote_resolve_capability_selection(
    capability: str,
    *,
    provider: Any = None,
    model: Any = None,
    route_backend: Any = None,
    route_model: Any = None,
    capabilities_payload: Dict[str, Any],
    server: str,
) -> Dict[str, Any]:
    """`local_resolve_capability_selection` against an AbstractCore server, from what its
    `GET /v1/capabilities` returns (`capabilities_payload`: the registered backends).

    A backend name (`provider`, else `route_backend`) is resolved by AbstractCore's own rule
    (`resolve_backend_selector`) against the SERVER's registered backends, and one that
    selects none is the same typed refusal. A model (`model`, `route_model`) cannot be
    resolved here: the server reports neither its backends' model declarations nor a
    selection route, so names that include a model (`model` or `route_model`) are answered
    `available: false`, `supported: false` (not a refusal: a request is resolved, or
    refused, on the server).
    """
    from abstractcore.capabilities.backend_selectors import (
        BackendSelectorError,
        registered_backends_sentence,
        resolve_backend_selector,
        selection_refusal,
    )

    cap, names = _selection_names(capability, provider=provider, model=model, route_backend=route_backend, route_model=route_model)
    source = "abstractcore.remote"
    if capabilities_payload.get("available") is False:
        error = RuntimeError(
            f"The AbstractCore server at {server} did not report its registered {cap} backends "
            f"(GET /v1/capabilities): {capabilities_payload.get('error')}"
        )
        out = _failed_listing(_selection_payload(cap, names, []), source=source, exc=error)
        for key in ("status_code", "upstream_error"):
            if key in capabilities_payload:
                out[key] = capabilities_payload[key]
        return out
    registered = _registered_backend_rows(capabilities_payload.get("backends"), cap)
    payload = _selection_payload(cap, names, registered)
    # The level that decides (as `CapabilityRegistry.select`): the request, else the route.
    if names["provider"] is not None or names["model"] is not None:
        selector, named_by, named_source = names["provider"], "request", "provider"
    else:
        selector, named_by, named_source = names["route_backend"], "stored_route", f"output.{cap} route"
    model_name = next((names[key] for key in ("model", "route_model") if names[key] is not None), None)
    if model_name is not None:
        out = _failed_listing(
            payload,
            source=source,
            exc=RuntimeError(
                f"The AbstractCore server at {server} does not report which models its {cap} backends declare "
                f"(no selection route), so the model {model_name!r} cannot be resolved here; "
                "a request naming it is resolved, or refused, by the server."
            ),
        )
        out["supported"] = False
        return out
    try:
        if not registered:
            # As locally: nothing registered at all is "not installed", not a refusal.
            raise RuntimeError(
                f"No {cap} backends are registered on the AbstractCore server at {server} "
                f"(asked for {selector!r}). {registered_backends_sentence(cap, [])}"
            )
        try:
            backend_id = resolve_backend_selector(
                cap, selector, [row["backend_id"] for row in registered], named_by=named_by, named_by_source=named_source
            )
        except BackendSelectorError as e:
            # The registry's own sentences (`CapabilityRegistry.resolve_backend_id`).
            if named_by == "stored_route":
                lead = (
                    f"The configured output route for {cap} names backend {selector!r}, which selects no registered "
                    "backend, and no other backend is used in its place. Fix the route, or name the backend in the request."
                )
            else:
                lead = f"Unknown {cap} backend selector: {selector!r} (named by {named_source})."
            raise selection_refusal(
                cap,
                f"{lead} {e}",
                named_by=named_by,
                named_by_source=named_source,
                cause=e,
                details={"provider": selector, "registered_backends": list(e.registered), "candidates": list(e.candidates)},
            ) from e
    except Exception as exc:
        return _failed_listing(payload, source=source, exc=exc)
    payload["backend_id"] = backend_id
    return _with_status(payload, source=source, available=True, error=None)


def local_list_vision_provider_models(
    *,
    task: Optional[str] = None,
    base_url: Optional[str] = None,
    provider_api_key: Optional[str] = None,
    provider: Optional[str] = None,
    providers_only: bool = False,
) -> Dict[str, Any]:
    task_value = str(task or "").strip() or None
    if task_value and task_value not in _VISION_TASKS:
        return _filter_vision_provider_models_response(
            _with_status(
                {
                    "models": [],
                    "providers": [],
                    "available_providers": [],
                    "models_by_provider": {},
                    "provider_models": [],
                    "task": task_value,
                },
                source="abstractvision.local",
                available=False,
                error=_VISION_TASKS_MESSAGE,
            ),
            provider=provider,
            providers_only=providers_only,
        )

    catalog_error: Optional[str] = None
    availability: Dict[str, Any] = {}
    items: list[Dict[str, Any]] = []
    backend_id: Optional[str] = None
    try:
        vision = _runtime_capability_registry(
            vision_base_url=base_url,
            vision_api_key=provider_api_key,
        ).vision
        backend_id = getattr(vision, "backend_id", None)
        if hasattr(vision, "available_providers"):
            raw_availability = vision.available_providers(task=task_value)
            if isinstance(raw_availability, dict):
                availability = dict(raw_availability)
        if not providers_only:
            items = [dict(item) for item in list(vision.list_provider_models(task=task_value) or []) if isinstance(item, dict)]
    except Exception as exc:
        catalog_error = str(exc)

    models_by_provider = _vision_models_by_provider(items)
    providers = _dedupe_strings(
        [str(item) for item in list(availability.get("providers") or []) if isinstance(item, str)]
        + list(models_by_provider.keys())
    )
    available_providers = _dedupe_strings(
        [str(item) for item in list(availability.get("available_providers") or []) if isinstance(item, str)]
    ) or list(providers)
    payload = _with_status(
        {
            "models": items,
            "task": task_value,
            "providers": providers or available_providers,
            "available_providers": available_providers or providers,
            "models_by_provider": models_by_provider,
            "provider_models": _provider_models_from_mapping(models_by_provider),
            "details": availability.get("details") if isinstance(availability.get("details"), dict) else {},
            "backend_id": backend_id,
        },
        source="abstractvision.local",
        available=bool(items or providers or available_providers),
        error=catalog_error,
    )
    if not items:
        cached = local_list_cached_vision_models(task=task_value)
        if isinstance(cached, dict) and cached.get("models"):
            payload = _merge_vision_provider_model_responses(
                payload,
                _provider_models_from_cached_vision_response(cached, task=task_value),
                task=task_value,
            )
    return _filter_vision_provider_models_response(payload, provider=provider, providers_only=providers_only)


def local_list_cached_vision_models(
    *,
    task: Optional[str] = None,
    provider: Optional[str] = None,
) -> Dict[str, Any]:
    task_value = str(task or "").strip() or None
    if task_value and task_value not in _VISION_TASKS:
        return _with_status(
            {"models": [], "task": task_value},
            source="abstractvision.local_cache",
            available=False,
            error=_VISION_TASKS_MESSAGE,
        )
    try:
        from abstractcore.capabilities.vision_catalog import get_local_vision_cache_catalog

        raw = get_local_vision_cache_catalog()
    except Exception as exc:
        return _with_status(
            {"models": [], "task": task_value},
            source="abstractvision.local_cache",
            available=False,
            error=str(exc),
        )

    out = dict(raw) if isinstance(raw, dict) else {}
    models = [dict(item) for item in list(out.get("models") or []) if isinstance(item, dict)]
    if task_value:
        models = [
            item
            for item in models
            if not isinstance(item.get("tasks"), list)
            or task_value in [str(task_item) for task_item in item.get("tasks") or []]
        ]
    provider_value = str(provider or "").strip().lower()
    if provider_value:
        models = [
            item
            for item in models
            if str(item.get("provider") or "").strip().lower() == provider_value
        ]
    out["models"] = models
    out["task"] = task_value
    error_text = out.get("error")
    return _with_status(
        out,
        source="abstractvision.local_cache",
        available=bool(models),
        error=str(error_text).strip() or None if error_text is not None else None,
    )


def local_list_vision_adapters(
    *,
    model: Optional[str] = None,
    task: Optional[str] = None,
    base_url: Optional[str] = None,
    provider_api_key: Optional[str] = None,
    provider: Optional[str] = None,
) -> Dict[str, Any]:
    task_value = str(task or "").strip() or None
    if task_value and task_value not in _VISION_ADAPTER_TASKS:
        return _with_status(
            {
                "model": str(model or "").strip() or None,
                "task": task_value,
                "provider": str(provider or "").strip() or None,
                "adapters": [],
                "count": 0,
            },
            source="abstractvision.local",
            available=False,
            error=_VISION_ADAPTER_TASKS_MESSAGE,
        )

    provider_value = str(provider or "").strip() or None
    model_value = str(model or "").strip() or None
    adapters: list[Dict[str, Any]] = []
    backend_id: Optional[str] = None
    catalog_error: Optional[str] = None
    try:
        vision = _runtime_capability_registry(
            vision_base_url=base_url,
            vision_api_key=provider_api_key,
        ).vision
        backend_id = getattr(vision, "backend_id", None)
        raw = list(
            vision.list_provider_adapters(
                model=model_value,
                task=task_value,
                provider=provider_value,
            )
            or []
        )
        for item in raw:
            if isinstance(item, dict):
                adapters.append(dict(item))
    except Exception as exc:
        catalog_error = str(exc)

    if provider_value:
        provider_lc = provider_value.lower()
        adapters = [
            item
            for item in adapters
            if str(item.get("provider") or item.get("raw", {}).get("provider") or "").strip().lower() == provider_lc
        ]

    return _with_status(
        {
            "backend_id": backend_id,
            "model": model_value,
            "task": task_value,
            "provider": provider_value,
            "adapters": adapters,
            "count": len(adapters),
        },
        source="abstractvision.local",
        available=bool(adapters),
        error=catalog_error,
    )


__all__ = [
    "local_get_model_capabilities",
    "local_list_embedding_models",
    "local_list_music_models",
    "local_list_music_providers",
    "local_get_voice_catalog",
    "local_list_cached_vision_models",
    "local_list_providers",
    "local_list_provider_models",
    "local_list_stt_models",
    "local_list_tts_models",
    "local_list_vision_adapters",
    "local_list_vision_provider_models",
]
