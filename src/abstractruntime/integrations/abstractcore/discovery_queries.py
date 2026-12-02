"""Shared snapshot discovery helpers for AbstractCore-backed runtimes.

These helpers keep host-facing discovery/catalog logic inside Runtime instead of
duplicating Core integration code in hosts like Gateway.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Any, Dict, Optional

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


def _music_selector_text(value: Any) -> str:
    """AbstractCore's spelling rule for a backend selector (case and `_`/`-` ignored)."""
    return str(value or "").strip().lower().replace("_", "-") if isinstance(value, str) else ""


def _music_record_matches_selector(item: Any, selector: Any) -> bool:
    """True when a provider/model record belongs to the backend `selector` names.

    `selector` is a full backend id (`abstractmusic:minimax-music3`) or its short name
    (`minimax-music3`); a record names its backend by `backend_id` and/or a short
    `provider_id`. Both spellings select the same records, whichever the record carries.
    No list of backend names is involved: the record and the selector decide.
    """
    wanted = _music_selector_text(selector)
    if not wanted or not isinstance(item, dict):
        return False
    names = {
        _music_selector_text(item.get(key))
        for key in ("provider", "provider_id", "owned_by", "backend", "backend_id")
    } - {""}
    if wanted in names:
        return True
    full_ids = {name for name in names if ":" in name}
    if ":" in wanted:
        # A full id selects a record that carries only the short name of that id.
        return not full_ids and wanted.rsplit(":", 1)[-1] in names
    return any(name.rsplit(":", 1)[-1] == wanted for name in full_ids)


def _music_registered_backends(registry: Any) -> list[Dict[str, Any]]:
    """Every music backend the AbstractCore registry holds (no backend is instantiated).

    This is what makes a backend a plugin adds visible to a host with no change here:
    the registry is the list. Each row: `backend_id`, `name` (the short name a request may
    use as `provider`), `priority`, and the plugin's description/hints when it gave them.
    """
    rows: list[Dict[str, Any]] = []
    for info in registry.list_backend_infos("music"):
        row = dict(info.to_dict())
        backend_id = str(row.get("backend_id") or "").strip()
        if not backend_id:
            continue
        row["name"] = backend_id.rsplit(":", 1)[-1]
        rows.append(row)
    return rows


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
) -> Any:
    from abstractcore.capabilities import CapabilityRegistry

    preferred_backends: Dict[str, str] = {}
    # No music preference from the environment: discovery lists every music backend the
    # registry holds, and a request names its backend itself (`provider`). Voice, audio and
    # vision still read `ABSTRACTCORE_<CAPABILITY>_BACKEND` here (same defect, not music's lane).
    for capability in ("voice", "audio", "vision"):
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

    - `providers` / `available_providers`: the provider ids usable on this machine now
      (AbstractCore `music.available_providers`).
    - `provider_details`: EVERY provider record, usable or not (AbstractCore
      `music.provider_details`, which asks every registered backend group): the plugin's
      record as given -- `usable`, `metadata.models` (every model the provider declares,
      downloaded or not), `metadata.cached_models` (those on this machine), `metadata.reason`.
    - `declared_models`: the same models flattened, one row each: `backend_id`,
      `provider_id`, `model_id`, `remote`, `downloaded` (True / False for a local model
      when the record lists `cached_models`; None for a remote service or when unknown).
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
        music = registry.music
        usable = [dict(item) for item in list(music.available_providers(task=task_value) or []) if isinstance(item, dict)]
        details = [dict(item) for item in list(music.provider_details(task=task_value) or []) if isinstance(item, dict)]
    except Exception as exc:
        return _with_status(
            {
                "task": task_value,
                "providers": [],
                "available_providers": [],
                "provider_details": [],
                "declared_models": [],
                "registered_backends": registered,
            },
            source="abstractmusic.local",
            available=False,
            error=str(exc),
        )

    providers = _dedupe_strings([_music_provider_id(item) for item in usable if _music_provider_id(item)])
    return _with_status(
        {
            "task": task_value,
            "providers": providers,
            "available_providers": providers,
            "provider_details": details,
            "declared_models": _music_declared_models(details),
            "registered_backends": registered,
        },
        source="abstractmusic.local",
        available=bool(providers or details),
        error=None,
    )


def _music_declared_models(details: list[Dict[str, Any]]) -> list[Dict[str, Any]]:
    """One row per model a provider record declares (`metadata.models`), with whether its
    weights are on this machine (`metadata.cached_models`, the plugin's own judgement)."""
    rows: list[Dict[str, Any]] = []
    for record in details:
        meta = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
        remote = record.get("remote") if isinstance(record.get("remote"), bool) else None
        cached = meta.get("cached_models")
        cached_set = {str(m) for m in cached} if isinstance(cached, list) else None
        for model in list(meta.get("models") or []):
            if not (isinstance(model, str) and model.strip()):
                continue
            downloaded: Optional[bool] = None
            if remote is not True and cached_set is not None:
                downloaded = model in cached_set
            rows.append(
                {
                    "backend_id": record.get("backend_id"),
                    "provider_id": _music_provider_id(record) or None,
                    "model_id": model,
                    "remote": remote,
                    "downloaded": downloaded,
                }
            )
    return rows


def local_list_music_models(
    *,
    task: Optional[str] = None,
    base_url: Optional[str] = None,
    provider_api_key: Optional[str] = None,
    provider: Optional[str] = None,
) -> Dict[str, Any]:
    """The music models that can run now, optionally for one backend.

    `provider` names the backend by full id (`abstractmusic:minimax-music3`) or short name
    (`minimax-music3`). It is resolved by AbstractCore's registry against the REGISTERED
    backends: a name that selects none is an error naming the registered backends
    (`available: false`, `error`), never an empty list that reads as "no models".
    `backend_id` is the backend it resolved to.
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
            backend_id = registry.resolve_backend_id("music", provider_value)
        music = registry.music
        raw = music.list_models(task=task_value, provider=backend_id) if hasattr(music, "list_models") else []
    except Exception as exc:
        return _with_status(
            {
                "task": task_value,
                "provider": provider_value or None,
                "backend_id": backend_id,
                "models": [],
                "providers": [],
                "available_providers": [],
                "models_by_provider": {},
                "provider_models": [],
                "registered_backends": registered,
            },
            source="abstractmusic.local",
            available=False,
            error=str(exc),
        )

    models = [dict(item) for item in list(raw or []) if isinstance(item, dict)]
    if backend_id:
        models = [item for item in models if _music_record_matches_selector(item, backend_id)]
    models_by_provider = _music_models_by_provider(models)
    providers = _dedupe_strings(
        [_music_model_provider(item) for item in models if _music_model_provider(item)]
    )
    return _with_status(
        {
            "task": task_value,
            "provider": provider_value or None,
            "backend_id": backend_id,
            "registered_backends": registered,
            "models": models,
            "providers": providers,
            "available_providers": providers,
            "models_by_provider": models_by_provider,
            "provider_models": _provider_models_from_mapping(models_by_provider),
        },
        source="abstractmusic.local",
        available=bool(models or providers),
        error=None,
    )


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
