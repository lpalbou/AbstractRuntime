"""The runtime against the REAL AbstractMusic plugin, every backend's `generate_audio`
replaced by a recorder: no weights load, no network, no GPU.

Skipped when AbstractMusic is not importable. What is pinned: the runtime lists the
backends AbstractMusic registers (MiniMax-Music3 included) with no list of its own, a
request reaches the backend it names by full id or short name with its lyrics, duration,
seed and MiniMax-specific options unchanged, and a name that selects nothing fails the run.
"""

from __future__ import annotations

from typing import Any, Dict, List

import pytest

pytest.importorskip("abstractmusic")

from abstractmusic.types import GeneratedAsset  # noqa: E402

from abstractruntime import Runtime, RunStatus, StepPlan, WorkflowSpec  # noqa: E402
from abstractruntime.integrations.abstractcore import discovery_queries, get_abstractcore_run_facade  # noqa: E402
from abstractruntime.integrations.abstractcore.effect_handlers import build_effect_handlers  # noqa: E402
from abstractruntime.integrations.abstractcore.llm_client import MultiLocalAbstractCoreLLMClient  # noqa: E402
from abstractruntime.storage.artifacts import InMemoryArtifactStore  # noqa: E402
from abstractruntime.storage.in_memory import InMemoryLedgerStore, InMemoryRunStore  # noqa: E402

pytestmark = pytest.mark.integration

ABSTRACTMUSIC_BACKENDS = {
    "abstractmusic:acestep",
    "abstractmusic:minimax-music3",
    "abstractmusic:stable-audio-3",
    "abstractmusic:stable-audio",
    "abstractmusic:diffusers",
    "abstractmusic:elevenlabs-music",
    "abstractmusic:acemusic",
}
WAV = b"RIFF\x24\x00\x00\x00WAVEfmt "


@pytest.fixture
def recorded(monkeypatch, tmp_path) -> Dict[str, Any]:
    """Every AbstractMusic backend class records its request instead of generating."""
    import importlib

    import abstractcore
    from abstractcore.core import factory

    calls: List[Dict[str, Any]] = []

    def recorder(self: Any, request: Any) -> GeneratedAsset:
        caps = self.get_capabilities()
        calls.append(
            {
                "backend_class": type(self).__name__,
                "model_id": getattr(caps, "model_id", None),
                "prompt": request.prompt,
                "lyrics": request.lyrics,
                "duration_s": request.duration_s,
                "seed": request.seed,
                "extra": dict(request.extra or {}),
            }
        )
        return GeneratedAsset(
            data=WAV,
            mime_type="audio/wav",
            metadata={
                "backend": getattr(self, "backend_id", type(self).__name__),
                "model_id": getattr(caps, "model_id", None),
                "model_id_source": getattr(getattr(self, "_config", None), "model_id_source", None),
                "runtime": "recorder",
            },
        )

    for module_name in (
        "acemusic",
        "acestep",
        "diffusers_audio",
        "elevenlabs_music",
        "minimax_music3",
        "musicgen",
        "stable_audio",
        "stable_audio_3",
    ):
        module = importlib.import_module(f"abstractmusic.backends.{module_name}")
        for value in vars(module).values():
            if isinstance(value, type) and value.__module__ == module.__name__ and callable(getattr(value, "generate_audio", None)):
                monkeypatch.setattr(value, "generate_audio", recorder)

    def no_text_model(provider: Any, model: Any = None, **_kw: Any) -> Any:
        raise ImportError("a music request never builds a text model")

    monkeypatch.setattr(abstractcore, "create_llm", no_text_model)
    monkeypatch.setattr(factory, "create_llm", no_text_model)

    store = InMemoryArtifactStore()
    client = MultiLocalAbstractCoreLLMClient(
        provider="mlx", model="text-model", artifact_store=store, core_config_file=str(tmp_path / "abstractcore.json")
    )
    from abstractruntime.core.policy import RetryPolicy

    rt = Runtime(
        run_store=InMemoryRunStore(),
        ledger_store=InMemoryLedgerStore(),
        artifact_store=store,
        effect_handlers=build_effect_handlers(llm=client, artifact_store=store),
        effect_policy=RetryPolicy(llm_max_attempts=3, backoff_base=0.0, backoff_max=0.0),
    )
    parent = WorkflowSpec("wf_parent", "done", {"done": lambda run, ctx: StepPlan(node_id="done", complete_output={"ok": True})})
    rid = rt.start(workflow=parent, vars={})
    rt.tick(workflow=parent, run_id=rid)
    return {"calls": calls, "store": store, "facade": get_abstractcore_run_facade(rt), "rid": rid, "rt": rt}


def _song(recorded: Dict[str, Any], output: Dict[str, Any]) -> Any:
    # `planning: False`: the capability host has no text model for AbstractMusic's planner.
    return recorded["facade"].generate_music(recorded["rid"], prompt="an upbeat pop song", output={"planning": False, **output})


def test_discovery_lists_every_backend_abstractmusic_registers(recorded) -> None:
    payload = discovery_queries.local_list_music_providers()

    assert payload["error"] is None
    rows = {row["backend_id"]: row["name"] for row in payload["registered_backends"]}
    assert ABSTRACTMUSIC_BACKENDS <= set(rows)
    assert rows["abstractmusic:minimax-music3"] == "minimax-music3"


def test_discovery_lists_every_model_minimax_declares_with_whether_it_is_here(recorded) -> None:
    payload = discovery_queries.local_list_music_providers()

    assert payload["error"] is None
    minimax = [row for row in payload["declared_models"] if row["backend_id"] == "abstractmusic:minimax-music3"]
    assert {row["model_id"] for row in minimax} == {
        "AbstractFramework/minimax-music3-8bit",
        "AbstractFramework/minimax-music3-4bit",
        "MiniMaxAI/MiniMax-Music3",
    }
    # Each says whether its weights are on this machine (which ones are depends on the machine).
    assert all(isinstance(row["downloaded"], bool) for row in minimax)
    record = next(r for r in payload["provider_details"] if r.get("backend_id") == "abstractmusic:minimax-music3")
    assert sorted(r["model_id"] for r in minimax if r["downloaded"]) == sorted(record["metadata"]["cached_models"])


def test_discovery_of_minimax_models_by_full_id_equals_by_short_name(recorded) -> None:
    full = discovery_queries.local_list_music_models(provider="abstractmusic:minimax-music3")
    short = discovery_queries.local_list_music_models(provider="minimax-music3")

    assert full["error"] is None and short["error"] is None
    assert full["backend_id"] == short["backend_id"] == "abstractmusic:minimax-music3"
    assert full["models_by_provider"] == short["models_by_provider"]
    # Only MiniMax-Music3 models (which ones are listed depends on the weights cached here).
    assert set(full["models_by_provider"]) <= {"minimax-music3"}


@pytest.mark.parametrize("selector", ["abstractmusic:minimax-music3", "minimax-music3"])
def test_a_song_with_lyrics_reaches_minimax_with_its_fields_unchanged(recorded, selector) -> None:
    child = _song(
        recorded,
        {
            "provider": selector,
            "lyrics": "[verse]\nhello world\n[chorus]\nla la la",
            "duration_s": 10,
            "seed": 1234,
            "memory_mode": "resident",
            "fade_out_s": 1.5,
            "allow_early_end": True,
        },
    )

    assert child.status == RunStatus.COMPLETED, child.error
    (call,) = recorded["calls"]
    assert call["backend_class"] == "MiniMaxMusic3Backend"
    assert call["lyrics"] == "[verse]\nhello world\n[chorus]\nla la la"
    assert call["duration_s"] == 10.0 and call["seed"] == 1234
    assert call["extra"]["fade_out_s"] == 1.5 and call["extra"]["allow_early_end"] is True
    assert call["extra"]["memory_mode"] == "resident"
    item = child.output["result"]["outputs"]["music"][0]
    assert item["backend_id"] == "abstractmusic:minimax-music3"
    assert item["content_type"] == "audio/wav"
    assert recorded["store"].load(item["artifact_id"]).content == WAV


@pytest.mark.parametrize("model", ["AbstractFramework/minimax-music3-4bit", "MiniMaxAI/MiniMax-Music3"])
def test_a_named_minimax_model_is_the_one_the_backend_runs(recorded, model) -> None:
    child = _song(recorded, {"provider": "minimax-music3", "model": model, "lyrics": "[verse]\nla", "duration_s": 10})

    assert child.status == RunStatus.COMPLETED, child.error
    (call,) = recorded["calls"]
    assert call["backend_class"] == "MiniMaxMusic3Backend" and call["model_id"] == model


def test_a_minimax_model_named_without_a_backend_reaches_minimax(recorded) -> None:
    child = _song(recorded, {"model": "AbstractFramework/minimax-music3-8bit", "lyrics": "[verse]\nla", "duration_s": 10})

    assert child.status == RunStatus.COMPLETED, child.error
    (call,) = recorded["calls"]
    assert call["backend_class"] == "MiniMaxMusic3Backend"
    assert call["model_id"] == "AbstractFramework/minimax-music3-8bit"


def test_another_backend_is_reached_by_its_short_name(recorded) -> None:
    child = _song(recorded, {"provider": "stable-audio-3", "duration_s": 5})

    assert child.status == RunStatus.COMPLETED, child.error
    assert [c["backend_class"] for c in recorded["calls"]] == ["StableAudio3Backend"]


def test_a_minimax_model_sent_to_another_backend_fails_the_run(recorded) -> None:
    child = _song(recorded, {"provider": "stable-audio-3", "model": "AbstractFramework/minimax-music3-8bit", "duration_s": 5})

    assert child.status == RunStatus.FAILED
    assert "minimax-music3" in child.error
    assert recorded["calls"] == []


def test_an_unknown_backend_fails_the_run_naming_the_registered_ones(recorded) -> None:
    child = _song(recorded, {"provider": "minimax"})

    assert child.status == RunStatus.FAILED
    assert "'minimax'" in child.error and "abstractmusic:minimax-music3" in child.error
    assert recorded["calls"] == []


def test_the_model_minimax_ran_is_kept_with_the_stored_artifact(recorded) -> None:
    child = _song(recorded, {"provider": "minimax-music3", "lyrics": "[verse]\nla", "duration_s": 10})

    assert child.status == RunStatus.COMPLETED, child.error
    item = child.output["result"]["outputs"]["music"][0]
    stored = recorded["store"].get_metadata(item["artifact_id"]).metadata
    assert stored["capability_metadata"]["model_id"] == recorded["calls"][0]["model_id"]
    assert stored["capability_metadata"]["model_id_source"]
    assert stored["capability_metadata"]["runtime"] == "recorder"
    assert stored["producer"]["model"] == item["model"] == recorded["calls"][0]["model_id"]


def test_a_request_abstractmusic_refuses_is_typed_and_not_retried(recorded) -> None:
    # ACE-Step's models make at least 10 s: AbstractMusic refuses 5 s before anything runs.
    child = _song(recorded, {"provider": "acestep", "duration_s": 5})

    assert child.status == RunStatus.FAILED
    details = child.error_details
    assert details["failure_kind"] == "request_refused"
    assert details["exception"] == "abstractmusic.errors.MusicRequestError"
    assert details["named_by"] == "request" and details["message"] == child.error
    assert not child.error.startswith("Effect failed after")
    attempts = [
        rec for rec in recorded["rt"].ledger_store.list(child.run_id)
        if (rec.get("effect") or {}).get("type") == "llm_call" and rec.get("status") == "failed"
    ]
    assert len(attempts) == 1 and recorded["calls"] == []


def test_a_minimax_model_sent_to_another_backend_is_a_typed_refusal(recorded) -> None:
    child = _song(recorded, {"provider": "stable-audio-3", "model": "AbstractFramework/minimax-music3-8bit", "duration_s": 5})

    assert child.status == RunStatus.FAILED
    assert child.error_details["failure_kind"] == "request_refused"
    assert child.error_details["named_by"] == "request"
