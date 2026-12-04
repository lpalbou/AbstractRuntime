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
    return {"calls": calls, "store": store, "facade": get_abstractcore_run_facade(rt), "rid": rid, "rt": rt, "client": client}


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
    # The artifact's tags name what produced it, never the capability host's `media-only`.
    tags = recorded["store"].get_metadata(item["artifact_id"]).tags
    assert tags["model"] == recorded["calls"][0]["model_id"] and tags["backend"] == "abstractmusic:minimax-music3"
    assert "media-only" not in {tags.get("model"), tags.get("provider")}


def test_a_request_abstractmusic_refuses_is_typed_and_not_retried(recorded) -> None:
    # ACE-Step's models make at least 10 s: AbstractMusic refuses 5 s before anything runs.
    child = _song(recorded, {"provider": "acestep", "duration_s": 5})

    assert child.status == RunStatus.FAILED
    details = child.error_details
    assert details["failure_kind"] == "request_refused"
    assert details["exception"] == "abstractmusic.errors.MusicRequestError"
    assert details["message"] == child.error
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


# --------------------------------------------- what a name selects, and a listing's typed failure


def test_selection_of_a_minimax_model_names_minimax_and_the_model_it_runs(recorded) -> None:
    payload = discovery_queries.local_resolve_capability_selection("music", model="abstractframework/MINIMAX-music3-8bit")

    assert payload["available"] is True, payload["error"]
    assert payload["backend_id"] == "abstractmusic:minimax-music3"
    assert payload["selected_model"] == "AbstractFramework/minimax-music3-8bit"
    assert payload["declaring_backends"] == ["abstractmusic:minimax-music3"]
    assert recorded["calls"] == []  # nothing generated, no weights loaded


@pytest.mark.parametrize(
    "provider, model, source",
    [("minimax", None, "provider"), ("stable-audio-3", "AbstractFramework/minimax-music3-8bit", "model")],
)
def test_selection_abstractmusic_does_not_register_is_a_typed_refusal(recorded, provider, model, source) -> None:
    payload = discovery_queries.local_resolve_capability_selection("music", provider=provider, model=model)

    assert payload["available"] is False
    assert payload["error_details"]["failure_kind"] == "request_refused"
    assert payload["error_details"]["named_by_source"] == source
    assert "abstractmusic:minimax-music3" in payload["error"]


def test_a_listing_naming_a_backend_abstractmusic_does_not_register_is_typed(recorded) -> None:
    payload = discovery_queries.local_list_music_models(provider="minimax")

    assert payload["error_details"]["failure_kind"] == "request_refused"
    assert payload["error_details"]["named_by_source"] == "provider"
    assert "abstractmusic:minimax-music3" in payload["error"]


# --------------------------------------------- the VisualFlow node, field by field, to MiniMax-Music3


def test_every_generate_music_node_field_reaches_minimax_unchanged(recorded) -> None:
    from abstractruntime.visualflow_compiler import compile_visualflow

    lyrics = "[intro]\n(instrumental)\n\n[verse]\nCity lights, I'm walking home\n  under the rain,\n\n[chorus]\nLa la la — ça va"
    flow = compile_visualflow(
        {
            "id": "vf_minimax",
            "name": "vf_minimax",
            "entryNode": "music",
            "nodes": [
                {
                    "id": "music",
                    "type": "generate_music",
                    "data": {
                        "nodeType": "generate_music",
                        "effectConfig": {
                            "prompt": "an upbeat pop song",
                            "music_provider": "minimax-music3",
                            "music_model": "AbstractFramework/minimax-music3-8bit",
                            "lyrics": lyrics,
                            "duration_s": 360,
                            "seed": 4242,
                            "instrumental": False,
                            "bpm": 92,
                            "keyscale": "C major",
                            "timesignature": "4/4",
                            "vocal_language": "en",
                            "planning": False,
                            "allow_early_end": True,
                            "fade_out_s": 2.5,
                            "structure_fill": False,
                            "silence_after_song_end": False,
                            # A backend's own option with no input of its own goes in `extra`.
                            "extra": {"memory_mode": "resident"},
                        },
                    },
                }
            ],
            "edges": [],
        }
    )
    rt = recorded["rt"]
    rid = rt.start(workflow=flow, vars={})
    state = rt.tick(workflow=flow, run_id=rid)

    assert state.status == RunStatus.COMPLETED, state.error
    (call,) = recorded["calls"]
    assert call["backend_class"] == "MiniMaxMusic3Backend"
    assert call["model_id"] == "AbstractFramework/minimax-music3-8bit"
    assert call["lyrics"] == lyrics and call["duration_s"] == 360 and call["seed"] == 4242
    extra = call["extra"]
    assert extra["bpm"] == 92 and extra["keyscale"] == "C major" and extra["timesignature"] == "4/4"
    assert "instrumental" not in extra  # false is AbstractMusic's default: its MusicManager reads it
    assert extra["allow_early_end"] is True and extra["fade_out_s"] == 2.5
    assert extra["structure_fill"] is False and extra["silence_after_song_end"] is False
    assert extra["memory_mode"] == "resident"
    # The stored song records what was asked (the request's fields) and what ran.
    (artifact,) = [m for m in recorded["store"].list_all() if (m.tags or {}).get("modality") == "music"]
    stored = artifact.metadata
    assert artifact.content_type == "audio/wav"
    assert stored["producer"]["backend"] == "abstractmusic:minimax-music3"
    assert stored["capability_metadata"]["model_id"] == "AbstractFramework/minimax-music3-8bit"
    params = stored["generation"]["params"]
    for key, value in (("lyrics", lyrics), ("duration_s", 360), ("seed", 4242), ("bpm", 92), ("keyscale", "C major"),
                       ("timesignature", "4/4"), ("vocal_language", "en"), ("allow_early_end", True), ("fade_out_s", 2.5)):
        assert params[key] == value, key


def test_an_instrumental_request_reaches_minimax_as_one(recorded) -> None:
    child = _song(recorded, {"provider": "minimax-music3", "instrumental": True, "duration_s": 30})

    assert child.status == RunStatus.COMPLETED, child.error
    (call,) = recorded["calls"]
    assert call["backend_class"] == "MiniMaxMusic3Backend" and call["extra"]["instrumental"] is True


def test_an_mp3_song_is_stored_as_mp3(recorded, monkeypatch) -> None:
    """ElevenLabs Music writes MP3 only: the stored type is the one the backend reports, never a
    WAV default (no format is named by the request)."""
    from abstractmusic.backends import elevenlabs_music

    mp3 = b"ID3\\x04\\x00\\x00\\x00\\x00\\x00\\x00" + b"\\xff\\xfb" * 8

    def mp3_recorder(self: Any, request: Any) -> GeneratedAsset:
        recorded["calls"].append({"backend_class": type(self).__name__})
        return GeneratedAsset(data=mp3, mime_type="audio/mpeg", metadata={"format": "mp3", "runtime": "recorder"})

    for value in vars(elevenlabs_music).values():
        if isinstance(value, type) and value.__module__ == elevenlabs_music.__name__ and callable(getattr(value, "generate_audio", None)):
            monkeypatch.setattr(value, "generate_audio", mp3_recorder)
    monkeypatch.setenv("ELEVENLABS_API_KEY", "test-key-never-sent")

    child = _song(recorded, {"provider": "elevenlabs-music", "duration_s": 10})

    assert child.status == RunStatus.COMPLETED, child.error
    assert [c["backend_class"] for c in recorded["calls"]] == ["ElevenLabsMusicBackend"]
    item = child.output["result"]["outputs"]["music"][0]
    assert item["content_type"] == "audio/mpeg"
    artifact = recorded["store"].load(item["artifact_id"])
    assert artifact.content == mp3 and artifact.metadata.content_type == "audio/mpeg"


# --------------------------------------------- every declared model, and selection without probes


def _hermetic_minimax_cache(monkeypatch: Any, tmp_path: Any, present: List[str]) -> None:
    """A Hugging Face cache of its own (never this machine's): a complete MiniMax-Music3 snapshot
    (every component folder with its config and weights, the tokenizer, by the loader's own
    rule) for each id in `present`, nothing for the others; the model runtime counts as
    installed. The test then means the same on any machine."""
    from abstractmusic.integrations import abstractcore_plugin
    from abstractmusic.runtimes.minimax_music3 import weights

    cache = tmp_path / "hf-cache"
    for model_id in present:
        repo = cache / ("models--" + model_id.replace("/", "--"))
        snapshot = repo / "snapshots" / "0000000000000000000000000000000000000000"
        for component, (_index, single) in weights._WEIGHT_CANDIDATES.items():
            (snapshot / component).mkdir(parents=True, exist_ok=True)
            (snapshot / component / "config.json").write_text("{}")
            (snapshot / component / single).write_bytes(b"\0" * 16)
        (snapshot / "tokenizer").mkdir(parents=True, exist_ok=True)
        (snapshot / "tokenizer" / "tokenizer.json").write_text("{}")
        (repo / "refs").mkdir(parents=True, exist_ok=True)
        (repo / "refs" / "main").write_text(snapshot.name)
        assert weights.missing_components(snapshot) == []  # complete by the loader's rule
    cache.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HF_HUB_CACHE", str(cache))  # test-only: the plugin reads the cache root this way
    monkeypatch.setattr(abstractcore_plugin, "_runtime_installed", lambda extra: True)


@pytest.mark.parametrize("present", [["AbstractFramework/minimax-music3-8bit"], []], ids=["8bit-present", "empty-cache"])
def test_every_declared_minimax_model_is_listed_with_whether_it_is_here_and_can_run(recorded, monkeypatch, tmp_path, present) -> None:
    import abstractmusic

    if tuple(int(p) for p in abstractmusic.__version__.split(".")[:2]) < (0, 3):
        pytest.skip("AbstractMusic before 0.3.0 lists only the models that can run (no per-model state)")
    _hermetic_minimax_cache(monkeypatch, tmp_path, present)
    payload = discovery_queries.local_list_music_models(provider="minimax-music3")

    assert payload["error"] is None
    rows = {r["model_id"]: r for r in payload["declared_models"]}
    assert set(rows) == {
        "AbstractFramework/minimax-music3-8bit",
        "AbstractFramework/minimax-music3-4bit",
        "MiniMaxAI/MiniMax-Music3",
    }
    assert {r["backend_id"] for r in rows.values()} == {"abstractmusic:minimax-music3"}
    assert all(r["declared"] is True for r in rows.values())
    # Here and runnable exactly when its weights are in the cache; listed either way.
    for model_id, row in rows.items():
        assert (row["usable"], row["downloaded"]) == ((True, True) if model_id in present else (False, False)), model_id
    # Both listings agree.
    providers_rows = {
        r["model_id"]: r["downloaded"]
        for r in discovery_queries.local_list_music_providers()["declared_models"]
        if r["backend_id"] == "abstractmusic:minimax-music3"
    }
    assert {m: r["downloaded"] for m, r in rows.items()} == providers_rows
    # `models` (and every name list built from it, `available`) holds only what can run now.
    assert {m.get("model_id") for m in payload["models"]} == set(present)
    assert set(payload["models_by_provider"].get("minimax-music3", [])) == set(present)
    assert payload["available"] is bool(present)


def test_selection_runs_no_plugin_discovery_and_no_probe(recorded, monkeypatch) -> None:
    from abstractmusic.integrations import abstractcore_plugin

    def no_discovery(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("selection must not run the plugin's discovery (it probes remote services)")

    for value in vars(abstractcore_plugin).values():
        if isinstance(value, type) and callable(getattr(value, "_provider_states", None)):
            monkeypatch.setattr(value, "_provider_states", no_discovery)

    ok = discovery_queries.local_resolve_capability_selection("music", provider="elevenlabs-music")
    refused = discovery_queries.local_resolve_capability_selection("music", provider="acestep", model="elevenlabs/music_v1")

    assert ok["backend_id"] == "abstractmusic:elevenlabs-music"
    assert refused["error_details"]["failure_kind"] == "request_refused"


# --------------------------------------------- an explicit download, end to end (nothing fetched)


def _plans_declared() -> bool:
    """Whether this AbstractCore / AbstractMusic state download plans (in the backend's one
    declaration: `declared_models(...)[backend]["downloads"]`; AbstractMusic 0.2.2 states none)."""
    registry = discovery_queries._runtime_capability_registry(host_preferences=False)
    entry = registry.declared_models("music").get("abstractmusic:minimax-music3") or {}
    return bool(entry.get("downloads"))


def test_minimax_rows_carry_the_plugins_download_plan(recorded) -> None:
    if not _plans_declared():
        pytest.skip("this AbstractMusic states no download plans (0.2.2)")
    for rows in (
        discovery_queries.local_list_music_providers()["declared_models"],
        discovery_queries.local_list_music_models(provider="minimax-music3")["declared_models"],
    ):
        plan = next(r["download"] for r in rows if r["model_id"] == "AbstractFramework/minimax-music3-4bit")
        assert plan["repo_id"] == "AbstractFramework/minimax-music3-4bit" and isinstance(plan["size_bytes"], int)
        assert "requires" in plan
        source = next(r["download"] for r in rows if r["model_id"] == "MiniMaxAI/MiniMax-Music3")
        assert source["allow_patterns"]  # only the folders the backend reads


def test_an_explicit_download_job_of_a_minimax_model_is_planned_with_its_size(recorded, monkeypatch) -> None:
    if not _plans_declared():
        pytest.skip("this AbstractMusic states no download plans (0.2.2)")
    from abstractcore.config import host_jobs, model_materializer

    from abstractruntime.integrations.abstractcore import config_facade

    def no_download(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("a dry run fetches nothing")

    monkeypatch.setattr(model_materializer, "_download_huggingface", no_download)
    registry = host_jobs.HostJobRegistry(persist_dir=None)  # jobs in memory only
    host_jobs.set_default_registry(registry)
    try:
        job = config_facade.start_model_download_job(
            provider="minimax-music3", artifact="AbstractFramework/minimax-music3-4bit", dry_run=True
        )
    finally:
        host_jobs.set_default_registry(None)

    result = job["result"]
    if result["status"] == "already_installed":
        pytest.skip("the 4-bit package is on this machine: nothing to plan")
    assert job["dry_run"] is True and job["status"] == "completed"
    assert result["status"] == "planned"
    plan = result["download_plan"]
    assert plan["repo_id"] == "AbstractFramework/minimax-music3-4bit" and isinstance(plan["size_bytes"], int)
    assert "GB" in result["message"] or "MB" in result["message"]  # the size is stated


def test_the_downloaded_minimax_8bit_model_probes_installed(recorded) -> None:
    from abstractruntime.integrations.abstractcore import config_facade

    rows = discovery_queries.local_list_music_providers()["declared_models"]
    here = next(r["downloaded"] for r in rows if r["model_id"] == "AbstractFramework/minimax-music3-8bit")
    if here is not True:
        pytest.skip("the 8-bit package is not on this machine")

    presence = config_facade.probe_model_presence("minimax-music3", "AbstractFramework/minimax-music3-8bit")

    assert presence["status"] == "installed"


def test_a_music_residency_load_says_whether_it_loaded_now(recorded, monkeypatch, tmp_path) -> None:
    """AbstractMusic's load answer does not say whether it loaded now: the runtime reads its
    listing before the load (not held) and its answer after (loaded)."""
    import abstractmusic
    import abstractmusic.backends.minimax_music3 as mm3

    if tuple(int(p) for p in abstractmusic.__version__.split(".")[:2]) < (0, 3):
        pytest.skip("AbstractMusic before 0.3.0 reports no loaded state")
    _hermetic_minimax_cache(monkeypatch, tmp_path, ["AbstractFramework/minimax-music3-8bit"])
    loads: List[str] = []

    def preload(self: Any) -> None:  # no weights: the backend only says it holds its model
        if not self.__dict__.get("_fake_loaded"):
            loads.append(self._config.model_id)
            self.__dict__["_fake_loaded"] = True

    def loaded_state(self: Any) -> Any:
        return {"model": self._config.model_id} if self.__dict__.get("_fake_loaded") else None

    def unload(self: Any) -> None:
        self.__dict__["_fake_loaded"] = False

    for name, fn in (("preload", preload), ("loaded_state", loaded_state), ("unload", unload)):
        monkeypatch.setattr(mm3.MiniMaxMusic3Backend, name, fn)
    monkeypatch.setattr(mm3.MiniMaxMusic3Backend, "_check_runtime_installed", lambda self: None, raising=False)
    client = recorded["client"]
    names = {"task": "music_generation", "provider": "minimax-music3", "model": "AbstractFramework/minimax-music3-8bit"}

    first = client.load_model_residency(**names)
    again = client.load_model_residency(**names)
    unloaded = client.unload_model_residency(**names)
    reloaded = client.load_model_residency(**names)

    assert first["ok"] is True, first
    assert (first["loaded_new"], again["loaded_new"], reloaded["loaded_new"]) == (True, False, True)
    assert unloaded["unloaded"] is True
    assert loads == ["AbstractFramework/minimax-music3-8bit"] * 2
