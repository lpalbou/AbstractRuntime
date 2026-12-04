# 1216 — One owner of AbstractCore's capabilities for residency and generation, on every client path

> Package: AbstractRuntime (`integrations/abstractcore/llm_client.py`)
> Type: bug
> Status: proposed
> Created: 2026-12-04
> Priority: P3
> Labels: residency, music, capabilities, generated-media, memory

## Summary

Found by the music residency fix of 0.24.0 (real weights through the gateway's model host: a MiniMax-Music3 model a
generation kept resident, 12.6 GB, was listed nowhere). 0.24.0 fixed the pool path the gateway runs:
`MultiLocalAbstractCoreLLMClient`'s residency acts on its media host's provider
(`_local_capability_residency_core`, `llm_client.py:5613`), where its media-only requests run
(`llm_client.py:12244`). Two paths still split one process into two AbstractCore capability worlds. Capability
plugins hold their models per capability instance (AbstractMusic `_loaded_models` / `_backend`,
`abstractmusic/integrations/abstractcore_plugin.py:1172,1182`; AbstractVision `_load_facts`,
`abstractvision/integrations/abstractcore_plugin.py:866`), except AbstractVoice (process-wide `_VM_CACHE`,
`abstractvoice/integrations/abstractcore_plugin.py:70`), so a split shows for music.

(a) A standalone `LocalAbstractCoreLLMClient` (no pool) still builds its own residency core
(`create_capability_generation_core()` in `_local_capability_residency_core`, `llm_client.py:5613`), while its
media outputs run on its text provider's capabilities (`self._llm`). For music there: a model a generation loaded
and kept resident is not listed and cannot be unloaded, and a preload is a second copy the generation does not use.
Its resident images are not affected (they are routed to the residency core, `_resident_capability_core_for`).

(b) In a pool, a music request that carries tools is not media-only (`if not tools and
_media_only_output_request(...)`, `llm_client.py:12237`): it runs on a pooled TEXT client's provider and its own
capabilities, not the media host's. The same consequences as (a) for that request.

Who is affected: hosts that use a standalone `LocalAbstractCoreLLMClient` with music residency, and any client that
sends a music output together with tools. Not the gateway's pool path for media-only requests (the Generate Music
node, the run facade's `generate_music`).

## Scope

One owner of AbstractCore's capabilities per process (or per client and its pool) for residency AND generation:
every request that produces a capability output (whatever its text provider and tools) and every residency call
reach the same capability instances. For example: a text provider built by the runtime receives the shared
capability registry instead of building its own, or capability outputs of a mixed request are run on the shared
capability host. Voice must stay process-wide and resident images must keep their single in-process copy.

## Validation

With a recorder music backend that counts its loads (as `tests/test_music_backend_selection.py::resident_stub`):
on a standalone `LocalAbstractCoreLLMClient`, and on a pool with a music request that carries a tool, a generation
loads the model once, `list_model_residency(task="music_generation")` lists it, an unload frees that instance and
the listing is empty; and a residency `load` then a generation counts exactly one load.
