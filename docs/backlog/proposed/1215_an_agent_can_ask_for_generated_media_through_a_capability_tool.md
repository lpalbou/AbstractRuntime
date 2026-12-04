# 1215 — An agent can ask for generated media (a song, an image, speech) through a capability tool

> Package: AbstractRuntime (`integrations/abstractcore/default_tools.py`, `tool_effects.py`, `tool_executor.py`), AbstractCore (`capabilities/registry.py` `register_capability_tools` / `capability_tool_policy` / `capability_tool_defaults` / `capability_tool_facts`), the capability plugins (AbstractMusic, AbstractVision, AbstractVoice)
> Type: feature
> Status: proposed
> Created: 2026-12-03
> Priority: P2
> Labels: agents, tools, capabilities, music, generated-media, approval

## Summary

Found by the music-exposure audit (music stack release, 2026-12-03). An agent in a run cannot ask for a song, and no
modality has a generation tool: no image, voice or music generation tool exists in AbstractRuntime, AbstractCore,
AbstractAgent or AbstractGateway. Music, images and speech reach a run only through a workflow node
(`generate_music`, `generate_image`, `generate_voice`), the run facade (`generate_music(...)` ...) or an `LLM_CALL`
effect with a non-text `output`, all of which a host or a flow author writes, never the agent.

What exists today:

1. AbstractCore carries plugin-contributed tools: `register_capability_tools(capability, tools)`,
   `capability_tools(capability)`, with the approval partition `capability_tool_policy`, the default-off set
   `capability_tool_defaults` and the risk facts `capability_tool_facts`. Only AbstractCamera registers tools.
2. The runtime consumes them for camera only, by name: `default_tools._camera_capability_tools()`
   (`capability_tools("camera")`), `camera_approval_sets()` (`capability_tool_policy("camera")`) and the `camera`
   toolset in `get_default_toolsets`. A tool another capability registers is never offered.
3. `tool_effects.TOOL_EFFECT_CLASSES` is a fixed table of tool names; a tool not in it fails closed in a read-only
   workspace, so a plugin's tool cannot be classified without a runtime release.
4. A capability tool is a plain callable run by the tool executor: it gets no run artifact store and no run id, so
   a generation tool could not store its song or image as the run's artifact (with its producer metadata), and
   would have to return bytes.

## Scope

1. Runtime: offer every capability's registered tools (`capability_tools()` per registered capability), not camera
   by name; fold each capability's policy and defaults the way camera's are folded (fail closed when absent).
2. Runtime: classify a capability tool from its plugin's facts (`capability_tool_facts`), not from the fixed table,
   so a plugin adds a tool with no runtime release; unclassified stays refused under read-only.
3. A way for a capability tool to produce an artifact of the run: the tool executor hands the run's artifact store
   and run id (or the tool returns a typed generated item the runtime stores, as `LLM_CALL` does), so the stored
   artifact carries `producer.backend`, `producer.model`, `model_id_source` and `generation.params` like a node's.
4. Plugins: AbstractMusic registers a `generate_music` tool (backend and model selectable, request fields as the
   VisualFlow node reads them, refusals typed by the same contract, approval required by default since it spends
   minutes of GPU or a paid API); AbstractVision and AbstractVoice likewise if wanted.

## Validation

An agent with the music toolset asks for "a 30 s song with these lyrics on minimax-music3": the run asks for
approval, generates once, stores the song as the run's artifact with the backend and model that ran, and the agent
receives the artifact ref. An unknown backend is a typed refusal the agent reads, never retried. With the music
plugin uninstalled, no music tool is offered.
