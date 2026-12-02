"""The VisualFlow node types that compile to model or capability calls.

One definition, read by this package's compiler (`compiler.py` lowers exactly
`LLM_CALL_NODE_TYPES` to an `LLM_CALL` effect; `visual/executor.py` counts them as
effect nodes) and by hosts that must decide whether a flow needs the AbstractCore
effect handlers (the gateway's bundle host). These are node TYPES of the flow
vocabulary, never backends or models: which backend or model a node uses is decided
when it runs.
"""

from __future__ import annotations

# Lowered to an `LLM_CALL` effect (text, image, video, voice, music, decision, transcription).
LLM_CALL_NODE_TYPES: frozenset[str] = frozenset(
    {
        "llm_call",
        "generate_image",
        "edit_image",
        "image_to_image",
        "upscale_image",
        "image_upscale",
        "generate_video",
        "text_to_video",
        "image_to_video",
        "generate_voice",
        "generate_music",
        "decide",
        "transcribe_audio",
    }
)

# Every node type whose execution calls a model: the `LLM_CALL` nodes, and `agent`
# (an agent loop whose steps are `LLM_CALL` effects).
MODEL_CALL_NODE_TYPES: frozenset[str] = LLM_CALL_NODE_TYPES | {"agent"}

__all__ = ["LLM_CALL_NODE_TYPES", "MODEL_CALL_NODE_TYPES"]
