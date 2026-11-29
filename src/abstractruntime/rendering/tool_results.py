"""What a tool result reads as: ONE rule, for every place that turns a tool result into text.

A tool result is `{success, output, error}`. Whoever shows it as text (to a model: the MCP worker,
the Agent node's transcript, the Call Tool node's `result`; to a person: Format Tool Results, the
agent trace report) uses this module, so a failed command reads the same everywhere:

- The output is a dict with a string `rendered`: the text is `rendered`. That is the tool's own
  text for a reader (AbstractCore's command results: the exit code, what the command printed, and
  for a failure its last line or its timed-out notice). AbstractAgent's loops show the same text.
- Otherwise, a failure reads as its error sentence followed by its output (JSON for an object or a
  list, the text for a string); a success reads as its output.

No dependencies: `abstractruntime.rendering` is importable from the kernel and from the
AbstractCore integration alike.
"""

from __future__ import annotations

import json
from typing import Any, Optional

FAILED_WITHOUT_A_WORD = "Tool execution failed"


def rendered_text(output: Any) -> Optional[str]:
    """The tool's own text for a reader: `output["rendered"]` when it is a non-empty string."""
    if isinstance(output, dict):
        rendered = output.get("rendered")
        if isinstance(rendered, str) and rendered.strip():
            return rendered.strip()
    return None


def output_text(output: Any, *, json_indent: Optional[int] = None) -> str:
    """An output as text: a string as it is, nothing for None, JSON for anything else."""
    if output is None:
        return ""
    if isinstance(output, str):
        return output
    try:
        return json.dumps(output, ensure_ascii=False, indent=json_indent)
    except Exception:
        return str(output)


def tool_result_text(*, output: Any, error: Any = None, failed: bool, json_indent: Optional[int] = None) -> str:
    """The text of one tool result (see the module docstring for the rule)."""
    rendered = rendered_text(output)
    if rendered is not None:
        return rendered
    if not failed:
        return output_text(output, json_indent=json_indent)
    sentence = output_text(error).strip()
    has_output = not (output is None or output == "" or output == {} or output == [])
    body = output_text(output, json_indent=json_indent).strip() if has_output else ""
    if sentence and body:
        return f"{sentence}\n{body}"
    return sentence or body or FAILED_WITHOUT_A_WORD
