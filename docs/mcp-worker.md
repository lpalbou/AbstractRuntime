# MCP worker (`abstractruntime-mcp-worker`)

AbstractRuntime ships an MCP worker that exposes AbstractCore toolsets over MCP (JSON-RPC) via:
- stdio (default)
- HTTP (optional)

Entry point:
- CLI script: `abstractruntime-mcp-worker` (`pyproject.toml`)
- implementation: `src/abstractruntime/integrations/abstractcore/mcp_worker.py`

## Install

```bash
pip install abstractruntime
```

## Run (stdio)

Choose toolsets explicitly (comma-separated):

```bash
abstractruntime-mcp-worker --toolsets files,web,system
```

Toolsets come from `get_default_toolsets()` (`src/abstractruntime/integrations/abstractcore/default_tools.py`). If comms tools are enabled, you can also expose `comms` (`docs/tools-comms.md`).

## Run (HTTP)

```bash
abstractruntime-mcp-worker --transport http --toolsets files,system --host 127.0.0.1 --port 8765
```

For anything beyond localhost, enable auth:

```bash
export ABSTRACT_WORKER_TOKEN="..."
abstractruntime-mcp-worker --transport http --toolsets files,system --http-require-auth
```

Optional origin allowlist (when clients send an `Origin` header):

```bash
abstractruntime-mcp-worker --transport http --toolsets files --http-allow-origin http://localhost:3000
```

## Tool results

`tools/call` answers with one text item and `isError` (`true` when the call failed). The text is what the tool
result reads as, by the rule every Runtime presenter uses (`abstractruntime.rendering.tool_results.tool_result_text`):

- The tool's output has a `rendered` text (`execute_command`, `shell_exec`, `fetch_url`, ...): the text is
  `rendered`, for a success and for a failure. For a command that is the exit code, what it printed, and for a
  failure its failure line (`❌ Command failed (exit code 1)`) or its timed-out notice: the text an agent reads
  when the tool runs in its own process.
- Otherwise, a call that succeeds sends its output: as it is when the tool returns text, as JSON when it returns
  an object or a list. A call that fails sends its error sentence, then its output on the next line (JSON for an
  object or a list). A failure with nothing else is its error sentence.

When the output is an object, the result also carries it whole as `structuredContent` (the exit code, the
`sandbox` record and the other fields of a command result are there).

`McpToolExecutor` (the Runtime's client of such a worker) reads the text: a successful call's `output` is that
text (parsed when it is JSON), and a failed call is a failed tool result with no `output` whose `error` is that
text.

## Security notes

- Exposing `system` tools can execute commands; treat the worker as privileged.
- Prefer stdio transport over an authenticated channel (e.g., SSH) when possible.

## See also

- `integrations/abstractcore.md` — tool executors and default toolsets
