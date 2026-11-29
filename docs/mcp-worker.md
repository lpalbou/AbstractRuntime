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

`tools/call` answers with one text item and `isError`:

- A call that succeeds: `isError: false`. The text is the tool's output: as it is when the tool returns text, as
  JSON when it returns an object or a list.
- A call that fails: `isError: true`. The text is what the tool itself says about the failure. When the tool's
  result has a `rendered` text (a command run by `execute_command` or `shell_exec` that exits with a non-zero
  code, fails in a pipeline or times out; a refused `fetch_url`), it is that text: for a command, the exit code,
  what it printed and the failure line, the text an agent reads when the tool runs in its own process. When that
  text does not contain the error sentence (a timed-out command), the error sentence comes first, on its own
  line. A tool that fails with a structured output and no `rendered` text sends the error sentence, then that
  output as JSON on the next line. A failure with nothing else is its error sentence.

`McpToolExecutor` (the Runtime's client of such a worker) records a failed call as a failed tool result with no
`output`; its `error` is that text.

## Security notes

- Exposing `system` tools can execute commands; treat the worker as privileged.
- Prefer stdio transport over an authenticated channel (e.g., SSH) when possible.

## See also

- `integrations/abstractcore.md` — tool executors and default toolsets
