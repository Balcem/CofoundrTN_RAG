"""How agents call business tools.

TOOL_TRANSPORT=local (default): in-process call of the shared tool registry.
TOOL_TRANSPORT=mcp: every call goes through the MCP server over streamable HTTP
(MCP_URL, default http://localhost:8765/mcp) — used in Docker Compose.
Both paths execute exactly the same validated, audited functions.
"""
from __future__ import annotations

import asyncio
import json
import threading
import time
from typing import Any

from cofoundr.config import env
from cofoundr.observability import tool_trace
from cofoundr.tools.registry import TOOLS, run_tool


def transport() -> str:
    return env("TOOL_TRANSPORT", "local")


async def _mcp_call(name: str, args: dict) -> dict:
    from mcp import ClientSession
    from mcp.client.streamable_http import streamablehttp_client

    url = env("MCP_URL", "http://localhost:8765/mcp")
    async with streamablehttp_client(url) as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()
            res = await session.call_tool(name, args)
            if res.isError:
                raise RuntimeError(res.content[0].text if res.content else "MCP tool error")
            return json.loads(res.content[0].text)


def _run_async(coro):
    out: dict[str, Any] = {}

    def target():
        try:
            out["value"] = asyncio.run(coro)
        except Exception as exc:  # noqa: BLE001
            out["error"] = exc

    t = threading.Thread(target=target)
    t.start()
    t.join()
    if "error" in out:
        err = out["error"]
        while isinstance(err, BaseExceptionGroup) and err.exceptions:  # unwrap anyio task-group errors
            err = err.exceptions[0]
        raise err
    return out["value"]


@tool_trace
def call_tool(name: str, args: dict) -> tuple[dict | None, dict]:
    """Execute a tool and return (result, trace_entry). Errors are returned to the agent, not raised."""
    start = time.perf_counter()
    args = {k: v for k, v in (args or {}).items() if v is not None}
    try:
        result = _run_async(_mcp_call(name, args)) if transport() == "mcp" else run_tool(name, **args)
        error = None
    except Exception as exc:  # noqa: BLE001
        result, error = None, f"{type(exc).__name__}: {exc}"
    trace = {"tool": name, "args": args, "latency_ms": round((time.perf_counter() - start) * 1000, 1), "ok": error is None,
             "error": error, "transport": transport()}
    return result, trace


def langchain_tools(names: list[str]):
    """LangChain tool schemas (for bind_tools); execution is done by call_tool."""
    from langchain_core.tools import StructuredTool

    tools = []
    for n in names:
        t = TOOLS[n]
        tools.append(StructuredTool.from_function(func=lambda **kw: None, name=t.name, description=t.description, args_schema=t.schema))
    return tools
