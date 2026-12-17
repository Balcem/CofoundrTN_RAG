"""MCP server over streamable HTTP: reachable under the docker-compose service name (Host: mcp:8765),
still protected against DNS rebinding (unknown Host rejected with 421)."""
from __future__ import annotations

import pytest

INIT = {"jsonrpc": "2.0", "id": 1, "method": "initialize",
        "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "test", "version": "1"}}}
HEADERS = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}


@pytest.fixture(scope="module")
def client(monkeypatch_module):
    from starlette.testclient import TestClient

    from cofoundr import mcp_server

    monkeypatch_module.setenv("MCP_ALLOWED_HOSTS", "cofoundr-mcp.internal")
    mcp_server.mcp.settings.transport_security = mcp_server.transport_security()
    with TestClient(mcp_server.mcp.streamable_http_app()) as c:
        yield c


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


@pytest.mark.parametrize("host", ["mcp:8765", "localhost:8765", "127.0.0.1:8765", "cofoundr-mcp.internal:443"])
def test_allowed_hosts_can_initialize(client, host):
    r = client.post("/mcp", json=INIT, headers={**HEADERS, "Host": host})
    assert r.status_code == 200, r.text


def test_unknown_host_is_rejected(client):
    r = client.post("/mcp", json=INIT, headers={**HEADERS, "Host": "attacker.example:8765"})
    assert r.status_code == 421
