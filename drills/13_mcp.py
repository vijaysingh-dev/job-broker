"""D-13: an MCP server exposing search_docs.

Run (stdio, what Claude Desktop and most local clients use):   python drills/13_mcp.py
Inspect:   npx @modelcontextprotocol/inspector python drills/13_mcp.py
Over HTTP: python drills/13_mcp.py http   (streamable HTTP, for remote or shared servers)

Transports: stdio (the client launches the server as a subprocess; simplest, local, one client) and streamable
HTTP (a long-running server many clients can reach; needs auth). The older HTTP+SSE transport is deprecated.
mcp 1.x calls the server class FastMCP; mcp 2.x renamed it MCPServer.
"""

import sys
from typing import Annotated

from pydantic import Field

try:
    from mcp.server.mcpserver import MCPServer as Server
except ImportError:
    from mcp.server.fastmcp import FastMCP as Server

mcp = Server("sentinel-docs")

DOCS = [
    ("incidents.md", "checkout pods restarted with OOMKilled after the 2.3 release"),
    ("incidents.md", "cart service latency spiked when Redis evicted keys at maxmemory"),
    ("runbook.md", "deploys go through Argo CD; roll back with argocd app rollback"),
    ("runbook.md", "if checkout latency rises, check payment service p99 first"),
]


@mcp.tool()
def search_docs(
    query: Annotated[str, Field(description="What to look for, in plain words")],
    k: Annotated[int, Field(description="How many results to return (1-10)")] = 3,
) -> list[dict]:
    """Search the team's runbooks and incident notes. Use it for questions about services, outages, deploys and
    how to fix known problems. Returns the best matching passages with their source file."""
    if not query.strip():
        raise ValueError("query must not be empty")
    if not 1 <= k <= 10:
        raise ValueError("k must be between 1 and 10")
    words = set(query.lower().split())
    scored = sorted(DOCS, key=lambda doc: len(words & set(doc[1].lower().split())), reverse=True)
    return [{"source": source, "text": text} for source, text in scored[:k]]


if __name__ == "__main__":
    mcp.run(transport="streamable-http" if sys.argv[1:] == ["http"] else "stdio")
