"""Optional MCP adapter: expose a ChatAssistant (or TypedGraph) as MCP tools."""

from __future__ import annotations

from .server import create_mcp_server

__all__ = ["create_mcp_server"]
