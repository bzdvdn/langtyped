"""MCP integration: serve tools/assistants over the optional ``mcp`` extra."""

from __future__ import annotations

from .auth import (
    McpAuthMiddleware,
    McpPrincipal,
    bearer_token_from_header,
    bind_mcp_principal,
    current_mcp_claims,
    current_mcp_principal,
    current_mcp_token,
)
from .context import (
    bind_mcp_context,
    current_mcp_context,
    current_mcp_request_info,
    request_info_from_context,
)
from .server import build_mcp_http_app, create_mcp_server
from .tracing import (
    MCPRequestInfo,
    McpToolCall,
    McpToolOutput,
    MCPTraceConfig,
    MCPTraceContext,
    build_mcp_trace_config,
    classify_mcp_error,
    mcp_columns,
)

__all__ = [
    "MCPRequestInfo",
    "MCPTraceConfig",
    "MCPTraceContext",
    "McpAuthMiddleware",
    "McpPrincipal",
    "McpToolCall",
    "McpToolOutput",
    "bearer_token_from_header",
    "bind_mcp_context",
    "bind_mcp_principal",
    "build_mcp_http_app",
    "build_mcp_trace_config",
    "classify_mcp_error",
    "create_mcp_server",
    "current_mcp_claims",
    "current_mcp_context",
    "current_mcp_principal",
    "current_mcp_request_info",
    "current_mcp_token",
    "mcp_columns",
    "request_info_from_context",
]
