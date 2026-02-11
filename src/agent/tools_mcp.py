"""
MCP (Model Context Protocol) Tool Client
==========================================
WHY THIS FILE EXISTS:
    The agent needs to interact with external services: Gmail, GitHub,
    Notion, and Jira/Bitbucket. Rather than implementing each API client
    directly, we use the Model Context Protocol (MCP) pattern where
    external tool servers handle the actual API calls.

DESIGN DECISIONS:
    1. UNIFIED INTERFACE:
       All MCP tools expose the same call() method. This means the agent
       doesn't need tool-specific code — it just calls tool.call(name, params).

    2. TOOL REGISTRY:
       Available tools are defined in tools.md (long-term memory) and
       loaded dynamically. This allows adding new tools without code changes.

    3. CONFIRMATION REQUIREMENT:
       Tools that send data externally (send_email, create_issue) are marked
       as requiring confirmation. The agent must get user approval before
       executing these.

    4. FALLBACK BEHAVIOR:
       If an MCP server is unavailable, the tool returns an error message
       rather than crashing. The agent can then inform the user and suggest
       alternatives.

ABLATION NOTE:
    Remove the `requires_confirmation` check and observe how the agent
    starts taking external actions without asking. This demonstrates
    the importance of safety gates in agentic systems.
"""

import json
import logging
from typing import Any, Optional
from dataclasses import dataclass, field

import httpx
from openai import OpenAI

from config.settings import settings

logger = logging.getLogger(__name__)


@dataclass
class ToolDefinition:
    """
    Schema for a single tool that the agent can call.

    Attributes:
        name:                  Unique tool identifier (e.g., "gmail_send_email").
        description:           Human-readable description for the LLM.
        parameters:            JSON Schema dict describing required parameters.
        server:                Which MCP server handles this tool.
        requires_confirmation: If True, agent must confirm with user before calling.
    """
    name: str
    description: str
    parameters: dict
    server: str
    requires_confirmation: bool = True


class MCPToolClient:
    """
    Client for interacting with MCP (Model Context Protocol) tool servers.

    This class manages the registry of available tools and dispatches
    tool calls to the appropriate MCP server endpoint.

    Architecture:
        User Request → Agent → Planner → MCPToolClient → MCP Server → External API
                                                      ↓
                                                 Tool Response
    """

    def __init__(self):
        """Initialize the MCP client with the tool registry."""
        self.tools: dict[str, ToolDefinition] = {}
        self.http_client = httpx.Client(timeout=30.0)
        self._register_default_tools()

    def _register_default_tools(self) -> None:
        """
        Register all available MCP tools.

        WHY HARDCODED DEFAULTS:
            While tools.md serves as the user-facing registry, the actual
            tool definitions (parameter schemas, server endpoints) are
            defined here in code. This ensures type safety and avoids
            parsing complex schemas from markdown.

            tools.md documents WHAT tools exist and their status.
            This code defines HOW to call them.
        """

        # ── Gmail MCP Tools ───────────────────────────────────────────
        self._register(ToolDefinition(
            name="gmail_send_email",
            description="Send an email via Gmail on behalf of the user.",
            parameters={
                "type": "object",
                "properties": {
                    "to": {"type": "string", "description": "Recipient email address"},
                    "subject": {"type": "string", "description": "Email subject line"},
                    "body": {"type": "string", "description": "Email body (plain text or HTML)"},
                },
                "required": ["to", "subject", "body"],
            },
            server="gmail",
            requires_confirmation=True,
        ))

        self._register(ToolDefinition(
            name="gmail_draft_email",
            description="Create a draft email in Gmail (does not send).",
            parameters={
                "type": "object",
                "properties": {
                    "to": {"type": "string", "description": "Recipient email address"},
                    "subject": {"type": "string", "description": "Email subject line"},
                    "body": {"type": "string", "description": "Email body content"},
                },
                "required": ["subject", "body"],
            },
            server="gmail",
            requires_confirmation=True,
        ))

        # ── GitHub MCP Tools ──────────────────────────────────────────
        self._register(ToolDefinition(
            name="github_create_issue",
            description="Create a new issue in a GitHub repository.",
            parameters={
                "type": "object",
                "properties": {
                    "repo": {"type": "string", "description": "Repository in 'owner/repo' format"},
                    "title": {"type": "string", "description": "Issue title"},
                    "body": {"type": "string", "description": "Issue description (markdown)"},
                    "labels": {"type": "array", "items": {"type": "string"}, "description": "Issue labels"},
                },
                "required": ["repo", "title", "body"],
            },
            server="github",
            requires_confirmation=True,
        ))

        self._register(ToolDefinition(
            name="github_list_issues",
            description="List recent issues from a GitHub repository.",
            parameters={
                "type": "object",
                "properties": {
                    "repo": {"type": "string", "description": "Repository in 'owner/repo' format"},
                    "state": {"type": "string", "enum": ["open", "closed", "all"], "description": "Issue state filter"},
                    "limit": {"type": "integer", "description": "Max issues to return"},
                },
                "required": ["repo"],
            },
            server="github",
            requires_confirmation=False,
        ))

        # ── Notion MCP Tools ─────────────────────────────────────────
        self._register(ToolDefinition(
            name="notion_create_page",
            description="Create a new page in a Notion workspace.",
            parameters={
                "type": "object",
                "properties": {
                    "parent_id": {"type": "string", "description": "Parent page or database ID"},
                    "title": {"type": "string", "description": "Page title"},
                    "content": {"type": "string", "description": "Page content in markdown"},
                },
                "required": ["title", "content"],
            },
            server="notion",
            requires_confirmation=True,
        ))

        self._register(ToolDefinition(
            name="notion_update_page",
            description="Update an existing Notion page.",
            parameters={
                "type": "object",
                "properties": {
                    "page_id": {"type": "string", "description": "Notion page ID to update"},
                    "content": {"type": "string", "description": "New content to append"},
                },
                "required": ["page_id", "content"],
            },
            server="notion",
            requires_confirmation=True,
        ))

        # ── Jira/Bitbucket MCP Tools ─────────────────────────────────
        self._register(ToolDefinition(
            name="jira_get_my_tickets",
            description="Get Jira tickets assigned to the current user.",
            parameters={
                "type": "object",
                "properties": {
                    "hours": {"type": "integer", "description": "Look back N hours (default 24)"},
                    "status": {"type": "string", "description": "Filter by status (e.g., 'In Progress')"},
                },
                "required": [],
            },
            server="jira",
            requires_confirmation=False,
        ))

        self._register(ToolDefinition(
            name="jira_get_ticket_details",
            description="Get detailed information about a specific Jira ticket.",
            parameters={
                "type": "object",
                "properties": {
                    "ticket_id": {"type": "string", "description": "Jira ticket ID (e.g., PROJ-123)"},
                },
                "required": ["ticket_id"],
            },
            server="jira",
            requires_confirmation=False,
        ))

        self._register(ToolDefinition(
            name="jira_get_recent_activity",
            description="Get recent activity/comments on Jira tickets.",
            parameters={
                "type": "object",
                "properties": {
                    "hours": {"type": "integer", "description": "Look back N hours (default 24)"},
                },
                "required": [],
            },
            server="jira",
            requires_confirmation=False,
        ))

        logger.info(f"Registered {len(self.tools)} MCP tools")

    def _register(self, tool: ToolDefinition) -> None:
        """Register a tool definition in the registry."""
        self.tools[tool.name] = tool

    def get_tool_definitions_for_llm(self) -> list[dict]:
        """
        Return tool definitions in OpenAI function-calling format.

        Returns:
            List of tool dicts compatible with OpenAI's `tools` parameter.

        WHY THIS FORMAT:
            OpenAI's chat completion API accepts tool definitions in a specific
            JSON Schema format. By producing this format directly, we can pass
            our tool registry straight to the API for function calling.
        """
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                },
            }
            for tool in self.tools.values()
        ]

    def get_available_tool_names(self) -> list[str]:
        """Return a list of all registered tool names."""
        return list(self.tools.keys())

    def requires_confirmation(self, tool_name: str) -> bool:
        """
        Check if a tool requires user confirmation before execution.

        Args:
            tool_name: The tool identifier.

        Returns:
            True if confirmation is needed, False otherwise.
        """
        tool = self.tools.get(tool_name)
        return tool.requires_confirmation if tool else True  # Default to requiring confirmation

    async def call_tool(
        self,
        tool_name: str,
        parameters: dict,
    ) -> dict[str, Any]:
        """
        Execute a tool call by dispatching to the appropriate MCP server.

        Args:
            tool_name:  The tool to call (must be registered).
            parameters: Dict of parameters matching the tool's schema.

        Returns:
            Dict with keys:
            - 'success': bool
            - 'result':  The tool's response data (or error message)
            - 'tool':    The tool name that was called

        HOW MCP DISPATCH WORKS:
            1. Look up the tool definition to find its MCP server.
            2. Get the server URL from settings.
            3. POST the tool call as JSON to the server.
            4. Parse and return the response.

            If the MCP server is not configured or unreachable, we return
            a descriptive error that the agent can relay to the user.
        """
        tool = self.tools.get(tool_name)
        if not tool:
            return {
                "success": False,
                "result": f"Unknown tool: {tool_name}",
                "tool": tool_name,
            }

        # Resolve the MCP server URL
        server_url = self._get_server_url(tool.server)
        if not server_url:
            return {
                "success": False,
                "result": (
                    f"MCP server '{tool.server}' is not configured. "
                    f"Please set {tool.server.upper()}_MCP_URL in your .env file."
                ),
                "tool": tool_name,
            }

        # Dispatch the tool call to the MCP server
        try:
            response = self.http_client.post(
                f"{server_url}/tools/{tool_name}",
                json={"parameters": parameters},
                headers=self._get_auth_headers(tool.server),
            )
            response.raise_for_status()
            result = response.json()

            logger.info(f"MCP tool '{tool_name}' executed successfully")
            return {
                "success": True,
                "result": result,
                "tool": tool_name,
            }

        except httpx.ConnectError:
            error_msg = f"Cannot connect to {tool.server} MCP server at {server_url}"
            logger.error(error_msg)
            return {"success": False, "result": error_msg, "tool": tool_name}

        except httpx.HTTPStatusError as e:
            error_msg = f"MCP server returned error {e.response.status_code}: {e.response.text}"
            logger.error(error_msg)
            return {"success": False, "result": error_msg, "tool": tool_name}

        except Exception as e:
            error_msg = f"Unexpected error calling {tool_name}: {str(e)}"
            logger.error(error_msg)
            return {"success": False, "result": error_msg, "tool": tool_name}

    def _get_server_url(self, server_name: str) -> Optional[str]:
        """
        Map a server name to its configured URL.

        Args:
            server_name: The MCP server identifier.

        Returns:
            Server URL string, or None if not configured.
        """
        server_map = {
            "gmail": settings.GMAIL_MCP_URL,
            "github": settings.GITHUB_MCP_URL,
            "notion": settings.NOTION_MCP_URL,
            "jira": settings.JIRA_MCP_URL,
        }
        url = server_map.get(server_name, "")
        return url if url else None

    def _get_auth_headers(self, server_name: str) -> dict[str, str]:
        """
        Get authentication headers for an MCP server.

        Args:
            server_name: The MCP server identifier.

        Returns:
            Dict of HTTP headers for authentication.
        """
        headers = {"Content-Type": "application/json"}

        if server_name == "github" and settings.GITHUB_TOKEN:
            headers["Authorization"] = f"Bearer {settings.GITHUB_TOKEN}"
        elif server_name == "notion" and settings.NOTION_TOKEN:
            headers["Authorization"] = f"Bearer {settings.NOTION_TOKEN}"
        elif server_name == "jira" and settings.JIRA_API_TOKEN:
            headers["Authorization"] = f"Bearer {settings.JIRA_API_TOKEN}"

        return headers

    def get_tools_summary(self) -> str:
        """
        Generate a human-readable summary of available tools.

        Returns:
            Formatted string listing all tools and their status.

        USED BY:
            The memory manager reads this to update tools.md, and the
            agent includes it in context so the LLM knows what's available.
        """
        lines = ["Available MCP Tools:"]
        for tool in self.tools.values():
            server_url = self._get_server_url(tool.server)
            status = "Configured" if server_url else "Not configured"
            confirm = " (requires confirmation)" if tool.requires_confirmation else ""
            lines.append(f"  - {tool.name}: {tool.description} [{status}]{confirm}")
        return "\n".join(lines)
