"""
Agent System Tests
===================
Tests for the planner, tool registry, and agent decision-making.

ABLATION STUDY IDEAS:
    1. Test planner with different temperature values — how deterministic
       is the plan generation?
    2. Test agent with RAG disabled — does it still answer questions
       about channel history? (It shouldn't be able to.)
    3. Test tool confirmation gates — what happens if we bypass them?
"""

import pytest

from src.agent.planner import TaskPlanner
from src.agent.tools_mcp import MCPToolClient, ToolDefinition


class TestTaskPlanner:
    """Tests for the task decomposition planner."""

    def setup_method(self):
        self.planner = TaskPlanner()

    def test_is_complex_request_multi_step(self):
        """
        WHAT: Verify complex requests are correctly identified.
        WHY:  Only complex requests should trigger planning — simple ones
              should go straight to the LLM for efficiency.
        """
        # These should be classified as complex
        assert self.planner.is_complex_request(
            "Summarize #engineering and send an email to the team"
        )
        assert self.planner.is_complex_request(
            "Check #general and also create a Notion page"
        )

    def test_is_complex_request_simple(self):
        """
        WHAT: Verify simple requests are NOT flagged as complex.
        WHY:  Unnecessary planning adds latency (extra LLM call) for simple queries.
        """
        assert not self.planner.is_complex_request("Hello")
        assert not self.planner.is_complex_request("Thanks for the help")

    def test_fallback_plan(self):
        """
        WHAT: Verify the fallback plan has a valid structure.
        WHY:  When the planner LLM call fails, the agent needs a safe fallback.
        """
        plan = self.planner._fallback_plan("Help me with something")
        assert len(plan) == 2
        assert plan[0]["step_number"] == 1
        assert plan[0]["tool"] == "[LLM]"

    def test_explain_plan_formatting(self):
        """
        WHAT: Verify plan explanation is human-readable.
        WHY:  The agent shows the plan to the user before execution.
        """
        plan = [
            {"step_number": 1, "action": "Fetch messages", "tool": "[SLACK]", "depends_on": []},
            {"step_number": 2, "action": "Summarize", "tool": "[LLM]", "depends_on": [1]},
        ]
        explanation = self.planner.explain_plan(plan)
        assert "Fetch messages" in explanation
        assert "Summarize" in explanation
        assert "[SLACK]" in explanation

    def test_parse_plan_with_markdown_fences(self):
        """
        WHAT: Verify JSON parsing handles markdown code fences.
        WHY:  LLMs often wrap JSON in ```json ... ``` blocks. Our parser
              must handle this gracefully.
        """
        raw = '''```json
[{"step_number": 1, "action": "Test", "tool": "[LLM]", "depends_on": []}]
```'''
        plan = self.planner._parse_plan(raw)
        assert len(plan) == 1
        assert plan[0]["action"] == "Test"


class TestMCPToolClient:
    """Tests for the MCP tool client and registry."""

    def setup_method(self):
        self.client = MCPToolClient()

    def test_default_tools_registered(self):
        """
        WHAT: Verify all expected default tools are registered.
        WHY:  The agent needs these tools to handle user requests.
        """
        tool_names = self.client.get_available_tool_names()
        assert "gmail_send_email" in tool_names
        assert "github_create_issue" in tool_names
        assert "notion_create_page" in tool_names
        assert "jira_get_my_tickets" in tool_names

    def test_confirmation_requirements(self):
        """
        WHAT: Verify write/send tools require confirmation.
        WHY:  Safety gate — external actions must be confirmed by the user.

        ABLATION: Remove confirmation requirements and observe how the
        agent starts sending emails and creating issues without asking.
        """
        # Write tools should require confirmation
        assert self.client.requires_confirmation("gmail_send_email")
        assert self.client.requires_confirmation("github_create_issue")
        assert self.client.requires_confirmation("notion_create_page")

        # Read-only tools should NOT require confirmation
        assert not self.client.requires_confirmation("github_list_issues")
        assert not self.client.requires_confirmation("jira_get_my_tickets")

    def test_unknown_tool_requires_confirmation(self):
        """
        WHAT: Verify unknown tools default to requiring confirmation.
        WHY:  Safe default — if we don't know a tool, assume it's dangerous.
        """
        assert self.client.requires_confirmation("unknown_tool_xyz")

    def test_tool_definitions_for_llm_format(self):
        """
        WHAT: Verify tool definitions match OpenAI's expected format.
        WHY:  The LLM needs correctly formatted tool definitions for
              function calling to work.
        """
        definitions = self.client.get_tool_definitions_for_llm()
        assert len(definitions) > 0

        for defn in definitions:
            assert defn["type"] == "function"
            assert "function" in defn
            assert "name" in defn["function"]
            assert "description" in defn["function"]
            assert "parameters" in defn["function"]

    def test_tools_summary_readability(self):
        """
        WHAT: Verify the tools summary is human-readable.
        WHY:  This summary is shown to the user and stored in tools.md.
        """
        summary = self.client.get_tools_summary()
        assert "Available MCP Tools:" in summary
        assert "gmail_send_email" in summary
