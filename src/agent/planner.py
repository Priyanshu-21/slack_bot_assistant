"""
Task Planner
=============
WHY THIS FILE EXISTS:
    Complex user requests need to be broken into atomic steps before execution.
    For example, "Summarize #engineering and email it to the team" requires:
    1. Fetch messages from #engineering
    2. Summarize them
    3. Confirm with user
    4. Draft and send the email

    The planner uses the LLM to decompose requests, producing a structured
    execution plan that the core agent can follow step-by-step.

DESIGN DECISIONS:
    1. SEPARATION FROM CORE:
       The planner is a distinct module because planning is a different
       cognitive task than execution. The core agent orchestrates; the
       planner thinks ahead. This separation makes both easier to test
       and debug independently.

    2. STRUCTURED OUTPUT (JSON):
       The planner outputs JSON step arrays, not free text. This lets the
       executor parse and iterate over steps programmatically, rather than
       relying on fragile text parsing.

    3. CONFIRMATION GATES:
       Any step that sends data externally (email, GitHub issue, Notion page)
       must be preceded by a [CONFIRM] step. This is enforced in the prompt.

ABLATION NOTE:
    Try removing the [CONFIRM] requirement from the planner prompt and
    observe how the agent starts taking external actions without asking.
    This demonstrates why confirmation gates are a safety-critical feature.
"""

import json
import logging
from typing import Optional

from openai import OpenAI

from config.settings import settings
from config.prompts import SystemPrompts

logger = logging.getLogger(__name__)


class TaskPlanner:
    """
    Decomposes complex user requests into ordered, executable step plans.

    The planner takes a natural language request and returns a structured
    list of steps, each tagged with the tool/system it requires and
    its dependencies.

    Example output:
        [
            {"step_number": 1, "action": "Fetch messages from #general", "tool": "[SLACK]", "depends_on": []},
            {"step_number": 2, "action": "Summarize messages", "tool": "[LLM]", "depends_on": [1]},
        ]
    """

    def __init__(self):
        """Initialize the planner with an OpenAI client."""
        self.openai = OpenAI(api_key=settings.OPENAI_API_KEY)

    def create_plan(
        self,
        user_request: str,
        available_tools: Optional[list[str]] = None,
        context: str = "",
    ) -> list[dict]:
        """
        Generate an execution plan for a user request.

        Args:
            user_request:    The raw user message/request.
            available_tools: List of tool tags currently available
                             (e.g., ["[SLACK]", "[MCP:GMAIL]", "[RAG]"]).
            context:         Additional context (e.g., working memory notes).

        Returns:
            List of step dicts with keys:
            - step_number: int
            - action: str (human-readable description)
            - tool: str (tool tag like "[SLACK]", "[MCP:GITHUB]")
            - depends_on: list[int] (step numbers this step depends on)

        HOW IT WORKS:
            1. We send the planner system prompt + the user request to the LLM.
            2. The LLM returns a JSON array of steps.
            3. We parse and validate the JSON.
            4. If parsing fails, we return a single-step fallback plan.
        """
        system_prompt = SystemPrompts.planner_prompt()

        # Add tool availability context if provided
        user_message = f"User Request: {user_request}"
        if available_tools:
            user_message += f"\nAvailable Tools: {', '.join(available_tools)}"
        if context:
            user_message += f"\nAdditional Context: {context}"

        try:
            response = self.openai.chat.completions.create(
                model=settings.LLM_MODEL,
                temperature=0.2,  # Low temperature for structured output
                max_tokens=2000,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message},
                ],
            )

            raw_output = response.choices[0].message.content.strip()
            plan = self._parse_plan(raw_output)

            logger.info(
                f"Created plan with {len(plan)} steps for: '{user_request[:80]}...'"
            )
            return plan

        except Exception as e:
            logger.error(f"Plan generation failed: {e}")
            return self._fallback_plan(user_request)

    def _parse_plan(self, raw_output: str) -> list[dict]:
        """
        Parse the LLM's JSON output into a validated step list.

        Args:
            raw_output: Raw text from the LLM (expected to be JSON).

        Returns:
            Validated list of step dicts.

        WHY DEFENSIVE PARSING:
            LLMs don't always produce perfect JSON. They might wrap it in
            markdown code blocks, add explanatory text, or produce slightly
            malformed JSON. This method handles common quirks.
        """
        # Strip markdown code fences if present
        cleaned = raw_output
        if "```json" in cleaned:
            cleaned = cleaned.split("```json")[1].split("```")[0]
        elif "```" in cleaned:
            cleaned = cleaned.split("```")[1].split("```")[0]

        try:
            plan = json.loads(cleaned.strip())
        except json.JSONDecodeError:
            logger.warning(f"Failed to parse plan JSON: {raw_output[:200]}...")
            return []

        # Validate structure
        if not isinstance(plan, list):
            logger.warning("Plan is not a list")
            return []

        validated = []
        for step in plan:
            if not isinstance(step, dict):
                continue
            validated.append({
                "step_number": step.get("step_number", len(validated) + 1),
                "action": step.get("action", "Unknown action"),
                "tool": step.get("tool", "[LLM]"),
                "depends_on": step.get("depends_on", []),
            })

        return validated

    def _fallback_plan(self, user_request: str) -> list[dict]:
        """
        Return a minimal fallback plan when the planner fails.

        WHY FALLBACK:
            If the planner LLM call fails (API error, bad JSON), we still
            need to give the agent something to work with. The fallback
            is a simple two-step plan: try to answer with LLM, then
            ask the user if more help is needed.
        """
        return [
            {
                "step_number": 1,
                "action": f"Attempt to directly respond to: {user_request}",
                "tool": "[LLM]",
                "depends_on": [],
            },
            {
                "step_number": 2,
                "action": "Ask user if they need further assistance",
                "tool": "[LLM]",
                "depends_on": [1],
            },
        ]

    def is_complex_request(self, user_request: str) -> bool:
        """
        Heuristic check: does this request need multi-step planning?

        Args:
            user_request: The raw user message.

        Returns:
            True if the request likely needs planning, False for simple queries.

        WHY THIS HEURISTIC:
            Not every message needs a full planning step. "Hello" or "thanks"
            don't need a 5-step plan. This saves an LLM call for simple
            interactions, reducing latency and cost.

        DETECTION SIGNALS:
            - Multiple channels mentioned
            - Action verbs (summarize, create, send, draft, scan, schedule)
            - Conjunctions suggesting multi-step (and, then, also, after that)
        """
        lower = user_request.lower()

        # Multi-step indicators
        action_verbs = [
            "summarize", "create", "send", "draft", "scan", "schedule",
            "check", "update", "notify", "email", "remind", "search",
        ]
        multi_step_conjunctions = [" and ", " then ", " also ", " after that "]

        has_action = any(verb in lower for verb in action_verbs)
        has_multi_step = any(conj in lower for conj in multi_step_conjunctions)
        has_multiple_channels = lower.count("#") > 1

        return (has_action and has_multi_step) or has_multiple_channels

    def explain_plan(self, plan: list[dict]) -> str:
        """
        Convert a plan to a human-readable summary for Slack display.

        Args:
            plan: List of step dicts.

        Returns:
            Formatted string explaining the plan.

        WHY THIS METHOD:
            Before executing a plan, the agent should show the user what
            it intends to do. This builds trust and gives the user a chance
            to correct the plan before any actions are taken.
        """
        if not plan:
            return "I couldn't create a plan for this request."

        lines = ["Here's my plan:"]
        for step in plan:
            deps = ""
            if step["depends_on"]:
                deps = f" (after step {', '.join(map(str, step['depends_on']))})"
            lines.append(
                f"  {step['step_number']}. {step['action']} {step['tool']}{deps}"
            )

        return "\n".join(lines)
