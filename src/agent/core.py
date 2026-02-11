"""
Agent Core — The Orchestrator
===============================
WHY THIS FILE EXISTS:
    This is the BRAIN of the application. Every user message flows through
    here. The core agent decides:
    1. What the user wants (intent parsing)
    2. Whether to check memory (long-term context lookup)
    3. Whether to search the knowledge base (RAG decision)
    4. Whether to plan multi-step execution (planner delegation)
    5. Which tools to call (MCP dispatch)
    6. How to respond (response generation)

DESIGN DECISIONS:
    1. SINGLE ENTRY POINT:
       All messages — DMs, mentions, scheduled triggers — enter through
       process_message(). This ensures consistent handling regardless
       of the source.

    2. CONTEXT ASSEMBLY:
       Before calling the LLM, we carefully assemble the context:
       [System Prompt + Memory] + [Conversation History] + [RAG Results] + [Working Notes]
       This order matters — the LLM pays more attention to the beginning
       and end of the context window.

    3. TOOL CALLING LOOP:
       The agent uses OpenAI's function calling. If the LLM decides to
       call a tool, we execute it and feed the result back, looping until
       the LLM produces a final text response. Max 5 iterations to prevent
       infinite loops.

    4. MEMORY WRITE DISCIPLINE:
       The agent NEVER writes to long-term memory unless the user explicitly
       asks (e.g., "remember this", "save this preference"). This is enforced
       in the decision logic, not just the prompt.

ABLATION NOTE:
    Comment out the RAG decision step (always skip RAG) and observe how
    the agent loses the ability to reference past channel discussions.
    This demonstrates the value of the RAG layer.
"""

import json
import logging
from typing import Optional
from datetime import datetime, timezone

from openai import OpenAI

from config.settings import settings
from config.prompts import SystemPrompts
from src.agent.planner import TaskPlanner
from src.agent.tools_mcp import MCPToolClient
from src.memory.manager import MemoryManager
from src.memory.short_term import ShortTermMemory, WorkingMemory
from src.rag.retriever import MessageRetriever

logger = logging.getLogger(__name__)

# Maximum tool-calling iterations to prevent infinite loops
MAX_TOOL_ITERATIONS = 5


class AgentCore:
    """
    The main agent orchestrator — receives messages and produces responses.

    This class ties together all subsystems:
    - Memory (short-term, working, long-term)
    - RAG (retriever for semantic search)
    - Planner (task decomposition)
    - Tools (MCP client for external actions)
    - LLM (GPT-4o-mini for reasoning and generation)

    Attributes:
        openai:       OpenAI client for LLM calls.
        memory:       Long-term memory manager (file-backed).
        short_term:   Short-term conversational memory (in-memory).
        working:      Working memory for ad-hoc session notes.
        retriever:    RAG retriever for semantic search.
        planner:      Task planner for multi-step decomposition.
        tools:        MCP tool client for external integrations.
    """

    def __init__(
        self,
        memory_manager: Optional[MemoryManager] = None,
        retriever: Optional[MessageRetriever] = None,
    ):
        """
        Initialize the agent with all subsystems.

        Args:
            memory_manager: Override for testing. Defaults to new MemoryManager.
            retriever:      Override for testing. Defaults to new MessageRetriever.

        WHY DEPENDENCY INJECTION:
            Allowing overrides makes the agent testable. In tests, we can
            inject mocks for memory, retriever, and tools without touching
            real files or APIs.
        """
        self.openai = OpenAI(api_key=settings.OPENAI_API_KEY)

        # Memory subsystems
        self.memory = memory_manager or MemoryManager()
        self.short_term = ShortTermMemory()
        self.working = WorkingMemory()

        # RAG subsystem
        self.retriever = retriever or MessageRetriever()

        # Planning and tools
        self.planner = TaskPlanner()
        self.tools = MCPToolClient()

        logger.info("AgentCore initialized with all subsystems")

    async def process_message(
        self,
        message: str,
        conversation_id: str,
        user_id: str,
        channel_id: Optional[str] = None,
        is_dm: bool = False,
        thread_ts: Optional[str] = None,
    ) -> str:
        """
        Main entry point: process a user message and generate a response.

        Args:
            message:         The user's message text.
            conversation_id: Unique ID for this conversation thread.
            user_id:         Slack user ID of the sender.
            channel_id:      Slack channel ID (None for DMs).
            is_dm:           Whether this is a direct message (1:1).
            thread_ts:       Thread timestamp for threaded replies.

        Returns:
            The agent's response text.

        FLOW:
            1. Store message in short-term memory
            2. Assemble context (memory + history + working notes)
            3. Decide if RAG is needed
            4. If complex, create a plan
            5. Call LLM with assembled context
            6. Handle tool calls if any
            7. Check for memory write requests
            8. Return the final response
        """
        logger.info(
            f"Processing message from {user_id} in {conversation_id}: "
            f"'{message[:80]}...'"
        )

        # ── Step 1: Store in short-term memory ────────────────────────
        self.short_term.add_message(
            conversation_id=conversation_id,
            role="user",
            content=message,
            metadata={"user_id": user_id, "channel_id": channel_id},
        )

        # ── Step 2: Assemble context ─────────────────────────────────
        # Memory context (long-term) — only in DMs
        memory_ctx = self.memory.assemble_memory_context(is_dm=is_dm)

        # Build system prompt with memory context
        system_prompt = SystemPrompts.agent_system_prompt(**memory_ctx)

        # Conversation history (short-term)
        conversation_history = self.short_term.get_history(conversation_id)

        # Working memory notes
        working_notes = self.working.get_notes_as_context(conversation_id)
        if working_notes:
            system_prompt += f"\n\n## Working Notes\n{working_notes}"

        # ── Step 3: RAG decision ──────────────────────────────────────
        rag_context = await self._maybe_retrieve_rag_context(
            message, channel_id
        )
        if rag_context:
            system_prompt += f"\n\n## Retrieved Knowledge Base Context\n{rag_context}"

        # ── Step 4: Plan if complex ───────────────────────────────────
        if self.planner.is_complex_request(message):
            plan = self.planner.create_plan(
                user_request=message,
                available_tools=self.tools.get_available_tool_names(),
                context=working_notes,
            )
            if plan:
                plan_text = self.planner.explain_plan(plan)
                self.working.add_note(conversation_id, f"Execution plan: {plan_text}")
                # Add plan as context for the LLM
                system_prompt += f"\n\n## Execution Plan\n{plan_text}"

        # ── Step 5-6: Call LLM with tool support ──────────────────────
        response_text = await self._call_llm_with_tools(
            system_prompt=system_prompt,
            conversation_history=conversation_history,
            conversation_id=conversation_id,
        )

        # ── Step 7: Check for memory write requests ───────────────────
        await self._handle_memory_writes(message, response_text, conversation_id, is_dm)

        # ── Step 8: Store response and return ─────────────────────────
        self.short_term.add_message(
            conversation_id=conversation_id,
            role="assistant",
            content=response_text,
        )

        return response_text

    async def _maybe_retrieve_rag_context(
        self,
        message: str,
        channel_id: Optional[str],
    ) -> str:
        """
        Decide whether to perform RAG retrieval and do it if needed.

        Args:
            message:    The user's message.
            channel_id: Current channel (for scoped retrieval).

        Returns:
            Formatted RAG context string, or empty string if not needed.

        DECISION LOGIC:
            We ask the LLM (cheap, fast call) whether this query would
            benefit from searching historical messages. This saves expensive
            vector search calls for queries that don't need them.
        """
        # Quick LLM call to decide if RAG is needed
        try:
            decision_response = self.openai.chat.completions.create(
                model=settings.LLM_MODEL,
                temperature=0,
                max_tokens=20,
                messages=[
                    {
                        "role": "system",
                        "content": SystemPrompts.rag_decision_prompt(message),
                    },
                    {"role": "user", "content": message},
                ],
            )
            decision = decision_response.choices[0].message.content.strip()
        except Exception as e:
            logger.error(f"RAG decision call failed: {e}")
            return ""

        if "RAG_NOT_NEEDED" in decision:
            logger.debug("RAG not needed for this query")
            return ""

        # Perform RAG retrieval
        logger.info("RAG retrieval triggered")
        results = self.retriever.search(
            query=message,
            channel_id=channel_id,
        )
        return self.retriever.format_results_as_context(results)

    async def _call_llm_with_tools(
        self,
        system_prompt: str,
        conversation_history: list[dict],
        conversation_id: str,
    ) -> str:
        """
        Call the LLM with tool-calling support, looping until a text response.

        Args:
            system_prompt:        The assembled system prompt.
            conversation_history: List of conversation messages.
            conversation_id:      For working memory updates during tool calls.

        Returns:
            The LLM's final text response.

        TOOL CALLING LOOP:
            1. Send messages to LLM with tool definitions.
            2. If LLM returns a tool call → execute the tool → feed result back.
            3. Repeat until LLM returns a text response (or max iterations).

        WHY MAX ITERATIONS:
            Without a cap, a confused LLM could call tools forever. 5 iterations
            is generous enough for complex tasks but prevents runaway loops.
        """
        messages = [{"role": "system", "content": system_prompt}] + conversation_history
        tool_definitions = self.tools.get_tool_definitions_for_llm()

        for iteration in range(MAX_TOOL_ITERATIONS):
            try:
                response = self.openai.chat.completions.create(
                    model=settings.LLM_MODEL,
                    temperature=settings.LLM_TEMPERATURE,
                    max_tokens=settings.LLM_MAX_TOKENS,
                    messages=messages,
                    tools=tool_definitions if tool_definitions else None,
                )
            except Exception as e:
                logger.error(f"LLM call failed: {e}")
                return "I'm sorry, I encountered an error processing your request. Please try again."

            choice = response.choices[0]

            # If the LLM wants to call a tool
            if choice.finish_reason == "tool_calls" and choice.message.tool_calls:
                # Add the assistant's message (with tool calls) to the conversation
                messages.append(choice.message.model_dump())

                for tool_call in choice.message.tool_calls:
                    tool_name = tool_call.function.name
                    try:
                        tool_args = json.loads(tool_call.function.arguments)
                    except json.JSONDecodeError:
                        tool_args = {}

                    logger.info(f"Tool call: {tool_name}({tool_args})")

                    # Check if confirmation is needed
                    if self.tools.requires_confirmation(tool_name):
                        # For now, we add a note and let the LLM handle confirmation
                        self.working.add_note(
                            conversation_id,
                            f"Pending confirmation: {tool_name} with {tool_args}",
                        )

                    # Execute the tool
                    result = await self.tools.call_tool(tool_name, tool_args)

                    # Add tool result to messages
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": json.dumps(result),
                    })

                continue  # Loop back for the next LLM call

            # LLM returned a text response — we're done
            return choice.message.content or "I processed your request but have no additional output."

        # Max iterations reached
        logger.warning("Max tool iterations reached")
        return "I've been working on your request but it's taking longer than expected. Could you simplify or rephrase?"

    async def _handle_memory_writes(
        self,
        user_message: str,
        agent_response: str,
        conversation_id: str,
        is_dm: bool,
    ) -> None:
        """
        Check if the user asked to remember something and write to memory.

        Args:
            user_message:    The user's original message.
            agent_response:  The agent's response.
            conversation_id: Current conversation ID.
            is_dm:           Whether this is a DM context.

        WRITE DISCIPLINE:
            We look for explicit memory triggers: "remember", "save",
            "note this", "keep track of". Only when these are present
            do we write to long-term memory.

        WHY NOT ALWAYS WRITE:
            1. Memory files grow over time and consume context tokens.
            2. Users may say things they don't want persisted.
            3. The constraint forces explicit consent for data persistence.
        """
        lower_msg = user_message.lower()
        memory_triggers = [
            "remember", "save this", "note this", "keep track",
            "don't forget", "store this", "memorize",
        ]

        should_write = any(trigger in lower_msg for trigger in memory_triggers)

        if not should_write:
            return

        if not is_dm:
            logger.debug("Memory write skipped — not in DM context")
            return

        # Write to memory.md
        self.memory.append_memory(
            f"User requested to remember: {user_message}\n"
            f"Context: {agent_response[:200]}"
        )

        # Log to daily archive
        self.memory.log_daily_event(
            f"Memory saved: {user_message[:100]}"
        )

        logger.info(f"Wrote to long-term memory for conversation {conversation_id}")

    async def handle_mention(
        self,
        message: str,
        mentioned_by: str,
        channel_id: str,
        thread_ts: Optional[str] = None,
        user_id: str = "",
    ) -> str:
        """
        Handle when the bot user is mentioned in a channel.

        Args:
            message:      The message text containing the mention.
            mentioned_by: User ID of the person who mentioned.
            channel_id:   Channel where the mention occurred.
            thread_ts:    Thread timestamp for threaded replies.
            user_id:      The bot user's ID (to strip from message).

        Returns:
            Response text to post in the channel/thread.

        BEHAVIOR:
            1. Generate a formal acknowledgment reply.
            2. Schedule a reminder if the user hasn't replied within a timeframe.
            3. Process the actual request if one was included.
        """
        # Strip the bot mention from the message
        clean_message = message.replace(f"<@{user_id}>", "").strip()

        if not clean_message:
            return "Hello! How can I help you? Feel free to ask me anything."

        # Process as a regular message in the channel context
        conversation_id = f"{channel_id}:{thread_ts}" if thread_ts else channel_id
        response = await self.process_message(
            message=clean_message,
            conversation_id=conversation_id,
            user_id=mentioned_by,
            channel_id=channel_id,
            is_dm=False,
            thread_ts=thread_ts,
        )

        # Log the mention for reminder tracking
        self.memory.log_daily_event(
            f"Mentioned by <@{mentioned_by}> in #{channel_id}: {clean_message[:80]}"
        )

        return response

    async def generate_welcome_message(
        self,
        user_name: str,
        channel_name: str,
    ) -> str:
        """
        Generate a welcome message for a new channel member.

        Args:
            user_name:    Display name of the new member.
            channel_name: Name of the channel they joined.

        Returns:
            A formal, welcoming message string.
        """
        prompt = SystemPrompts.welcome_message_prompt(user_name, channel_name)
        try:
            response = self.openai.chat.completions.create(
                model=settings.LLM_MODEL,
                temperature=0.7,  # Slightly higher for more natural welcome messages
                max_tokens=300,
                messages=[
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": "Generate the welcome message."},
                ],
            )
            return response.choices[0].message.content
        except Exception as e:
            logger.error(f"Welcome message generation failed: {e}")
            return (
                f"Welcome to #{channel_name}, {user_name}! "
                f"We're glad to have you here. Feel free to introduce yourself!"
            )

    async def summarize_channel(
        self,
        channel_name: str,
        messages: list[dict],
    ) -> str:
        """
        Summarize messages from a channel.

        Args:
            channel_name: The channel being summarized.
            messages:     List of Slack message dicts.

        Returns:
            A structured summary string.
        """
        if not messages:
            return f"No messages found in #{channel_name} for the requested period."

        # Format messages for the LLM
        formatted = []
        for msg in messages:
            user = msg.get("user", "unknown")
            text = msg.get("text", "")
            formatted.append(f"@{user}: {text}")

        messages_text = "\n".join(formatted)
        prompt = SystemPrompts.summarization_prompt(channel_name, len(messages))

        try:
            response = self.openai.chat.completions.create(
                model=settings.LLM_MODEL,
                temperature=settings.LLM_TEMPERATURE,
                max_tokens=settings.LLM_MAX_TOKENS,
                messages=[
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": messages_text},
                ],
            )
            return response.choices[0].message.content
        except Exception as e:
            logger.error(f"Channel summarization failed: {e}")
            return f"I encountered an error summarizing #{channel_name}. Please try again."

    async def scan_for_issues(
        self,
        channel_name: str,
        messages: list[dict],
    ) -> list[dict]:
        """
        Scan channel messages for issues and return structured results.

        Args:
            channel_name: The channel to scan.
            messages:     List of Slack message dicts.

        Returns:
            List of issue dicts with title, description, severity.
        """
        if not messages:
            return []

        formatted = "\n".join(
            f"@{msg.get('user', 'unknown')}: {msg.get('text', '')}"
            for msg in messages
        )

        prompt = SystemPrompts.issue_scanner_prompt(channel_name)

        try:
            response = self.openai.chat.completions.create(
                model=settings.LLM_MODEL,
                temperature=0.2,
                max_tokens=2000,
                messages=[
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": formatted},
                ],
                response_format={"type": "json_object"},
            )
            result = json.loads(response.choices[0].message.content)
            return result.get("issues", [])
        except Exception as e:
            logger.error(f"Issue scanning failed: {e}")
            return []
