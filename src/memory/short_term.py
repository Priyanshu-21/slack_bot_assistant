"""
Short-Term & Working Memory
============================
WHY THIS FILE EXISTS:
    The LLM has a finite context window. We can't send every message ever
    exchanged. Short-term memory manages the sliding window of recent
    conversation, while working memory holds ephemeral notes for the
    current session.

DESIGN DECISIONS:
    1. In-memory storage (dict) — no persistence needed since these are
       ephemeral by definition.
    2. Per-conversation isolation — each channel/DM thread gets its own
       memory buffer, preventing cross-contamination.
    3. Automatic pruning — when the buffer exceeds the limit, oldest
       messages are summarized and compressed.

ABLATION NOTE:
    Try setting CONVERSATION_HISTORY_LIMIT to 5 vs 50 and observe how
    the agent's ability to reference earlier parts of the conversation
    changes. This directly demonstrates the context window trade-off.
"""

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional
from datetime import datetime, timezone

from config.settings import settings

logger = logging.getLogger(__name__)


@dataclass
class Message:
    """
    A single message in the conversation history.

    WHY A DATACLASS:
        Structured messages are easier to serialize, filter, and summarize
        than raw strings. The role field enables the LLM to understand
        the conversation flow (user vs assistant vs system).
    """
    role: str           # "user", "assistant", or "system"
    content: str        # The message text
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    metadata: dict = field(default_factory=dict)  # Channel, user_id, thread_ts, etc.


class ShortTermMemory:
    """
    Manages the current conversation context (sliding window).

    This is the "what we're talking about right now" memory. It stores
    the most recent messages for each conversation and automatically
    prunes when the limit is exceeded.

    Architecture:
        conversations = {
            "conversation_id": [Message, Message, ...]
        }

    The conversation_id is typically:
        - For DMs: user_id
        - For channels: channel_id
        - For threads: channel_id + thread_ts
    """

    def __init__(self, max_messages: Optional[int] = None):
        """
        Args:
            max_messages: Maximum messages to keep per conversation.
                          Defaults to settings.CONVERSATION_HISTORY_LIMIT.
        """
        self.max_messages = max_messages or settings.CONVERSATION_HISTORY_LIMIT
        self._conversations: dict[str, list[Message]] = defaultdict(list)
        self._summaries: dict[str, str] = {}  # Compressed summaries of pruned messages

    def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        metadata: Optional[dict] = None,
    ) -> None:
        """
        Add a message to a conversation's short-term memory.

        Args:
            conversation_id: Unique identifier for the conversation.
            role: "user", "assistant", or "system".
            content: The message text.
            metadata: Optional dict with extra info (user_id, channel, etc.)

        WHY WE PRUNE:
            Each message adds ~100-500 tokens to the context. At 20 messages,
            that's up to 10,000 tokens — nearly a third of our budget.
            Pruning keeps context manageable while preserving recent context.
        """
        message = Message(
            role=role,
            content=content,
            metadata=metadata or {},
        )
        self._conversations[conversation_id].append(message)

        # Prune if over limit
        if len(self._conversations[conversation_id]) > self.max_messages:
            self._prune(conversation_id)

    def get_history(self, conversation_id: str) -> list[dict]:
        """
        Get the conversation history formatted for the LLM.

        Args:
            conversation_id: The conversation to retrieve.

        Returns:
            List of dicts with 'role' and 'content' keys, matching
            the OpenAI ChatCompletion message format.

        WHY THIS FORMAT:
            OpenAI's API expects messages as [{"role": "...", "content": "..."}].
            By returning this format directly, the agent can pass it straight
            to the LLM without transformation.
        """
        messages = []

        # Include summary of pruned messages if available
        if conversation_id in self._summaries:
            messages.append({
                "role": "system",
                "content": f"[Summary of earlier conversation]: {self._summaries[conversation_id]}",
            })

        # Add recent messages
        for msg in self._conversations.get(conversation_id, []):
            messages.append({
                "role": msg.role,
                "content": msg.content,
            })

        return messages

    def get_last_n_messages(self, conversation_id: str, n: int = 5) -> list[dict]:
        """
        Get only the last N messages from a conversation.

        Args:
            conversation_id: The conversation to retrieve.
            n: Number of recent messages to return.

        Returns:
            List of message dicts (most recent N).

        WHY THIS METHOD:
            Sometimes we only need recent context (e.g., for a quick tool
            decision). Loading the full history would waste tokens.
        """
        messages = self._conversations.get(conversation_id, [])
        recent = messages[-n:] if len(messages) > n else messages
        return [{"role": m.role, "content": m.content} for m in recent]

    def clear_conversation(self, conversation_id: str) -> None:
        """
        Clear all messages for a conversation.

        Args:
            conversation_id: The conversation to clear.

        WHEN TO USE:
            When a user explicitly ends a session or says "forget this conversation".
        """
        self._conversations.pop(conversation_id, None)
        self._summaries.pop(conversation_id, None)
        logger.info(f"Cleared short-term memory for conversation: {conversation_id}")

    def _prune(self, conversation_id: str) -> None:
        """
        Remove oldest messages and create a compressed summary.

        WHY SUMMARIZE INSTEAD OF JUST DROPPING:
            Dropping old messages means losing context entirely. Summarizing
            preserves the gist in a fraction of the tokens. This is a key
            strategy for managing finite context windows.
        """
        messages = self._conversations[conversation_id]
        # Keep the most recent messages, summarize the rest
        cutoff = len(messages) - self.max_messages + 5  # Keep 5 fewer than max to avoid constant pruning
        old_messages = messages[:cutoff]
        self._conversations[conversation_id] = messages[cutoff:]

        # Create a simple summary of pruned messages
        summary_parts = []
        for msg in old_messages:
            summary_parts.append(f"{msg.role}: {msg.content[:100]}...")
        summary = " | ".join(summary_parts)

        # Merge with existing summary if present
        if conversation_id in self._summaries:
            self._summaries[conversation_id] = (
                self._summaries[conversation_id][:500] + " ... " + summary[:500]
            )
        else:
            self._summaries[conversation_id] = summary[:1000]

        logger.debug(
            f"Pruned {len(old_messages)} messages from conversation {conversation_id}"
        )


class WorkingMemory:
    """
    Ad-hoc notes within the current conversation session.

    Working memory is like a scratchpad — the agent can jot down intermediate
    results, extracted entities, or temporary state that's useful during the
    current interaction but shouldn't persist.

    KEY PROPERTY:
        Working memory is NOT persistent. It's cleared when the conversation
        ends or the application restarts. This keeps the context lean.

    Examples of working memory usage:
        - "User wants to summarize #engineering and #design" (extracted intent)
        - "Found 3 issues in the channel scan" (intermediate result)
        - "Draft email pending user confirmation" (pending action state)
    """

    def __init__(self, max_notes: Optional[int] = None):
        """
        Args:
            max_notes: Max notes per conversation. Defaults to settings.WORKING_MEMORY_LIMIT.
        """
        self.max_notes = max_notes or settings.WORKING_MEMORY_LIMIT
        self._notes: dict[str, list[str]] = defaultdict(list)

    def add_note(self, conversation_id: str, note: str) -> None:
        """
        Add a working note for the current conversation.

        Args:
            conversation_id: The conversation this note belongs to.
            note: The note text.

        If the limit is exceeded, the oldest note is removed (FIFO).
        """
        self._notes[conversation_id].append(note)
        if len(self._notes[conversation_id]) > self.max_notes:
            removed = self._notes[conversation_id].pop(0)
            logger.debug(f"Working memory overflow — removed oldest note: {removed[:50]}...")

    def get_notes(self, conversation_id: str) -> list[str]:
        """Get all working notes for a conversation."""
        return self._notes.get(conversation_id, [])

    def get_notes_as_context(self, conversation_id: str) -> str:
        """
        Get working notes formatted as a context string for the LLM.

        Returns:
            Formatted string of notes, or empty string if none exist.
        """
        notes = self.get_notes(conversation_id)
        if not notes:
            return ""
        formatted = "\n".join(f"- {note}" for note in notes)
        return f"[Working Notes]\n{formatted}"

    def clear_notes(self, conversation_id: str) -> None:
        """Clear all working notes for a conversation."""
        self._notes.pop(conversation_id, None)

    def clear_all(self) -> None:
        """Clear all working memory across all conversations."""
        self._notes.clear()
        logger.info("Cleared all working memory")
