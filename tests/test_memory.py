"""
Memory System Tests
====================
Tests for both the long-term memory manager and short-term memory.

ABLATION STUDY IDEAS:
    1. Test with memory disabled — how does the agent perform without
       any persistent context?
    2. Test with pruning disabled — what happens when short-term memory
       grows unbounded?
    3. Test with daily logs disabled — can the system still function
       without the audit trail?
"""

import os
import tempfile
import pytest

from src.memory.manager import MemoryManager
from src.memory.short_term import ShortTermMemory, WorkingMemory


class TestMemoryManager:
    """Tests for the long-term file-backed memory manager."""

    def setup_method(self):
        """Create a temp directory for isolated memory tests."""
        self.temp_dir = tempfile.mkdtemp()
        self.manager = MemoryManager(memory_dir=self.temp_dir)

    def test_initialization_creates_default_files(self):
        """
        WHAT: Verify that initialization creates all required memory files.
        WHY:  First-run experience should be seamless — no manual setup needed.
        """
        assert os.path.exists(os.path.join(self.temp_dir, "memory.md"))
        assert os.path.exists(os.path.join(self.temp_dir, "tools.md"))
        assert os.path.exists(os.path.join(self.temp_dir, "user.md"))
        assert os.path.exists(os.path.join(self.temp_dir, "heartbeat.md"))
        assert os.path.isdir(os.path.join(self.temp_dir, "archive"))

    def test_read_memory_in_dm_context(self):
        """
        WHAT: Verify memory.md is readable in DM (1:1) context.
        WHY:  memory.md contains private user context — must be available in DMs.
        """
        content = self.manager.read_memory(is_dm=True)
        assert content != ""
        assert "Agent Memory" in content

    def test_read_memory_blocked_in_group_context(self):
        """
        WHAT: Verify memory.md returns empty in group/channel context.
        WHY:  Privacy rule — private 1:1 context must not leak to group channels.

        ABLATION: Remove this check and observe how private info could
        accidentally appear in group conversations.
        """
        content = self.manager.read_memory(is_dm=False)
        assert content == ""

    def test_append_memory(self):
        """
        WHAT: Verify appending to memory.md adds timestamped entries.
        WHY:  The agent needs to write memories when the user asks to remember.
        """
        self.manager.append_memory("User prefers formal responses")
        content = self.manager.read_memory(is_dm=True)
        assert "User prefers formal responses" in content
        assert "UTC" in content  # Timestamp should be present

    def test_daily_log(self):
        """
        WHAT: Verify daily archive logs are created and appended correctly.
        WHY:  Daily logs provide an audit trail without cluttering memory.md.
        """
        self.manager.log_daily_event("Bot was mentioned in #engineering")
        log = self.manager.read_daily_log()
        assert "Bot was mentioned in #engineering" in log

    def test_heartbeat_schedule_parsing(self):
        """
        WHAT: Verify heartbeat.md schedule parsing works correctly.
        WHY:  The heartbeat system depends on correct parsing to run cron jobs.
        """
        schedule_content = """# Scheduled Tasks

### Schedule: Jira Daily
- **Name**: Daily Jira Check
- **Cron**: 09:00 UTC daily
- **Action**: Check Jira tickets assigned to user
- **Channel**: #general
- **Enabled**: true
"""
        self.manager.update_heartbeat(schedule_content)
        schedules = self.manager.get_active_schedules()
        assert len(schedules) == 1
        assert schedules[0]["name"] == "Daily Jira Check"
        assert schedules[0]["enabled"] is True

    def test_assemble_memory_context(self):
        """
        WHAT: Verify context assembly returns all memory components.
        WHY:  The agent needs a complete context dict for prompt construction.
        """
        context = self.manager.assemble_memory_context(is_dm=True)
        assert "memory_context" in context
        assert "tools_context" in context
        assert "user_context" in context


class TestShortTermMemory:
    """Tests for the in-memory conversation buffer."""

    def setup_method(self):
        """Create a fresh short-term memory with a small limit for testing."""
        self.stm = ShortTermMemory(max_messages=5)

    def test_add_and_retrieve_messages(self):
        """
        WHAT: Verify messages can be stored and retrieved.
        WHY:  Core functionality — the agent needs conversation history.
        """
        self.stm.add_message("conv1", "user", "Hello!")
        self.stm.add_message("conv1", "assistant", "Hi there!")

        history = self.stm.get_history("conv1")
        assert len(history) == 2
        assert history[0]["role"] == "user"
        assert history[1]["role"] == "assistant"

    def test_conversation_isolation(self):
        """
        WHAT: Verify conversations don't leak into each other.
        WHY:  Each DM/channel thread must have independent context.
        """
        self.stm.add_message("conv1", "user", "Conversation 1")
        self.stm.add_message("conv2", "user", "Conversation 2")

        h1 = self.stm.get_history("conv1")
        h2 = self.stm.get_history("conv2")

        assert len(h1) == 1
        assert len(h2) == 1
        assert "Conversation 1" in h1[0]["content"]
        assert "Conversation 2" in h2[0]["content"]

    def test_pruning_on_overflow(self):
        """
        WHAT: Verify that excess messages are pruned and summarized.
        WHY:  Without pruning, context grows unbounded and exceeds LLM limits.

        ABLATION: Set max_messages to 1000 and observe memory usage growth.
        This demonstrates why pruning is necessary.
        """
        # Add more messages than the limit
        for i in range(10):
            self.stm.add_message("conv1", "user", f"Message {i}")

        history = self.stm.get_history("conv1")
        # Should have pruned and created a summary
        assert len(history) <= 6  # max_messages(5) + 1 summary message

    def test_clear_conversation(self):
        """
        WHAT: Verify conversation clearing removes all messages.
        WHY:  Users should be able to reset their session.
        """
        self.stm.add_message("conv1", "user", "Hello")
        self.stm.clear_conversation("conv1")
        history = self.stm.get_history("conv1")
        assert len(history) == 0


class TestWorkingMemory:
    """Tests for the ephemeral working memory scratchpad."""

    def setup_method(self):
        """Create a fresh working memory with a small limit."""
        self.wm = WorkingMemory(max_notes=3)

    def test_add_and_retrieve_notes(self):
        """
        WHAT: Verify notes can be added and retrieved.
        WHY:  The agent needs a scratchpad for intermediate results.
        """
        self.wm.add_note("conv1", "User wants to summarize #engineering")
        notes = self.wm.get_notes("conv1")
        assert len(notes) == 1

    def test_note_overflow_removes_oldest(self):
        """
        WHAT: Verify FIFO eviction when notes exceed the limit.
        WHY:  Working memory must stay small to preserve context budget.
        """
        self.wm.add_note("conv1", "Note 1")
        self.wm.add_note("conv1", "Note 2")
        self.wm.add_note("conv1", "Note 3")
        self.wm.add_note("conv1", "Note 4")  # Should evict "Note 1"

        notes = self.wm.get_notes("conv1")
        assert len(notes) == 3
        assert "Note 1" not in notes
        assert "Note 4" in notes

    def test_format_as_context(self):
        """
        WHAT: Verify notes format correctly for LLM context injection.
        WHY:  The formatted output must be clean and parseable by the LLM.
        """
        self.wm.add_note("conv1", "Found 3 issues")
        context = self.wm.get_notes_as_context("conv1")
        assert "[Working Notes]" in context
        assert "Found 3 issues" in context

    def test_empty_context_returns_empty_string(self):
        """
        WHAT: Verify empty working memory returns empty string.
        WHY:  The agent should not inject noise when there are no notes.
        """
        context = self.wm.get_notes_as_context("nonexistent")
        assert context == ""
