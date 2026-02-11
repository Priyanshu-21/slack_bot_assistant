"""
Memory Manager — The "Librarian"
=================================
WHY THIS FILE EXISTS:
    The memory manager is the single gateway to all long-term memory operations.
    Think of it as a librarian: it knows where every file is, enforces access
    rules, and ensures data integrity.

DESIGN DECISIONS:
    1. All memory is stored as Markdown files — human-readable, version-controllable,
       and trivially parseable.
    2. Reads and writes go through this manager so we can enforce rules like
       "don't read memory.md in group contexts" in one place.
    3. Daily archive files (memory_YYYY-MM-DD.md) provide a temporal audit trail
       without bloating the main memory files.

MEMORY FILE RESPONSIBILITIES:
    - memory.md     : 1:1 user context — daily tasks, conversation summaries
    - tools.md      : Registry of available MCP tools and their configuration
    - user.md       : User preferences, tone settings, channel access
    - heartbeat.md  : Scheduled cron jobs and their configurations
    - archive/      : Daily snapshot logs of events and preferences
"""

import os
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from config.settings import settings

logger = logging.getLogger(__name__)


class MemoryManager:
    """
    The Librarian — Manages all long-term memory read/write operations.

    This class provides a clean API for the agent to interact with the
    file-backed memory system without worrying about file paths or
    formatting details.

    Attributes:
        memory_dir: Path to the memory directory containing all .md files.
    """

    def __init__(self, memory_dir: Optional[str] = None):
        """
        Initialize the memory manager.

        Args:
            memory_dir: Override path for the memory directory.
                        Defaults to settings.MEMORY_DIR.

        WHY INJECTABLE:
            Allowing memory_dir to be overridden makes testing easy —
            we can point to a temp directory in unit tests.
        """
        self.memory_dir = Path(memory_dir or settings.MEMORY_DIR)
        self._ensure_directory_structure()

    def _ensure_directory_structure(self) -> None:
        """
        Create the memory directory and required files if they don't exist.

        WHY:
            First-run experience should be seamless. The app should create
            its own data directories rather than failing with FileNotFoundError.
        """
        self.memory_dir.mkdir(parents=True, exist_ok=True)
        (self.memory_dir / "archive").mkdir(exist_ok=True)

        # Create default files if they don't exist
        defaults = {
            "memory.md": "# Agent Memory\n\n*No memories stored yet.*\n",
            "tools.md": "# Available Tools & MCP Servers\n\n*No tools configured yet.*\n",
            "user.md": "# User Preferences\n\n*No preferences stored yet.*\n",
            "heartbeat.md": "# Scheduled Tasks (Heartbeat/Cron)\n\n*No schedules configured yet.*\n",
        }
        for filename, default_content in defaults.items():
            filepath = self.memory_dir / filename
            if not filepath.exists():
                filepath.write_text(default_content, encoding="utf-8")
                logger.info(f"Created default memory file: {filepath}")

    # ─── READ OPERATIONS ──────────────────────────────────────────────

    def read_memory(self, is_dm: bool = True) -> str:
        """
        Read the main memory file (memory.md).

        Args:
            is_dm: Whether this is a 1:1 direct message context.

        Returns:
            Contents of memory.md, or empty string if in group context.

        WHY THE is_dm CHECK:
            memory.md contains private 1:1 user context. Reading it in a
            group/shared channel would leak personal information. This
            architectural decision is enforced here at the read layer.
        """
        if not is_dm:
            logger.debug("Skipping memory.md read — not a DM context")
            return ""
        return self._read_file("memory.md")

    def read_tools(self) -> str:
        """Read the tools registry (tools.md)."""
        return self._read_file("tools.md")

    def read_user_preferences(self) -> str:
        """Read user preferences (user.md)."""
        return self._read_file("user.md")

    def read_heartbeat(self) -> str:
        """Read scheduled tasks (heartbeat.md)."""
        return self._read_file("heartbeat.md")

    def read_daily_log(self, date: Optional[str] = None) -> str:
        """
        Read a daily archive log.

        Args:
            date: Date string in YYYY-MM-DD format. Defaults to today.

        Returns:
            Contents of the daily log, or empty string if it doesn't exist.
        """
        if date is None:
            date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        return self._read_file(f"archive/memory_{date}.md")

    def _read_file(self, filename: str) -> str:
        """
        Internal helper to read a file from the memory directory.

        Args:
            filename: Relative path within the memory directory.

        Returns:
            File contents as a string, or empty string if file doesn't exist.
        """
        filepath = self.memory_dir / filename
        try:
            if filepath.exists():
                return filepath.read_text(encoding="utf-8")
            return ""
        except Exception as e:
            logger.error(f"Failed to read memory file {filepath}: {e}")
            return ""

    # ─── WRITE OPERATIONS ─────────────────────────────────────────────

    def write_memory(self, content: str) -> bool:
        """
        Overwrite the main memory file.

        Args:
            content: New content for memory.md.

        Returns:
            True if write succeeded, False otherwise.

        CAUTION:
            This overwrites the entire file. For appending, use append_memory().
        """
        return self._write_file("memory.md", content)

    def append_memory(self, entry: str) -> bool:
        """
        Append an entry to memory.md.

        Args:
            entry: Text to append (will be prefixed with a timestamp).

        Returns:
            True if write succeeded, False otherwise.

        WHY TIMESTAMPED:
            Timestamps create a chronological trail in the memory file,
            making it easier to prune old entries or understand when
            something was learned.
        """
        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        formatted_entry = f"\n\n## [{timestamp}]\n{entry}"
        return self._append_file("memory.md", formatted_entry)

    def update_tools(self, content: str) -> bool:
        """Update the tools registry file."""
        return self._write_file("tools.md", content)

    def update_user_preferences(self, content: str) -> bool:
        """Update user preferences file."""
        return self._write_file("user.md", content)

    def update_heartbeat(self, content: str) -> bool:
        """Update the heartbeat/cron schedule file."""
        return self._write_file("heartbeat.md", content)

    def append_heartbeat_schedule(self, schedule_entry: str) -> bool:
        """
        Append a new schedule entry to heartbeat.md.

        Args:
            schedule_entry: The schedule definition to add.

        Returns:
            True if write succeeded, False otherwise.
        """
        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        formatted = f"\n\n### Schedule Added [{timestamp}]\n{schedule_entry}"
        return self._append_file("heartbeat.md", formatted)

    def log_daily_event(self, event: str) -> bool:
        """
        Append an event to today's daily archive log.

        Args:
            event: The event or preference to log.

        Returns:
            True if write succeeded.

        WHY DAILY LOGS:
            Daily logs capture raw events and preferences without cluttering
            the main memory.md. They serve as an audit trail and can be
            used to reconstruct context for any given day.
        """
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        filename = f"archive/memory_{today}.md"
        timestamp = datetime.now(timezone.utc).strftime("%H:%M UTC")

        # Create the daily file with a header if it doesn't exist
        filepath = self.memory_dir / filename
        if not filepath.exists():
            header = f"# Daily Log — {today}\n\n"
            self._write_file(filename, header)

        formatted = f"\n- **[{timestamp}]** {event}"
        return self._append_file(filename, formatted)

    # ─── HEARTBEAT SCHEDULE PARSING ───────────────────────────────────

    def get_active_schedules(self) -> list[dict]:
        """
        Parse heartbeat.md and return active schedule definitions.

        Returns:
            List of schedule dictionaries with keys:
            - name: Schedule identifier
            - cron: Cron expression or time specification
            - action: What to do when triggered
            - channel: Target Slack channel (optional)
            - enabled: Whether the schedule is active

        WHY PARSE FROM MARKDOWN:
            Keeping schedules in a human-readable markdown file means users
            can manually edit them, and the agent can explain what's scheduled
            in natural language by just reading the file.
        """
        content = self.read_heartbeat()
        schedules = []

        if not content or "No schedules configured" in content:
            return schedules

        current_schedule = {}
        for line in content.split("\n"):
            line = line.strip()
            if line.startswith("### Schedule"):
                if current_schedule:
                    schedules.append(current_schedule)
                current_schedule = {"enabled": True}
            elif line.startswith("- **Name**:"):
                current_schedule["name"] = line.split(":", 1)[1].strip()
            elif line.startswith("- **Cron**:") or line.startswith("- **Time**:"):
                current_schedule["cron"] = line.split(":", 1)[1].strip()
            elif line.startswith("- **Action**:"):
                current_schedule["action"] = line.split(":", 1)[1].strip()
            elif line.startswith("- **Channel**:"):
                current_schedule["channel"] = line.split(":", 1)[1].strip()
            elif line.startswith("- **Enabled**:"):
                current_schedule["enabled"] = "true" in line.lower()

        if current_schedule and "name" in current_schedule:
            schedules.append(current_schedule)

        return schedules

    # ─── INTERNAL HELPERS ─────────────────────────────────────────────

    def _write_file(self, filename: str, content: str) -> bool:
        """Write content to a file in the memory directory (overwrite)."""
        filepath = self.memory_dir / filename
        try:
            filepath.parent.mkdir(parents=True, exist_ok=True)
            filepath.write_text(content, encoding="utf-8")
            logger.info(f"Wrote memory file: {filepath}")
            return True
        except Exception as e:
            logger.error(f"Failed to write memory file {filepath}: {e}")
            return False

    def _append_file(self, filename: str, content: str) -> bool:
        """Append content to a file in the memory directory."""
        filepath = self.memory_dir / filename
        try:
            filepath.parent.mkdir(parents=True, exist_ok=True)
            with open(filepath, "a", encoding="utf-8") as f:
                f.write(content)
            logger.debug(f"Appended to memory file: {filepath}")
            return True
        except Exception as e:
            logger.error(f"Failed to append to memory file {filepath}: {e}")
            return False

    # ─── CONTEXT ASSEMBLY ─────────────────────────────────────────────

    def assemble_memory_context(self, is_dm: bool = True) -> dict[str, str]:
        """
        Assemble all relevant memory context for the agent's system prompt.

        Args:
            is_dm: Whether the current context is a direct message.

        Returns:
            Dictionary with keys matching SystemPrompts.agent_system_prompt() args:
            - memory_context
            - tools_context
            - user_context

        WHY A SINGLE METHOD:
            The agent needs memory context assembled in a specific format.
            Doing it here means the agent code doesn't need to know about
            individual memory files — it just calls assemble_memory_context()
            and gets everything it needs.
        """
        return {
            "memory_context": self.read_memory(is_dm=is_dm),
            "tools_context": self.read_tools(),
            "user_context": self.read_user_preferences(),
        }
