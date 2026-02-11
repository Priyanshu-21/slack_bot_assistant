"""
Application Settings
====================
WHY THIS FILE EXISTS:
    Every production application needs a single source of truth for configuration.
    This module loads environment variables and defines constants that control
    the behavior of every subsystem (LLM, Slack, RAG, Memory, Cron).

DESIGN DECISIONS:
    1. We use a frozen dataclass so settings are immutable after initialization.
       This prevents accidental mutation during runtime.
    2. All secrets come from environment variables (.env file), never hardcoded.
    3. Constants like context limits and batch sizes are defined here so they
       can be tuned without touching business logic.

ABLATION NOTE:
    Try changing CONTEXT_WINDOW_LIMIT or RAG_CHUNK_SIZE to observe how the
    agent's response quality changes — this is a key tuning lever.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path
from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Load .env file from the project root (one level above config/)
# ---------------------------------------------------------------------------
load_dotenv(dotenv_path=Path(__file__).resolve().parent.parent / ".env")


@dataclass(frozen=True)
class Settings:
    """
    Immutable application configuration.

    All values are read once at startup. To change a value, update the .env
    file and restart the application.
    """

    # ── Slack Credentials ─────────────────────────────────────────────
    # SLACK_BOT_TOKEN: xoxb-... token with chat:write, channels:history,
    #                  groups:history, im:history, users:read scopes
    # SLACK_APP_TOKEN: xapp-... token for Socket Mode (events, commands)
    # SLACK_SIGNING_SECRET: Used to verify incoming requests from Slack
    SLACK_BOT_TOKEN: str = field(default_factory=lambda: os.getenv("SLACK_BOT_TOKEN", ""))
    SLACK_APP_TOKEN: str = field(default_factory=lambda: os.getenv("SLACK_APP_TOKEN", ""))
    SLACK_SIGNING_SECRET: str = field(default_factory=lambda: os.getenv("SLACK_SIGNING_SECRET", ""))

    # ── OpenAI / LLM Configuration ────────────────────────────────────
    # We use GPT-4o-mini for cost-effective, fast inference.
    # The model_id is pinned to a specific snapshot for reproducibility.
    OPENAI_API_KEY: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    LLM_MODEL: str = "gpt-4o-mini-2024-07-18"
    LLM_TEMPERATURE: float = 0.3          # Low temperature → more deterministic agent
    LLM_MAX_TOKENS: int = 4096            # Max response tokens per LLM call

    # ── Context Window Management ─────────────────────────────────────
    # GPT-4o-mini has 128k token context window. We budget it as follows:
    #   System prompt + memory + tools  ~  4,000 tokens
    #   Conversation history            ~ 12,000 tokens
    #   RAG context                     ~  8,000 tokens
    #   Response                        ~  4,000 tokens
    #   Buffer                          ~  2,000 tokens
    # Total budget per turn:            ~ 30,000 tokens (conservative)
    CONTEXT_WINDOW_LIMIT: int = 30_000    # Soft cap for total context tokens
    CONVERSATION_HISTORY_LIMIT: int = 20  # Max messages in short-term memory
    WORKING_MEMORY_LIMIT: int = 5         # Max ad-hoc notes in working memory

    # ── RAG / Vector Store Configuration ──────────────────────────────
    # ChromaDB is used as the local vector store for channel message indexing.
    # EMBEDDING_MODEL: text-embedding-3-small is cost-effective & accurate.
    RAG_COLLECTION_NAME: str = "slack_messages"
    RAG_CHUNK_SIZE: int = 500             # Characters per chunk
    RAG_CHUNK_OVERLAP: int = 50           # Overlap between chunks for continuity
    RAG_TOP_K: int = 5                    # Number of retrieved chunks per query
    RAG_INDEX_BATCH_SIZE: int = 200       # Messages per background indexing run
    EMBEDDING_MODEL: str = "text-embedding-3-small"

    # ── Memory File Paths ─────────────────────────────────────────────
    # Long-term memory is backed by markdown files on the local filesystem.
    # This keeps sensitive data local and makes it human-readable/editable.
    MEMORY_DIR: str = field(
        default_factory=lambda: str(
            Path(__file__).resolve().parent.parent / "data" / "memory"
        )
    )
    VECTOR_STORE_DIR: str = field(
        default_factory=lambda: str(
            Path(__file__).resolve().parent.parent / "data" / "vector_store"
        )
    )

    # ── Cron / Heartbeat Configuration ────────────────────────────────
    # The heartbeat system runs scheduled tasks (Jira scans, reminders).
    # HEARTBEAT_INTERVAL_SECONDS: How often the scheduler loop checks for due jobs.
    HEARTBEAT_INTERVAL_SECONDS: int = 60  # Check every minute

    # ── MCP Server Endpoints ──────────────────────────────────────────
    # Model Context Protocol servers for external integrations.
    # These are configured per-deployment and stored in tools.md as well.
    GITHUB_MCP_URL: str = field(default_factory=lambda: os.getenv("GITHUB_MCP_URL", ""))
    GMAIL_MCP_URL: str = field(default_factory=lambda: os.getenv("GMAIL_MCP_URL", ""))
    NOTION_MCP_URL: str = field(default_factory=lambda: os.getenv("NOTION_MCP_URL", ""))
    JIRA_MCP_URL: str = field(default_factory=lambda: os.getenv("JIRA_MCP_URL", ""))

    # ── External Service Tokens ───────────────────────────────────────
    GITHUB_TOKEN: str = field(default_factory=lambda: os.getenv("GITHUB_TOKEN", ""))
    NOTION_TOKEN: str = field(default_factory=lambda: os.getenv("NOTION_TOKEN", ""))
    JIRA_API_TOKEN: str = field(default_factory=lambda: os.getenv("JIRA_API_TOKEN", ""))
    JIRA_BASE_URL: str = field(default_factory=lambda: os.getenv("JIRA_BASE_URL", ""))
    JIRA_USER_EMAIL: str = field(default_factory=lambda: os.getenv("JIRA_USER_EMAIL", ""))

    def validate(self) -> list[str]:
        """
        Returns a list of missing critical configuration keys.

        WHY: Fail-fast at startup is better than cryptic errors at runtime.
        This method lets main.py check and exit gracefully if required
        secrets are missing.
        """
        missing = []
        if not self.SLACK_BOT_TOKEN:
            missing.append("SLACK_BOT_TOKEN")
        if not self.SLACK_APP_TOKEN:
            missing.append("SLACK_APP_TOKEN")
        if not self.OPENAI_API_KEY:
            missing.append("OPENAI_API_KEY")
        return missing


# ---------------------------------------------------------------------------
# Singleton instance — import this across the application
# ---------------------------------------------------------------------------
settings = Settings()
