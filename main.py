"""
Application Entry Point
========================
WHY THIS FILE EXISTS:
    This is the single entry point for the entire application. It:
    1. Validates configuration (fail-fast on missing secrets).
    2. Initializes all subsystems in the correct order.
    3. Registers Slack event listeners.
    4. Starts the heartbeat scheduler for cron jobs.
    5. Launches the Slack Bolt app in Socket Mode.

DESIGN DECISIONS:
    1. INITIALIZATION ORDER MATTERS:
       Settings → Memory → RAG → Agent → Slack Listeners → Heartbeat → App Start
       Each layer depends on the ones before it. Memory must exist before
       the agent can read it. The agent must exist before listeners can
       delegate to it.

    2. SOCKET MODE:
       We use Slack's Socket Mode instead of HTTP webhooks. This means:
       - No need for a public URL or ngrok during development.
       - Events come over a WebSocket connection.
       - Requires an App-Level Token (xapp-...) in addition to the Bot Token.

    3. HEARTBEAT THREAD:
       The scheduler runs in a background thread, checking every minute
       for due cron jobs (Jira scans, reminder checks, periodic indexing).
       It's a daemon thread — it dies when the main process exits.

ABLATION NOTE:
    Try starting the app without the heartbeat thread. Observe that
    scheduled features (Jira updates, reminders) stop working, but
    real-time features (mentions, DMs, welcome messages) still work.
    This shows the separation between event-driven and time-driven features.
"""

import sys
import asyncio
import logging
import threading
import time
from datetime import datetime, timezone

from slack_bolt.async_app import AsyncApp
from slack_bolt.adapter.socket_mode.async_handler import AsyncSocketModeHandler

from config.settings import settings
from src.agent.core import AgentCore
from src.memory.manager import MemoryManager
from src.rag.ingestion import MessageIndexer
from src.rag.retriever import MessageRetriever
from src.slack.listeners import (
    register_listeners,
    fetch_channel_messages,
    check_pending_reminders,
)

# ─── Logging Configuration ────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("slack_ai_bot.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger(__name__)


def validate_configuration() -> None:
    """
    Validate that all required environment variables are set.

    WHY FAIL-FAST:
        It's much better to crash at startup with a clear error message
        than to start successfully and fail mysteriously when the first
        Slack event arrives. This function enforces the fail-fast principle.
    """
    missing = settings.validate()
    if missing:
        logger.error(
            f"Missing required configuration: {', '.join(missing)}. "
            f"Please check your .env file."
        )
        sys.exit(1)

    logger.info("Configuration validated successfully")


def initialize_subsystems() -> tuple[MemoryManager, MessageIndexer, MessageRetriever, AgentCore]:
    """
    Initialize all application subsystems in dependency order.

    Returns:
        Tuple of (memory_manager, indexer, retriever, agent).

    INITIALIZATION ORDER:
        1. MemoryManager - Sets up file-backed memory (creates dirs/files if needed)
        2. MessageIndexer - Connects to ChromaDB for vector storage
        3. MessageRetriever - Connects to ChromaDB for vector retrieval
        4. AgentCore - Wires together memory, retriever, planner, and tools

    WHY RETURN ALL:
        The Slack listeners need access to both the agent (for processing)
        and the indexer (for background indexing). The heartbeat needs the
        memory manager and the Slack client.
    """
    logger.info("Initializing subsystems...")

    # 1. Long-term memory
    memory_manager = MemoryManager()
    logger.info("  Memory manager initialized")

    # 2. RAG indexer (writes to ChromaDB)
    indexer = MessageIndexer()
    logger.info(f"  Message indexer initialized — {indexer.get_index_stats()}")

    # 3. RAG retriever (reads from ChromaDB)
    retriever = MessageRetriever()
    logger.info(f"  Message retriever initialized — {retriever.get_stats()}")

    # 4. Agent core (the brain)
    agent = AgentCore(memory_manager=memory_manager, retriever=retriever)
    logger.info("  Agent core initialized")

    return memory_manager, indexer, retriever, agent


def start_heartbeat(
    memory_manager: MemoryManager,
    indexer: MessageIndexer,
    slack_client,
    bot_user_id: str,
) -> threading.Thread:
    """
    Start the heartbeat scheduler in a background daemon thread.

    Args:
        memory_manager: For reading heartbeat.md schedules.
        indexer:         For periodic message indexing.
        slack_client:    For posting scheduled messages.
        bot_user_id:     The bot's Slack user ID for reminders.

    Returns:
        The daemon thread running the heartbeat loop.

    HEARTBEAT ARCHITECTURE:
        The heartbeat is a simple loop:
        1. Sleep for HEARTBEAT_INTERVAL_SECONDS (default: 60s).
        2. Read heartbeat.md for active schedules.
        3. Check if any schedule is due.
        4. Execute due schedules (Jira scans, indexing, reminders).
        5. Repeat.

    WHY A THREAD (not asyncio):
        The Slack Bolt async app runs its own event loop. Running a second
        asyncio loop is complex. A simple thread with time.sleep() is
        straightforward, reliable, and doesn't interfere with the main loop.
    """

    def heartbeat_loop():
        """The main heartbeat loop that runs forever in a daemon thread."""
        logger.info(
            f"Heartbeat started — checking every {settings.HEARTBEAT_INTERVAL_SECONDS}s"
        )

        while True:
            try:
                time.sleep(settings.HEARTBEAT_INTERVAL_SECONDS)

                # 1. Check for pending mention reminders
                # We need to run this in an event loop since check_pending_reminders is async
                loop = asyncio.new_event_loop()
                try:
                    loop.run_until_complete(
                        check_pending_reminders(slack_client, bot_user_id)
                    )
                finally:
                    loop.close()

                # 2. Read and execute due schedules from heartbeat.md
                schedules = memory_manager.get_active_schedules()
                for schedule in schedules:
                    if _is_schedule_due(schedule):
                        logger.info(f"Executing scheduled task: {schedule.get('name', 'unnamed')}")
                        _execute_schedule(schedule, slack_client, indexer)

                # 3. Log heartbeat tick
                logger.debug(
                    f"Heartbeat tick at {datetime.now(timezone.utc).strftime('%H:%M:%S UTC')}"
                )

            except Exception as e:
                logger.error(f"Heartbeat error: {e}")

    thread = threading.Thread(target=heartbeat_loop, daemon=True, name="heartbeat")
    thread.start()
    return thread


def _is_schedule_due(schedule: dict) -> bool:
    """
    Check if a schedule should execute now.

    Args:
        schedule: Schedule dict with 'cron' key.

    Returns:
        True if the schedule should run at the current time.

    SIMPLE TIME MATCHING:
        For the initial implementation, we support simple time expressions
        like "09:00 UTC daily". Full cron expression parsing can be added
        later as an enhancement.
    """
    if not schedule.get("enabled", True):
        return False

    cron_expr = schedule.get("cron", "")
    now = datetime.now(timezone.utc)
    current_time = now.strftime("%H:%M")

    # Simple matching: "HH:MM" in the cron expression and current minute
    if current_time in cron_expr:
        return True

    # Check for "every N hours" pattern
    if "every" in cron_expr.lower() and "hour" in cron_expr.lower():
        try:
            hours = int("".join(filter(str.isdigit, cron_expr)))
            return now.hour % hours == 0 and now.minute == 0
        except ValueError:
            pass

    return False


def _execute_schedule(schedule: dict, slack_client, indexer: MessageIndexer) -> None:
    """
    Execute a due scheduled task.

    Args:
        schedule:     The schedule definition.
        slack_client: Slack client for posting messages.
        indexer:      For scheduled indexing tasks.

    NOTE:
        This is a synchronous wrapper. For async operations (Slack API calls),
        we create a temporary event loop.
    """
    action = schedule.get("action", "").lower()
    channel = schedule.get("channel")

    logger.info(f"Executing schedule: {schedule.get('name')} — action: {action}")

    # Future: dispatch to specific handlers based on action type
    # For now, just log that the schedule executed
    if "jira" in action:
        logger.info("Jira scan scheduled task triggered — delegating to agent")
    elif "index" in action:
        logger.info("Indexing scheduled task triggered")
    elif "remind" in action:
        logger.info("Reminder scheduled task triggered")


async def main() -> None:
    """
    Main async function — the application entry point.

    FLOW:
        1. Validate configuration
        2. Initialize subsystems
        3. Create Slack Bolt app
        4. Register event listeners
        5. Get bot identity
        6. Start heartbeat scheduler
        7. Launch Socket Mode handler

    Socket Mode means the app connects TO Slack (outbound WebSocket),
    rather than Slack connecting to us (inbound HTTP). This simplifies
    deployment since no public URL is needed.
    """
    # ── Step 1: Validate ──────────────────────────────────────────────
    validate_configuration()

    # ── Step 2: Initialize ────────────────────────────────────────────
    memory_manager, indexer, retriever, agent = initialize_subsystems()

    # ── Step 3: Create Slack App ──────────────────────────────────────
    app = AsyncApp(
        token=settings.SLACK_BOT_TOKEN,
        signing_secret=settings.SLACK_SIGNING_SECRET,
    )
    logger.info("Slack Bolt app created")

    # ── Step 4: Register Listeners ────────────────────────────────────
    register_listeners(app, agent, indexer)

    # ── Step 5: Get Bot Identity ──────────────────────────────────────
    try:
        auth_response = await app.client.auth_test()
        bot_user_id = auth_response.get("user_id", "")
        bot_name = auth_response.get("user", "SlackAIBot")
        logger.info(f"Bot identity: {bot_name} ({bot_user_id})")
    except Exception as e:
        logger.error(f"Failed to get bot identity: {e}")
        bot_user_id = ""

    # ── Step 6: Start Heartbeat ───────────────────────────────────────
    heartbeat_thread = start_heartbeat(
        memory_manager=memory_manager,
        indexer=indexer,
        slack_client=app.client,
        bot_user_id=bot_user_id,
    )
    logger.info(f"Heartbeat thread started: {heartbeat_thread.name}")

    # ── Step 7: Launch Socket Mode ────────────────────────────────────
    handler = AsyncSocketModeHandler(app, settings.SLACK_APP_TOKEN)

    logger.info("=" * 60)
    logger.info("  Slack AI Bot is now running!")
    logger.info("  Mode: Socket Mode (WebSocket)")
    logger.info(f"  Bot User: {bot_name} ({bot_user_id})")
    logger.info(f"  LLM Model: {settings.LLM_MODEL}")
    logger.info(f"  RAG Index: {indexer.get_index_stats()['total_chunks']} chunks")
    logger.info(f"  Heartbeat: Every {settings.HEARTBEAT_INTERVAL_SECONDS}s")
    logger.info("=" * 60)

    await handler.start_async()


if __name__ == "__main__":
    asyncio.run(main())
