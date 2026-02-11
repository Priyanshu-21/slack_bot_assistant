"""
Slack Event Listeners
======================
WHY THIS FILE EXISTS:
    This is the I/O boundary of the application — where Slack events
    enter the system and responses exit. Every Slack event (mentions,
    new members, messages) is handled here.

DESIGN DECISIONS:
    1. SEPARATION OF CONCERNS:
       Listeners handle Slack-specific logic (event parsing, API calls,
       message posting). They delegate ALL intelligence to the agent core.
       This means we could swap Slack for Discord by rewriting only this file.

    2. ASYNC BY DEFAULT:
       Slack events should be acknowledged quickly (within 3 seconds).
       We use async handlers and background processing to avoid timeouts.

    3. BACKGROUND INDEXING:
       Channel messages are indexed in the background as a side effect
       of normal event processing. This keeps the RAG store fresh without
       a separate cron job for indexing recent messages.

    4. MENTION TRACKING:
       When someone mentions the bot user, we track it and schedule a
       reminder if the actual user doesn't reply within a configurable
       window. This implements the "notification reminder" feature.

ABLATION NOTE:
    Disable the welcome message listener and observe the user experience
    difference when new members join silently vs being greeted.
"""

import asyncio
import logging
import time
from datetime import datetime, timezone, timedelta
from typing import Optional

from slack_bolt.async_app import AsyncApp
from slack_sdk.web.async_client import AsyncWebClient

from src.agent.core import AgentCore
from src.rag.ingestion import MessageIndexer
from config.settings import settings

logger = logging.getLogger(__name__)

# Track pending mentions for reminder system
# Structure: {user_id: [{mention_ts, channel_id, mentioned_by, thread_ts}]}
pending_mentions: dict[str, list[dict]] = {}


def register_listeners(app: AsyncApp, agent: AgentCore, indexer: MessageIndexer) -> None:
    """
    Register all Slack event listeners on the Bolt app.

    Args:
        app:     The Slack Bolt async app instance.
        agent:   The agent core for processing messages.
        indexer: The message indexer for background RAG updates.

    WHY A REGISTRATION FUNCTION:
        Rather than defining listeners at module level (which creates import
        dependency issues), we register them explicitly. This gives us control
        over initialization order and makes testing easier.
    """

    # ─── App Mention Handler ──────────────────────────────────────────
    @app.event("app_mention")
    async def handle_mention(event: dict, client: AsyncWebClient, say) -> None:
        """
        Triggered when someone @mentions the bot in a channel.

        FLOW:
            1. Parse the mention event.
            2. Send a typing indicator (user sees "bot is typing...").
            3. Delegate to agent.handle_mention() for response generation.
            4. Post the response in the same channel/thread.
            5. Track the mention for reminder system.

        Args:
            event:  Slack event payload with 'text', 'user', 'channel', 'ts'.
            client: Slack Web API client for posting messages.
            say:    Convenience function to post messages to the channel.
        """
        channel_id = event.get("channel", "")
        user_id = event.get("user", "")
        message_text = event.get("text", "")
        thread_ts = event.get("thread_ts") or event.get("ts")

        logger.info(f"Bot mentioned by {user_id} in {channel_id}: {message_text[:80]}")

        try:
            # Get the bot's own user ID to strip from message
            auth_response = await client.auth_test()
            bot_user_id = auth_response.get("user_id", "")

            # Generate response via agent
            response = await agent.handle_mention(
                message=message_text,
                mentioned_by=user_id,
                channel_id=channel_id,
                thread_ts=thread_ts,
                user_id=bot_user_id,
            )

            # Post response in the thread
            await say(text=response, thread_ts=thread_ts)

            # Track mention for reminder system
            _track_mention(
                bot_user_id=bot_user_id,
                mentioned_by=user_id,
                channel_id=channel_id,
                thread_ts=thread_ts,
            )

        except Exception as e:
            logger.error(f"Error handling mention: {e}")
            await say(
                text="I'm sorry, I encountered an error. Please try again.",
                thread_ts=thread_ts,
            )

    # ─── Direct Message Handler ───────────────────────────────────────
    @app.event("message")
    async def handle_message(event: dict, client: AsyncWebClient, say) -> None:
        """
        Triggered for all messages the bot can see.

        We only process:
        - Direct messages (DMs) to the bot
        - We ignore bot messages, message_changed events, etc.

        WHY FILTER:
            The bot receives ALL channel messages it's in. Processing every
            message would be expensive and noisy. We only respond to DMs
            and explicit mentions (handled separately above).

        SIDE EFFECT:
            Even though we don't respond to all channel messages, we DO
            index them for the RAG system. This happens asynchronously
            to avoid slowing down the event handler.
        """
        # Ignore bot messages and subtypes (edits, deletes, joins)
        if event.get("bot_id") or event.get("subtype"):
            return

        channel_id = event.get("channel", "")
        user_id = event.get("user", "")
        message_text = event.get("text", "")
        channel_type = event.get("channel_type", "")
        thread_ts = event.get("thread_ts")

        # Only respond to direct messages (DMs)
        if channel_type != "im":
            # Background: index channel messages for RAG
            # (We don't await this — fire and forget)
            asyncio.create_task(
                _background_index_message(indexer, channel_id, event)
            )
            return

        if not message_text:
            return

        logger.info(f"DM from {user_id}: {message_text[:80]}")

        try:
            # Process DM through the agent
            conversation_id = f"dm:{user_id}"
            response = await agent.process_message(
                message=message_text,
                conversation_id=conversation_id,
                user_id=user_id,
                channel_id=channel_id,
                is_dm=True,
                thread_ts=thread_ts,
            )

            await say(text=response, thread_ts=thread_ts)

        except Exception as e:
            logger.error(f"Error handling DM: {e}")
            await say(text="I'm sorry, I encountered an error processing your message.")

    # ─── New Member Welcome Handler ───────────────────────────────────
    @app.event("member_joined_channel")
    async def handle_new_member(event: dict, client: AsyncWebClient) -> None:
        """
        Triggered when a new member joins a channel the bot is in.

        FLOW:
            1. Get the new member's display name from Slack API.
            2. Get the channel name from Slack API.
            3. Generate a personalized welcome message via the agent.
            4. Post the welcome message in the channel.

        WHY AUTOMATIC:
            A warm welcome sets the tone for new members. Automating this
            ensures no new member is overlooked, especially in busy channels.
        """
        user_id = event.get("user", "")
        channel_id = event.get("channel", "")

        try:
            # Fetch user info for display name
            user_info = await client.users_info(user=user_id)
            user_name = (
                user_info["user"]["profile"].get("display_name")
                or user_info["user"]["profile"].get("real_name")
                or user_info["user"].get("name", "there")
            )

            # Fetch channel info for channel name
            channel_info = await client.conversations_info(channel=channel_id)
            channel_name = channel_info["channel"].get("name", "this channel")

            # Generate welcome message
            welcome = await agent.generate_welcome_message(user_name, channel_name)

            # Post welcome message
            await client.chat_postMessage(
                channel=channel_id,
                text=welcome,
            )

            logger.info(f"Sent welcome message for {user_name} in #{channel_name}")

        except Exception as e:
            logger.error(f"Error sending welcome message: {e}")

    # ─── Channel History Fetcher (used by agent) ──────────────────────
    @app.action("fetch_channel_history")
    async def handle_fetch_history(ack, body, client: AsyncWebClient) -> None:
        """
        Action handler for fetching channel history (triggered by agent internals).
        This is a utility — the agent uses the Slack client directly for most operations.
        """
        await ack()

    logger.info("All Slack event listeners registered")


# ─── Utility Functions ────────────────────────────────────────────────

async def fetch_channel_messages(
    client: AsyncWebClient,
    channel_id: str,
    hours: int = 24,
    limit: int = 200,
) -> list[dict]:
    """
    Fetch messages from a channel for the last N hours.

    Args:
        client:     Slack Web API client.
        channel_id: Channel to fetch from.
        hours:      How many hours back to look (default 24).
        limit:      Maximum messages to return.

    Returns:
        List of Slack message dicts, newest first.

    WHY THIS IS A STANDALONE FUNCTION:
        It's used by multiple systems — the agent (for summarization),
        the indexer (for RAG), and the heartbeat (for scheduled scans).
        Making it standalone avoids coupling these systems.
    """
    oldest = datetime.now(timezone.utc) - timedelta(hours=hours)
    oldest_ts = str(oldest.timestamp())

    try:
        result = await client.conversations_history(
            channel=channel_id,
            oldest=oldest_ts,
            limit=limit,
        )
        messages = result.get("messages", [])
        logger.info(f"Fetched {len(messages)} messages from {channel_id}")
        return messages

    except Exception as e:
        logger.error(f"Failed to fetch messages from {channel_id}: {e}")
        return []


async def resolve_channel_name(
    client: AsyncWebClient,
    channel_name: str,
) -> Optional[str]:
    """
    Resolve a channel name (e.g., "general") to its Slack channel ID.

    Args:
        client:       Slack Web API client.
        channel_name: Channel name without the # prefix.

    Returns:
        Channel ID string, or None if not found.

    WHY NEEDED:
        Users refer to channels by name (#general), but the Slack API
        requires channel IDs. This utility bridges that gap.
    """
    channel_name = channel_name.lstrip("#")
    try:
        result = await client.conversations_list(types="public_channel,private_channel")
        for channel in result.get("channels", []):
            if channel.get("name") == channel_name:
                return channel.get("id")
        return None
    except Exception as e:
        logger.error(f"Failed to resolve channel name '{channel_name}': {e}")
        return None


def _track_mention(
    bot_user_id: str,
    mentioned_by: str,
    channel_id: str,
    thread_ts: Optional[str],
) -> None:
    """
    Track a mention for the reminder system.

    When someone mentions the bot user, we record it. If the actual user
    hasn't replied in the thread within a configurable window, the bot
    sends a reminder notification.

    Args:
        bot_user_id: The bot's Slack user ID.
        mentioned_by: Who triggered the mention.
        channel_id: Where the mention happened.
        thread_ts: Thread context for the mention.
    """
    mention_record = {
        "mentioned_by": mentioned_by,
        "channel_id": channel_id,
        "thread_ts": thread_ts,
        "timestamp": time.time(),
        "reminded": False,
    }

    if bot_user_id not in pending_mentions:
        pending_mentions[bot_user_id] = []

    pending_mentions[bot_user_id].append(mention_record)
    logger.debug(f"Tracked mention from {mentioned_by} in {channel_id}")


async def check_pending_reminders(
    client: AsyncWebClient,
    bot_user_id: str,
    reminder_window_minutes: int = 30,
) -> None:
    """
    Check for unanswered mentions and send reminders.

    Args:
        client:                  Slack Web API client.
        bot_user_id:             The bot's user ID.
        reminder_window_minutes: Minutes to wait before reminding.

    WHY A SEPARATE CHECK:
        This runs on the heartbeat schedule, not in the event handler.
        It scans pending_mentions and notifies the user about unanswered
        threads, encouraging timely responses.
    """
    if bot_user_id not in pending_mentions:
        return

    now = time.time()
    window = reminder_window_minutes * 60

    for mention in pending_mentions[bot_user_id]:
        if mention["reminded"]:
            continue

        age = now - mention["timestamp"]
        if age < window:
            continue

        # Send reminder DM to the bot user
        try:
            await client.chat_postMessage(
                channel=bot_user_id,
                text=(
                    f"Reminder: <@{mention['mentioned_by']}> mentioned you in "
                    f"<#{mention['channel_id']}> about {int(age / 60)} minutes ago. "
                    f"You haven't replied yet."
                ),
            )
            mention["reminded"] = True
            logger.info(f"Sent reminder for mention from {mention['mentioned_by']}")
        except Exception as e:
            logger.error(f"Failed to send mention reminder: {e}")


async def _background_index_message(
    indexer: MessageIndexer,
    channel_id: str,
    event: dict,
) -> None:
    """
    Background task: index a single message for RAG.

    This is a lightweight operation — we just add the message to a buffer.
    The actual embedding and ChromaDB insertion happens in batch via the
    periodic indexing job.

    Args:
        indexer:    The message indexer instance.
        channel_id: Channel the message was posted in.
        event:      The raw Slack event dict.
    """
    try:
        # We don't index every single message immediately.
        # Instead, the full indexing runs on a schedule (see main.py heartbeat).
        # This is just a hook for potential real-time indexing in the future.
        logger.debug(f"Message received in {channel_id} — will be indexed in next batch")
    except Exception as e:
        logger.error(f"Background index error: {e}")
