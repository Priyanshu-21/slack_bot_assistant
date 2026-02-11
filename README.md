# Slack AI Bot — Agentic AI Assistant

An intelligent, agentic AI assistant that lives natively in Slack. It can summarize channels, draft emails, create GitHub issues, manage Jira tickets, generate Notion pages, and remember your preferences — all through natural conversation.

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                        SLACK (Socket Mode)                         │
│  Events: mentions, DMs, new members, messages                      │
└──────────────────────┬──────────────────────────────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────────────────────────────┐
│                     EVENT LISTENERS (src/slack/)                     │
│  listeners.py: Routes events to the agent                           │
│  renderer.py:  Block Kit UI for rich Slack messages                 │
└──────────────────────┬──────────────────────────────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────────────────────────────┐
│                     AGENT CORE (src/agent/core.py)                   │
│                                                                      │
│  For every message, the agent:                                       │
│  1. Stores in short-term memory                                      │
│  2. Loads long-term memory context (DMs only)                        │
│  3. Decides if RAG retrieval is needed                               │
│  4. Plans multi-step execution if complex                            │
│  5. Calls GPT-4o-mini with full context                              │
│  6. Handles tool calls (MCP servers)                                 │
│  7. Checks for memory write requests                                 │
│  8. Returns formatted response                                       │
└───────┬─────────┬──────────┬─────────┬──────────────────────────────-┘
        │         │          │         │
        ▼         ▼          ▼         ▼
┌──────────┐ ┌─────────┐ ┌──────┐ ┌────────────────┐
│  MEMORY  │ │   RAG   │ │TOOLS │ │    PLANNER     │
│(3-tier)  │ │ ChromaDB│ │(MCP) │ │(Decomposition) │
└──────────┘ └─────────┘ └──────┘ └────────────────┘
```

---

## Three-Tier Memory Architecture

The memory system is the backbone of this application. It manages context across three tiers:

```
┌──────────────────────────────────────────────────────┐
│  TIER 1: SHORT-TERM MEMORY (In-Memory)               │
│  • Current conversation context                       │
│  • Sliding window with auto-pruning                   │
│  • Per-conversation isolation                         │
│  • Pruned messages → compressed summaries             │
├──────────────────────────────────────────────────────┤
│  TIER 2: WORKING MEMORY (Ephemeral)                   │
│  • Ad-hoc notes within a session                      │
│  • Execution plans, intermediate results              │
│  • Cleared when conversation ends                     │
│  • Low context footprint                              │
├──────────────────────────────────────────────────────┤
│  TIER 3: LONG-TERM MEMORY (File-System Backed)        │
│  • memory.md    — 1:1 user context (DMs only)         │
│  • tools.md     — MCP tool registry                   │
│  • user.md      — Preferences, tone, channel access   │
│  • heartbeat.md — Cron schedules                      │
│  • archive/     — Daily logs (memory_YYYY-MM-DD.md)   │
└──────────────────────────────────────────────────────┘
```

**Key Principles:**
- Memory is NEVER written unless explicitly requested by the user
- `memory.md` is ONLY read in 1:1 DM sessions (privacy boundary)
- Sensitive data stays local (never sent to external services without confirmation)
- Daily archive files provide audit trails without cluttering main memory

---

## RAG (Retrieval-Augmented Generation)

The RAG system gives the agent "long-term recall" of channel discussions.

```
Slack Messages → Chunking (500 chars, 50 overlap) → OpenAI Embeddings → ChromaDB
                                                                              │
User Query → Embedding → Similarity Search ─────────────────────────────────┘
                                    │
                              Top-K Results → Injected into LLM Context
```

- **Indexing**: Background process indexes 200 messages per batch
- **Chunking**: Messages grouped into ~500-char chunks with 50-char overlap
- **Embeddings**: OpenAI `text-embedding-3-small` (1536-dimensional vectors)
- **Storage**: ChromaDB local persistent storage
- **Retrieval**: Semantic similarity search with score threshold filtering

---

## Features

### 1. Channel Summarization & Email Drafting
> "Summarize #engineering from the last 24 hours and draft an email"

The agent fetches channel messages, generates a structured summary, and can draft/send emails via the Gmail MCP server.

### 2. Mention Auto-Reply & Reminder System
> When someone @mentions you, the agent acknowledges and reminds you if you haven't replied

The agent posts a formal acknowledgment and tracks unanswered mentions. A heartbeat-driven reminder system notifies you via DM.

### 3. Welcome Messages
> Automatically greets new channel members

When a new member joins, the agent generates a personalized, formal welcome message using the channel context.

### 4. Issue Scanning & GitHub Integration
> "Scan #bugs for issues and create GitHub issues for repo owner/project"

The agent analyzes channel messages for bugs/issues, summarizes them with severity levels, and creates GitHub issues via the GitHub MCP server.

### 5. Jira Ticket Updates
> "Check my Jira tickets from the last 24 hours"

Queries Jira for assigned tickets and recent activity, delivered as a formatted Slack message. Can be scheduled via the heartbeat system.

### 6. Notion Page Creation
> "Create a Notion page summarizing what was discussed in #design today"

Generates a comprehensive summary and creates a Notion page via the Notion MCP server.

---

## Project Structure

```
slack_ai_bot/
├── config/
│   ├── settings.py           # Environment variables, constants, context limits
│   └── prompts.py            # System prompts & persona definitions
├── data/
│   ├── memory/               # LONG-TERM MEMORY (file-system backed)
│   │   ├── memory.md         # 1:1 user context (private)
│   │   ├── tools.md          # MCP tool registry & configuration
│   │   ├── user.md           # User preferences & channel access
│   │   ├── heartbeat.md      # Cron schedule definitions
│   │   └── archive/          # Daily logs (memory_YYYY-MM-DD.md)
│   └── vector_store/         # ChromaDB persistence directory
├── src/
│   ├── agent/
│   │   ├── core.py           # Main Agent Orchestrator (the "brain")
│   │   ├── planner.py        # Task decomposition engine
│   │   └── tools_mcp.py      # MCP client for external integrations
│   ├── memory/
│   │   ├── manager.py        # The "Librarian" — reads/writes MD files
│   │   └── short_term.py     # In-memory conversation buffer + working notes
│   ├── rag/
│   │   ├── ingestion.py      # Background indexer (200 msg batch strategy)
│   │   └── retriever.py      # Semantic search over indexed messages
│   └── slack/
│       ├── listeners.py      # Event listeners (mentions, new members, DMs)
│       └── renderer.py       # Block Kit UI message builder
├── tests/                    # Unit tests & ablation studies
│   ├── test_memory.py        # Memory system tests
│   ├── test_agent.py         # Agent & planner tests
│   └── test_rag.py           # RAG indexing & retrieval tests
├── .env.example              # Environment variable template
├── .gitignore                # Git ignore rules
├── main.py                   # Application entry point
├── requirements.txt          # Python dependencies
└── README.md                 # This file
```

---

## Setup & Installation

### Prerequisites
- Python 3.10+
- [uv](https://github.com/astral-sh/uv) package manager (recommended)
- A Slack workspace with admin access to create apps
- OpenAI API key

### 1. Clone & Setup Virtual Environment

```bash
cd C:\Projects\slack_ai_bot

# Create virtual environment with uv
uv venv .venv

# Activate (Windows)
.venv\Scripts\activate

# Install dependencies
uv pip install -r requirements.txt
```

### 2. Create a Slack App

1. Go to [api.slack.com/apps](https://api.slack.com/apps) and click **Create New App**
2. Choose **From scratch**, name it "AI Assistant", select your workspace
3. Under **Socket Mode**: Enable it, create an App-Level Token with `connections:write` scope
4. Under **OAuth & Permissions**, add these Bot Token Scopes:
   - `app_mentions:read`
   - `channels:history`
   - `channels:read`
   - `chat:write`
   - `groups:history`
   - `groups:read`
   - `im:history`
   - `im:read`
   - `im:write`
   - `users:read`
5. Under **Event Subscriptions**: Enable events and subscribe to:
   - `app_mention`
   - `message.channels`
   - `message.groups`
   - `message.im`
   - `member_joined_channel`
6. Install the app to your workspace
7. Copy the tokens to your `.env` file

### 3. Configure Environment

```bash
# Copy the example and fill in your values
cp .env.example .env
```

Edit `.env` with your tokens:
```
SLACK_BOT_TOKEN=xoxb-...
SLACK_APP_TOKEN=xapp-...
SLACK_SIGNING_SECRET=...
OPENAI_API_KEY=sk-...
```

### 4. Run the Bot

```bash
python main.py
```

You should see:
```
============================================================
  Slack AI Bot is now running!
  Mode: Socket Mode (WebSocket)
  Bot User: AI Assistant (U...)
  LLM Model: gpt-4o-mini-2024-07-18
  RAG Index: 0 chunks
  Heartbeat: Every 60s
============================================================
```

### 5. Run Tests

```bash
pytest tests/ -v
```

---

## Context Window Budget

GPT-4o-mini has a 128K token context window. We budget it conservatively:

| Component | Token Budget | Purpose |
|-----------|-------------|---------|
| System Prompt + Memory | ~4,000 | Agent personality, long-term context |
| Conversation History | ~12,000 | Recent messages (sliding window) |
| RAG Context | ~8,000 | Retrieved knowledge base chunks |
| Working Notes | ~1,000 | Intermediate results |
| Tool Definitions | ~1,000 | Available MCP tools |
| Response | ~4,000 | LLM response generation |
| **Total per turn** | **~30,000** | Conservative budget |

---

## Ablation Studies

Each module includes "ABLATION NOTE" comments suggesting experiments. These are educational exercises to understand each component's contribution:

1. **Disable RAG**: Comment out the RAG decision in `core.py` → Agent loses historical recall
2. **Remove confirmation gates**: Skip `requires_confirmation` in `tools_mcp.py` → Agent takes unconfirmed actions
3. **Increase chunk size**: Change `RAG_CHUNK_SIZE` to 2000 → Less precise but more contextual retrieval
4. **Reduce history limit**: Set `CONVERSATION_HISTORY_LIMIT` to 3 → Agent forgets recent context quickly
5. **Remove planner**: Skip multi-step planning → Complex requests get handled in a single LLM call
6. **Disable memory privacy**: Read `memory.md` in group contexts → Private data leaks to channels

---

## MCP Server Integration

The bot communicates with external services via Model Context Protocol (MCP) servers:

| Server | Purpose | Required Token |
|--------|---------|----------------|
| Gmail MCP | Send/draft emails | Gmail OAuth |
| GitHub MCP | Create issues, read repos | `GITHUB_TOKEN` |
| Notion MCP | Create/update pages | `NOTION_TOKEN` |
| Jira MCP | Query tickets, read sprints | `JIRA_API_TOKEN` |

Each MCP server runs as a separate process and exposes a REST API. Configure server URLs in `.env`.

---

## Limitations & Design Constraints

- **No auto-memory**: Nothing is remembered until explicitly written to the memory files
- **Finite context**: The 30K token budget means very long conversations get summarized
- **Local-first**: Vector store and memory files are local — no cloud sync by default
- **Confirmation gates**: All external actions (email, GitHub, Notion) require user confirmation
- **Single LLM**: Uses GPT-4o-mini for all tasks (cost-effective but not the most capable)

---

## License

MIT
