# Available Tools & MCP Servers

*Registry of all tools and MCP (Model Context Protocol) servers the agent can use.*

---

## Slack API (Native)
- **Status**: Built-in
- **Capabilities**: Read/write messages, list channels, user info, reactions
- **Auth**: SLACK_BOT_TOKEN (OAuth)

## Gmail MCP Server
- **Status**: Pending configuration
- **Capabilities**: Draft emails, send emails, read inbox
- **Endpoint**: Set GMAIL_MCP_URL in .env
- **Required Scopes**: gmail.send, gmail.compose

## GitHub MCP Server
- **Status**: Pending configuration
- **Capabilities**: Create issues, read repos, list PRs
- **Endpoint**: Set GITHUB_MCP_URL in .env
- **Auth**: GITHUB_TOKEN (Personal Access Token)

## Notion MCP Server
- **Status**: Pending configuration
- **Capabilities**: Create pages, update databases, search
- **Endpoint**: Set NOTION_MCP_URL in .env
- **Auth**: NOTION_TOKEN (Integration Token)

## Jira/Bitbucket MCP Server
- **Status**: Pending configuration
- **Capabilities**: Query tickets, update status, read sprints
- **Endpoint**: Set JIRA_MCP_URL in .env
- **Auth**: JIRA_API_TOKEN + JIRA_USER_EMAIL

---

*Update this file when new tools are configured or existing ones change.*
