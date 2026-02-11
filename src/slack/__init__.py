"""
Slack Integration Package
=========================
Handles all Slack-specific logic:
- listeners.py : Event listeners (mentions, new members, messages)
- renderer.py  : Block Kit UI builder for rich message formatting

WHY SEPARATE FROM AGENT:
    The Slack package is a pure I/O boundary. It receives events and
    renders responses. All intelligence lives in the agent package.
    This separation means we could swap Slack for Discord/Teams
    by only changing this package.
"""
