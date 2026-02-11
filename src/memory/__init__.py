"""
Memory Package
==============
Implements the three-tier memory architecture:
1. Short-Term Memory : Current conversation context (in-memory)
2. Working Memory    : Ad-hoc notes within a conversation (ephemeral)
3. Long-Term Memory  : File-system backed markdown files (persistent)

WHY THREE TIERS:
    LLM context windows are finite. We can't send everything every time.
    The three tiers let us load only what's relevant:
    - Short-term: Always loaded (it's the current conversation)
    - Working: Loaded only during the active session
    - Long-term: Selectively loaded based on the request type
"""
