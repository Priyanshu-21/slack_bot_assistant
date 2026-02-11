"""
RAG (Retrieval-Augmented Generation) Package
=============================================
Provides semantic search over indexed Slack channel messages.
- ingestion.py : Background indexer that chunks and embeds messages
- retriever.py : Query interface for semantic similarity search

WHY LOCAL RAG:
    The agent needs historical context from Slack channels, but sending
    all messages in every prompt would blow the context window. RAG lets
    us retrieve only the most relevant chunks for each query.
"""
