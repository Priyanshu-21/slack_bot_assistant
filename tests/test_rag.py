"""
RAG System Tests
=================
Tests for the message indexer and semantic retriever.

ABLATION STUDY IDEAS:
    1. Test with different chunk sizes (100, 500, 2000) — how does
       retrieval precision change?
    2. Test with no overlap — do boundary topics get lost?
    3. Test with top_k=1 vs top_k=20 — precision vs recall trade-off.

NOTE: These tests use ChromaDB in a temp directory to avoid polluting
the production vector store. They require OPENAI_API_KEY for embeddings.
"""

import os
import tempfile
import pytest

from src.rag.ingestion import MessageIndexer


class TestMessageIndexer:
    """Tests for the background message indexer."""

    def test_chunk_creation_basic(self):
        """
        WHAT: Verify messages are correctly chunked with overlap.
        WHY:  Chunk quality directly determines retrieval quality.
              Bad chunks = irrelevant search results.
        """
        temp_dir = tempfile.mkdtemp()
        indexer = MessageIndexer(persist_dir=temp_dir)

        # Create test messages
        messages = [
            {"text": f"[#test | 2024-01-01 {i:02d}:00 UTC | @user]: Message {i}", "ts": str(i)}
            for i in range(10)
        ]

        chunks = indexer._create_chunks(messages)

        # Should produce at least 1 chunk
        assert len(chunks) > 0

        # Each chunk should have required fields
        for chunk in chunks:
            assert "text" in chunk
            assert "start_ts" in chunk
            assert "end_ts" in chunk

    def test_chunk_id_determinism(self):
        """
        WHAT: Verify chunk IDs are deterministic (same input → same ID).
        WHY:  Deterministic IDs enable idempotent upserts. Without this,
              re-indexing would create duplicates.
        """
        temp_dir = tempfile.mkdtemp()
        indexer = MessageIndexer(persist_dir=temp_dir)

        id1 = indexer._generate_chunk_id("C123", "1234567890.000")
        id2 = indexer._generate_chunk_id("C123", "1234567890.000")
        id3 = indexer._generate_chunk_id("C456", "1234567890.000")

        # Same input should produce same ID
        assert id1 == id2
        # Different input should produce different ID
        assert id1 != id3

    def test_message_formatting(self):
        """
        WHAT: Verify messages are formatted with channel, time, and author.
        WHY:  The LLM needs this attribution to reference sources correctly.
        """
        temp_dir = tempfile.mkdtemp()
        indexer = MessageIndexer(persist_dir=temp_dir)

        messages = [
            {"text": "Hello world", "user": "U123", "ts": "1704067200.000"},
        ]

        formatted = indexer._format_messages_for_chunking(messages, "general")
        assert len(formatted) == 1
        assert "#general" in formatted[0]["text"]
        assert "@U123" in formatted[0]["text"]
        assert "Hello world" in formatted[0]["text"]

    def test_empty_messages_handling(self):
        """
        WHAT: Verify graceful handling of empty message lists.
        WHY:  Channels might have no messages in the time window.
              The system should handle this without errors.
        """
        temp_dir = tempfile.mkdtemp()
        indexer = MessageIndexer(persist_dir=temp_dir)

        count = indexer.index_channel_messages("C123", "empty-channel", [])
        assert count == 0

    def test_index_stats(self):
        """
        WHAT: Verify index statistics reporting.
        WHY:  Monitoring requires knowing the index size and health.
        """
        temp_dir = tempfile.mkdtemp()
        indexer = MessageIndexer(persist_dir=temp_dir)

        stats = indexer.get_index_stats()
        assert "total_chunks" in stats
        assert "collection_name" in stats
        assert stats["total_chunks"] == 0  # Fresh index


class TestChunkingStrategy:
    """
    Ablation tests for the chunking strategy.

    These tests demonstrate how different chunk sizes affect
    the number and content of chunks. Run these to build intuition
    about the chunk_size hyperparameter.
    """

    def _make_indexer(self, chunk_size: int = 500, overlap: int = 50):
        """Helper to create an indexer with custom settings."""
        temp_dir = tempfile.mkdtemp()
        indexer = MessageIndexer(persist_dir=temp_dir)
        return indexer

    def test_single_message_single_chunk(self):
        """Short messages should produce exactly one chunk."""
        indexer = self._make_indexer()
        messages = [{"text": "Short message", "ts": "1"}]
        chunks = indexer._create_chunks(messages)
        assert len(chunks) == 1

    def test_many_messages_multiple_chunks(self):
        """Many messages should be split into multiple chunks."""
        indexer = self._make_indexer()
        # Create messages totaling well over chunk_size
        messages = [
            {"text": f"Message {i} with some padding content to fill the chunk buffer nicely " * 3, "ts": str(i)}
            for i in range(20)
        ]
        chunks = indexer._create_chunks(messages)
        assert len(chunks) > 1
