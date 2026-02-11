"""
Background Message Indexer
===========================
WHY THIS FILE EXISTS:
    The agent needs to search over historical Slack messages, but sending
    all messages in every prompt is impossible (context window limits).
    This module runs in the background, chunking and embedding messages
    into a local ChromaDB vector store for efficient semantic retrieval.

DESIGN DECISIONS:
    1. BATCH LIMITING (200 messages per run):
       Slack channels can have thousands of messages. Indexing everything
       at once would be slow and resource-intensive. We process 200
       messages per batch, ensuring the indexer is lightweight and can
       run frequently without blocking the main event loop.

    2. CHUNKING STRATEGY:
       Messages are grouped into chunks of ~500 characters with 50-char
       overlap. This balances granularity (finding specific discussions)
       with context (each chunk has enough surrounding text to be useful).

    3. DEDUPLICATION:
       Each chunk gets a deterministic ID based on channel + timestamp.
       Re-indexing the same messages is a no-op, preventing duplicates.

    4. METADATA ENRICHMENT:
       Each chunk stores metadata (channel, author, timestamp) so the
       retriever can filter and display source attribution.

ABLATION NOTE:
    Try changing RAG_CHUNK_SIZE from 500 to 200 or 1000 and observe how
    retrieval quality changes. Smaller chunks = more precise matches but
    less context. Larger chunks = more context but noisier matches.
"""

import hashlib
import logging
import time
from datetime import datetime, timezone, timedelta
from typing import Optional

import chromadb
from openai import OpenAI

from config.settings import settings

logger = logging.getLogger(__name__)


class MessageIndexer:
    """
    Background indexer that chunks Slack messages and stores them in ChromaDB.

    LIFECYCLE:
        1. Instantiate once at app startup.
        2. Call index_channel() periodically (e.g., every 30 minutes).
        3. The indexer fetches new messages, chunks them, embeds them,
           and upserts into ChromaDB.

    Attributes:
        client:     ChromaDB persistent client.
        collection: ChromaDB collection for Slack messages.
        openai:     OpenAI client for generating embeddings.
    """

    def __init__(
        self,
        persist_dir: Optional[str] = None,
        collection_name: Optional[str] = None,
    ):
        """
        Initialize the indexer with ChromaDB and OpenAI clients.

        Args:
            persist_dir:     Directory for ChromaDB persistence.
            collection_name: Name of the ChromaDB collection.

        WHY PERSISTENT STORAGE:
            ChromaDB's PersistentClient saves embeddings to disk. This means
            we don't re-embed everything on restart — only new messages.
        """
        self.persist_dir = persist_dir or settings.VECTOR_STORE_DIR
        self.collection_name = collection_name or settings.RAG_COLLECTION_NAME

        # Initialize ChromaDB with persistent storage
        self.client = chromadb.PersistentClient(path=self.persist_dir)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"description": "Indexed Slack channel messages"},
        )

        # Initialize OpenAI client for embeddings
        self.openai = OpenAI(api_key=settings.OPENAI_API_KEY)

        logger.info(
            f"MessageIndexer initialized — collection: {self.collection_name}, "
            f"existing docs: {self.collection.count()}"
        )

    def index_channel_messages(
        self,
        channel_id: str,
        channel_name: str,
        messages: list[dict],
    ) -> int:
        """
        Index a batch of Slack messages from a channel.

        Args:
            channel_id:   The Slack channel ID.
            channel_name: Human-readable channel name (for metadata).
            messages:     List of Slack message dicts. Each must have:
                          - 'text': Message content
                          - 'user': User ID who sent it
                          - 'ts':   Slack timestamp

        Returns:
            Number of new chunks indexed.

        STRATEGY:
            1. Filter to only messages with text content.
            2. Sort by timestamp (oldest first) for coherent chunking.
            3. Concatenate messages into a running text buffer.
            4. Split the buffer into overlapping chunks.
            5. Embed each chunk using OpenAI embeddings.
            6. Upsert into ChromaDB (deduplication via deterministic IDs).
        """
        if not messages:
            logger.debug(f"No messages to index for #{channel_name}")
            return 0

        # Step 1: Filter and sort messages
        valid_messages = [
            m for m in messages
            if m.get("text") and m.get("subtype") is None  # Skip bot messages, joins, etc.
        ]
        valid_messages.sort(key=lambda m: float(m.get("ts", 0)))

        # Apply batch limit (200 messages per indexing run)
        batch = valid_messages[: settings.RAG_INDEX_BATCH_SIZE]
        logger.info(
            f"Indexing {len(batch)} messages from #{channel_name} "
            f"(total available: {len(valid_messages)})"
        )

        # Step 2: Concatenate messages into a single text with author attribution
        combined_text = self._format_messages_for_chunking(batch, channel_name)

        # Step 3: Split into overlapping chunks
        chunks = self._create_chunks(combined_text)
        if not chunks:
            return 0

        # Step 4: Generate embeddings for all chunks
        embeddings = self._generate_embeddings([c["text"] for c in chunks])
        if not embeddings:
            return 0

        # Step 5: Prepare and upsert into ChromaDB
        ids = []
        documents = []
        metadatas = []
        embedding_vectors = []

        for chunk, embedding in zip(chunks, embeddings):
            chunk_id = self._generate_chunk_id(channel_id, chunk["start_ts"])
            ids.append(chunk_id)
            documents.append(chunk["text"])
            metadatas.append({
                "channel_id": channel_id,
                "channel_name": channel_name,
                "start_ts": chunk["start_ts"],
                "end_ts": chunk["end_ts"],
                "indexed_at": datetime.now(timezone.utc).isoformat(),
            })
            embedding_vectors.append(embedding)

        # Upsert handles deduplication automatically
        self.collection.upsert(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=embedding_vectors,
        )

        logger.info(f"Indexed {len(ids)} chunks from #{channel_name}")
        return len(ids)

    def _format_messages_for_chunking(
        self,
        messages: list[dict],
        channel_name: str,
    ) -> list[dict]:
        """
        Format raw Slack messages into structured text entries for chunking.

        Args:
            messages: List of Slack message dicts.
            channel_name: Channel name for context.

        Returns:
            List of dicts with 'text' and 'ts' keys.

        WHY INCLUDE AUTHOR AND TIMESTAMP:
            When the retriever finds a relevant chunk, the agent needs to
            know who said what and when. Embedding this in the text itself
            (rather than just metadata) means the LLM can reference it
            naturally in its responses.
        """
        formatted = []
        for msg in messages:
            ts = float(msg.get("ts", 0))
            dt = datetime.fromtimestamp(ts, tz=timezone.utc)
            time_str = dt.strftime("%Y-%m-%d %H:%M UTC")
            user = msg.get("user", "unknown")
            text = msg.get("text", "")

            formatted.append({
                "text": f"[#{channel_name} | {time_str} | @{user}]: {text}",
                "ts": msg.get("ts", "0"),
            })

        return formatted

    def _create_chunks(self, messages: list[dict]) -> list[dict]:
        """
        Split formatted messages into overlapping text chunks.

        Args:
            messages: List of formatted message dicts with 'text' and 'ts'.

        Returns:
            List of chunk dicts with 'text', 'start_ts', and 'end_ts'.

        CHUNKING ALGORITHM:
            We accumulate messages into a buffer until it exceeds CHUNK_SIZE.
            Then we start a new chunk, but carry over CHUNK_OVERLAP characters
            from the end of the previous chunk for continuity.

        WHY OVERLAP:
            Without overlap, a topic that spans two chunks might get split
            right in the middle of a key sentence. Overlap ensures that
            boundary content appears in both chunks, so retrieval can
            find it regardless of which chunk matches.
        """
        if not messages:
            return []

        chunks = []
        current_text = ""
        current_start_ts = messages[0]["ts"]
        current_end_ts = messages[0]["ts"]

        for msg in messages:
            current_text += msg["text"] + "\n"
            current_end_ts = msg["ts"]

            if len(current_text) >= settings.RAG_CHUNK_SIZE:
                chunks.append({
                    "text": current_text.strip(),
                    "start_ts": current_start_ts,
                    "end_ts": current_end_ts,
                })

                # Carry overlap into next chunk
                overlap = current_text[-settings.RAG_CHUNK_OVERLAP :]
                current_text = overlap
                current_start_ts = current_end_ts

        # Don't forget the last chunk
        if current_text.strip():
            chunks.append({
                "text": current_text.strip(),
                "start_ts": current_start_ts,
                "end_ts": current_end_ts,
            })

        return chunks

    def _generate_embeddings(self, texts: list[str]) -> list[list[float]]:
        """
        Generate embeddings for a list of text chunks using OpenAI.

        Args:
            texts: List of text strings to embed.

        Returns:
            List of embedding vectors (each is a list of floats).

        WHY OPENAI EMBEDDINGS:
            text-embedding-3-small offers a good balance of quality, speed,
            and cost. It produces 1536-dimensional vectors that ChromaDB
            can efficiently index and search.

        ERROR HANDLING:
            If the API call fails, we return an empty list and log the error.
            The caller should check for empty results and retry later.
        """
        try:
            response = self.openai.embeddings.create(
                model=settings.EMBEDDING_MODEL,
                input=texts,
            )
            return [item.embedding for item in response.data]
        except Exception as e:
            logger.error(f"Failed to generate embeddings: {e}")
            return []

    def _generate_chunk_id(self, channel_id: str, timestamp: str) -> str:
        """
        Generate a deterministic, unique ID for a chunk.

        Args:
            channel_id: The Slack channel ID.
            timestamp:  The starting timestamp of the chunk.

        Returns:
            A hex digest string used as the ChromaDB document ID.

        WHY DETERMINISTIC:
            If we re-index the same messages, the same chunk gets the same ID.
            ChromaDB's upsert then updates (no-op if unchanged) instead of
            creating duplicates. This is critical for idempotent indexing.
        """
        raw = f"{channel_id}:{timestamp}"
        return hashlib.sha256(raw.encode()).hexdigest()[:16]

    def get_index_stats(self) -> dict:
        """
        Return statistics about the current index.

        Returns:
            Dict with 'total_chunks' and 'collection_name'.

        USEFUL FOR:
            Monitoring and debugging — the agent can report how many
            messages have been indexed and whether the index is healthy.
        """
        return {
            "total_chunks": self.collection.count(),
            "collection_name": self.collection_name,
        }
