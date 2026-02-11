"""
Semantic Retriever
==================
WHY THIS FILE EXISTS:
    The retriever is the "search engine" of the RAG system. When the agent
    decides it needs historical context, it calls the retriever with a
    natural language query, and gets back the most relevant message chunks
    from the vector store.

DESIGN DECISIONS:
    1. SEMANTIC SEARCH (not keyword):
       We use embedding similarity, not keyword matching. This means
       "deployment issues" matches chunks about "CI/CD pipeline failures"
       even if those exact words aren't used.

    2. TOP-K RETRIEVAL:
       We return the top K most similar chunks (default 5). More chunks =
       more context but more tokens. Fewer chunks = faster but might miss
       relevant info.

    3. CHANNEL FILTERING:
       Queries can be scoped to specific channels. This prevents noise from
       unrelated channels when the user asks about a specific one.

    4. SCORE THRESHOLD:
       We filter out low-confidence matches. A chunk that barely matches
       the query would confuse the LLM more than help it.

ABLATION NOTE:
    Change RAG_TOP_K from 5 to 1 or 10 and observe the trade-off between
    context richness and response focus.
"""

import logging
from typing import Optional

import chromadb
from openai import OpenAI

from config.settings import settings

logger = logging.getLogger(__name__)


class MessageRetriever:
    """
    Semantic search interface over the indexed Slack message store.

    This class is the query side of the RAG pipeline. The indexer writes
    chunks into ChromaDB; the retriever reads them out based on semantic
    similarity to a query.

    Attributes:
        client:     ChromaDB persistent client (same store as the indexer).
        collection: ChromaDB collection to search.
        openai:     OpenAI client for generating query embeddings.
    """

    def __init__(
        self,
        persist_dir: Optional[str] = None,
        collection_name: Optional[str] = None,
    ):
        """
        Initialize the retriever.

        Args:
            persist_dir:     Path to ChromaDB persistence directory.
            collection_name: Name of the collection to search.

        NOTE:
            The retriever and indexer share the same persist_dir and
            collection_name so they operate on the same data.
        """
        self.persist_dir = persist_dir or settings.VECTOR_STORE_DIR
        self.collection_name = collection_name or settings.RAG_COLLECTION_NAME

        self.client = chromadb.PersistentClient(path=self.persist_dir)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
        )
        self.openai = OpenAI(api_key=settings.OPENAI_API_KEY)

        logger.info(
            f"MessageRetriever initialized — collection: {self.collection_name}"
        )

    def search(
        self,
        query: str,
        channel_id: Optional[str] = None,
        top_k: Optional[int] = None,
        score_threshold: float = 0.3,
    ) -> list[dict]:
        """
        Perform semantic search over indexed messages.

        Args:
            query:           Natural language search query.
            channel_id:      If provided, restrict search to this channel.
            top_k:           Number of results to return (default: settings.RAG_TOP_K).
            score_threshold: Minimum similarity score (0-1). Results below
                             this threshold are filtered out.

        Returns:
            List of result dicts, each containing:
            - 'text':       The chunk content.
            - 'channel':    Source channel name.
            - 'score':      Similarity score (higher = more relevant).
            - 'metadata':   Full metadata dict from ChromaDB.

        HOW SCORING WORKS:
            ChromaDB returns L2 (Euclidean) distances by default. Lower
            distance = more similar. We convert to a similarity score:
            score = 1 / (1 + distance)
            This gives a 0-1 range where 1 is a perfect match.
        """
        top_k = top_k or settings.RAG_TOP_K

        # Check if the collection has any documents
        if self.collection.count() == 0:
            logger.warning("RAG collection is empty — no messages indexed yet")
            return []

        # Generate embedding for the query
        query_embedding = self._embed_query(query)
        if not query_embedding:
            return []

        # Build the where clause for channel filtering
        where_filter = None
        if channel_id:
            where_filter = {"channel_id": channel_id}

        # Execute the search
        try:
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                where=where_filter,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as e:
            logger.error(f"ChromaDB query failed: {e}")
            return []

        # Process results
        processed = []
        if results and results["documents"]:
            for doc, metadata, distance in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            ):
                # Convert L2 distance to similarity score
                score = 1 / (1 + distance)
                if score < score_threshold:
                    continue

                processed.append({
                    "text": doc,
                    "channel": metadata.get("channel_name", "unknown"),
                    "channel_id": metadata.get("channel_id", ""),
                    "score": round(score, 4),
                    "metadata": metadata,
                })

        logger.info(
            f"RAG search for '{query[:50]}...' returned {len(processed)} results"
            f"{f' (filtered to #{channel_id})' if channel_id else ''}"
        )
        return processed

    def search_multiple_channels(
        self,
        query: str,
        channel_ids: list[str],
        top_k_per_channel: int = 3,
    ) -> dict[str, list[dict]]:
        """
        Search across multiple channels and return results grouped by channel.

        Args:
            query:              The search query.
            channel_ids:        List of channel IDs to search.
            top_k_per_channel:  Results per channel.

        Returns:
            Dict mapping channel_id to list of result dicts.

        WHY THIS METHOD:
            When a user asks to "summarize #engineering and #design",
            we need results from both channels, organized separately
            so the summarizer can attribute content correctly.
        """
        results_by_channel = {}
        for channel_id in channel_ids:
            results_by_channel[channel_id] = self.search(
                query=query,
                channel_id=channel_id,
                top_k=top_k_per_channel,
            )
        return results_by_channel

    def format_results_as_context(self, results: list[dict]) -> str:
        """
        Format search results into a string suitable for the LLM context.

        Args:
            results: List of result dicts from search().

        Returns:
            Formatted string with channel attribution and relevance scores.

        WHY THIS FORMAT:
            The LLM needs the retrieved context in a readable format within
            the system/user message. This method creates a structured text
            block that the LLM can easily parse and reference.
        """
        if not results:
            return "[No relevant messages found in the knowledge base]"

        lines = ["[Retrieved Context from Slack Messages]"]
        for i, result in enumerate(results, 1):
            lines.append(
                f"\n--- Result {i} (#{result['channel']}, relevance: {result['score']}) ---"
            )
            lines.append(result["text"])

        return "\n".join(lines)

    def _embed_query(self, query: str) -> Optional[list[float]]:
        """
        Generate an embedding vector for a search query.

        Args:
            query: The search query text.

        Returns:
            Embedding vector, or None if the API call fails.

        NOTE:
            We use the same embedding model as the indexer. This is critical —
            using different models for indexing and querying would produce
            incompatible vectors and break similarity search.
        """
        try:
            response = self.openai.embeddings.create(
                model=settings.EMBEDDING_MODEL,
                input=[query],
            )
            return response.data[0].embedding
        except Exception as e:
            logger.error(f"Failed to embed query: {e}")
            return None

    def get_stats(self) -> dict:
        """
        Return retriever statistics.

        Returns:
            Dict with collection info useful for monitoring.
        """
        return {
            "collection_name": self.collection_name,
            "total_documents": self.collection.count(),
            "persist_dir": self.persist_dir,
        }
