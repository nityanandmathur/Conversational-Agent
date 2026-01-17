"""
ColBERT-based retrieval for selective context surfacing.
Uses mixedbread-ai/mxbai-edge-colbert-v0-32m for efficient token-level retrieval.
"""

import numpy as np
from typing import List, Tuple, Optional
from dataclasses import dataclass

try:
    from sentence_transformers import SentenceTransformer

    HAS_SENTENCE_TRANSFORMERS = True
except ImportError:
    HAS_SENTENCE_TRANSFORMERS = False


@dataclass
class RetrievalResult:
    """A single retrieval result."""

    text: str
    score: float
    metadata: dict


class ColBERTRetriever:
    """
    ColBERT-style retriever for selective memory retrieval.

    Used primarily for:
    - Objection retrieval in Session 3
    - Edge-case context resurfacing

    NOT used for full conversation recall - that's handled by structured memory.
    """

    MODEL_NAME = "mixedbread-ai/mxbai-edge-colbert-v0-32m"

    def __init__(self, lazy_load: bool = True):
        """
        Initialize the retriever.

        Args:
            lazy_load: If True, load model only when needed
        """
        self._model = None
        self._lazy_load = lazy_load
        self._index: List[Tuple[str, np.ndarray, dict]] = []

        if not lazy_load:
            self._load_model()

    def _load_model(self) -> None:
        """Load the ColBERT model."""
        if not HAS_SENTENCE_TRANSFORMERS:
            print(
                "Warning: sentence-transformers not installed. Using fallback retrieval."
            )
            return

        if self._model is None:
            try:
                self._model = SentenceTransformer(
                    self.MODEL_NAME, trust_remote_code=True
                )
                print(f"Loaded retrieval model: {self.MODEL_NAME}")
            except Exception as e:
                print(f"Warning: Could not load {self.MODEL_NAME}: {e}")
                print("Using fallback keyword-based retrieval.")

    def _ensure_model(self) -> bool:
        """Ensure model is loaded, return True if available."""
        if self._model is None and self._lazy_load:
            self._load_model()
        return self._model is not None

    def add_documents(self, documents: List[dict]) -> None:
        """
        Add documents to the retrieval index.

        Args:
            documents: List of {"text": str, "metadata": dict}
        """
        if not self._ensure_model():
            # Fallback: just store for keyword matching
            for doc in documents:
                self._index.append((doc["text"], None, doc.get("metadata", {})))
            return

        for doc in documents:
            text = doc["text"]
            embedding = self._model.encode(text, convert_to_numpy=True)
            self._index.append((text, embedding, doc.get("metadata", {})))

    def add_objections(self, objections: List) -> None:
        """
        Add objections from memory to the index.

        Args:
            objections: List of Objection objects from memory
        """
        documents = []
        for obj in objections:
            # Create searchable text from objection
            text = f"{obj.objection_type}: {obj.brief_summary}. Context: {obj.relevant_context}"
            documents.append(
                {
                    "text": text,
                    "metadata": {
                        "type": "objection",
                        "objection_type": obj.objection_type,
                        "session": obj.session_raised,
                    },
                }
            )

        self.add_documents(documents)

    def retrieve(
        self, query: str, top_k: int = 3, threshold: float = 0.0
    ) -> List[RetrievalResult]:
        """
        Retrieve relevant documents for a query.

        Args:
            query: The search query
            top_k: Number of results to return
            threshold: Minimum score threshold

        Returns:
            List of RetrievalResult objects
        """
        if not self._index:
            return []

        if not self._ensure_model():
            # Fallback to keyword matching
            return self._keyword_retrieve(query, top_k)

        # Encode query
        query_embedding = self._model.encode(query, convert_to_numpy=True)

        # Compute similarities
        results = []
        for text, embedding, metadata in self._index:
            if embedding is not None:
                # Cosine similarity
                score = np.dot(query_embedding, embedding) / (
                    np.linalg.norm(query_embedding) * np.linalg.norm(embedding)
                )
                if score >= threshold:
                    results.append(
                        RetrievalResult(
                            text=text, score=float(score), metadata=metadata
                        )
                    )

        # Sort by score and return top_k
        results.sort(key=lambda x: x.score, reverse=True)
        return results[:top_k]

    def _keyword_retrieve(self, query: str, top_k: int = 3) -> List[RetrievalResult]:
        """Fallback keyword-based retrieval."""
        query_words = set(query.lower().split())

        results = []
        for text, _, metadata in self._index:
            text_words = set(text.lower().split())
            # Simple Jaccard similarity
            intersection = len(query_words & text_words)
            union = len(query_words | text_words)
            score = intersection / union if union > 0 else 0

            if score > 0:
                results.append(
                    RetrievalResult(text=text, score=score, metadata=metadata)
                )

        results.sort(key=lambda x: x.score, reverse=True)
        return results[:top_k]

    def retrieve_for_objection(
        self, objection_text: str, objection_type: Optional[str] = None
    ) -> List[RetrievalResult]:
        """
        Specialized retrieval for objection handling.

        Args:
            objection_text: The user's objection text
            objection_type: Optional type to filter by

        Returns:
            Relevant context for handling the objection
        """
        results = self.retrieve(objection_text, top_k=3)

        # Filter by type if specified
        if objection_type:
            results = [
                r for r in results if r.metadata.get("objection_type") == objection_type
            ]

        return results

    def clear(self) -> None:
        """Clear the index."""
        self._index = []

    @property
    def is_model_loaded(self) -> bool:
        """Check if the model is loaded."""
        return self._model is not None

    @property
    def index_size(self) -> int:
        """Get the number of documents in the index."""
        return len(self._index)
