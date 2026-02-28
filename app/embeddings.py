from sentence_transformers import SentenceTransformer
from typing import List
import numpy as np


class EmbeddingsGenerator:
    """Handles text embedding generation using sentence-transformers."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize the embeddings generator.
        
        Args:
            model_name: Name of the sentence-transformers model to use.
                        Default is 'all-MiniLM-L6-v2' which produces 384-dimensional embeddings.
        """
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.dimension = self.model.get_sentence_embedding_dimension()

    def generate_embedding(self, text: str) -> List[float]:
        """
        Generate embedding vector for the given text.
        
        Args:
            text: Input text to embed.
            
        Returns:
            List of floats representing the embedding vector (384 dimensions).
        """
        embedding = self.model.encode(text, convert_to_numpy=True)
        return embedding.tolist()

    def get_dimension(self) -> int:
        """Get the embedding dimension."""
        return self.dimension


# Global instance for reuse across requests
_embeddings_generator: EmbeddingsGenerator = None


def get_embeddings_generator() -> EmbeddingsGenerator:
    """Get or create the global embeddings generator instance."""
    global _embeddings_generator
    if _embeddings_generator is None:
        _embeddings_generator = EmbeddingsGenerator()
    return _embeddings_generator
