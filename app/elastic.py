import os
from elasticsearch import Elasticsearch
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv

load_dotenv()

# Configuration
ES_HOST = os.getenv("ES_HOST", "http://localhost:9200")
ES_INDEX = os.getenv("ES_INDEX", "agentic-rag-memory")


class ElasticsearchClient:
    """Handles Elasticsearch operations including index creation, document ingestion, and hybrid search."""

    def __init__(self, host: str = ES_HOST):
        """
        Initialize Elasticsearch client.
        
        Args:
            host: Elasticsearch host URL.
        """
        self.client = Elasticsearch(host)
        self.index_name = ES_INDEX

    def create_index(self, embedding_dim: int = 384) -> bool:
        """
        Create the index with proper mapping for hybrid search.
        
        The mapping includes:
        - content: text field for BM25 keyword search
        - embedding: dense_vector field for kNN similarity search
        - source: keyword field for filtering
        - timestamp: date field for time-based filtering
        - user_scope: keyword field for access control filtering
        
        Args:
            embedding_dim: Dimension of the embedding vector (default 384 for all-MiniLM-L6-v2)
            
        Returns:
            True if index was created successfully or already exists.
        """
        # Check if index already exists
        if self.client.indices.exists(index=self.index_name):
            print(f"Index '{self.index_name}' already exists.")
            return True

        # Define mapping for hybrid search
        mapping = {
            "mappings": {
                "properties": {
                    "content": {
                        "type": "text",
                        "analyzer": "standard"
                    },
                    "embedding": {
                        "type": "dense_vector",
                        "dims": embedding_dim,
                        "index": True,
                        "similarity": "cosine"
                    },
                    "source": {
                        "type": "keyword"
                    },
                    "timestamp": {
                        "type": "date",
                        "format": "yyyy-MM-dd||strict_date_optional_time"
                    },
                    "user_scope": {
                        "type": "keyword"
                    }
                }
            }
        }

        # Create index with mapping
        self.client.indices.create(index=self.index_name, **mapping)
        print(f"Index '{self.index_name}' created successfully.")
        return True

    def index_document(self, doc_id: str, content: str, embedding: List[float],
                       source: str, timestamp: str, user_scope: str) -> str:
        """
        Index a document with its embedding and metadata.
        
        Args:
            doc_id: Unique document identifier
            content: Document text content
            embedding: Pre-computed embedding vector
            source: Document source
            timestamp: Document timestamp
            user_scope: User scope/access level
            
        Returns:
            Document ID
        """
        document = {
            "content": content,
            "embedding": embedding,
            "source": source,
            "timestamp": timestamp,
            "user_scope": user_scope
        }

        result = self.client.index(index=self.index_name, id=doc_id, document=document)
        return result["_id"]

    def search(self, query_embedding: List[float], query_text: str,
               source_filter: Optional[str] = None,
               user_scope: Optional[str] = None,
               start_date: Optional[str] = None,
               end_date: Optional[str] = None,
               k: int = 5) -> List[Dict[str, Any]]:
        """
        Perform hybrid search combining kNN and BM25 with metadata filters.
        
        Hybrid Search Logic:
        1. kNN search on the embedding field for semantic similarity
        2. BM25 match on the content field for keyword matching
        3. Apply metadata filters (source, user_scope, timestamp range)
        4. Combine scores from both kNN and BM25 using a weighted sum
        
        Args:
            query_embedding: Embedding vector for the search query
            query_text: Raw text query for BM25 matching
            source_filter: Optional source filter
            user_scope: Optional user scope filter
            start_date: Optional start date for timestamp range
            end_date: Optional end date for timestamp range
            k: Number of results to return
            
        Returns:
            List of search results with content, score, and metadata
        """
        # Build the hybrid query
        # The query combines:
        # - knn: Vector similarity search
        # - bool.must: BM25 text match
        # - bool.filter: Metadata filters
        
        # Build filter clauses for metadata
        filter_clauses = []
        
        if source_filter:
            filter_clauses.append({"term": {"source": source_filter}})
        
        if user_scope:
            filter_clauses.append({"term": {"user_scope": user_scope}})
        
        # Timestamp range filter
        if start_date or end_date:
            date_range = {}
            if start_date:
                date_range["gte"] = start_date
            if end_date:
                date_range["lte"] = end_date
            filter_clauses.append({"range": {"timestamp": date_range}})

        # Hybrid query combining kNN and BM25
        query = {
            "query": {
                "bool": {
                    "must": [
                        {
                            "match": {
                                "content": query_text
                            }
                        }
                    ],
                    "filter": filter_clauses if filter_clauses else []
                }
            },
            "knn": {
                "field": "embedding",
                "query_vector": query_embedding,
                "k": k,
                "num_candidates": 100
            },
            "size": k,
            "track_total_hits": True
        }

        # Execute search
        response = self.client.search(index=self.index_name, **query)

        # Process results
        results = []
        hits = response.get("hits", {}).get("hits", [])

        for hit in hits:
            source = hit.get("_source", {})
            # Use the max of knn score and BM25 score, or the combined score if available
            score = hit.get("_score", 0.0)
            
            results.append({
                "content": source.get("content", ""),
                "score": score,
                "source": source.get("source", ""),
                "timestamp": source.get("timestamp", ""),
                "user_scope": source.get("user_scope", "")
            })

        return results

    def health_check(self) -> bool:
        """
        Check Elasticsearch connection health.
        
        Returns:
            True if connected and healthy, False otherwise
        """
        try:
            return self.client.ping()
        except Exception:
            return False


# Global instance for reuse
_es_client: ElasticsearchClient = None


def get_elasticsearch_client() -> ElasticsearchClient:
    """Get or create the global Elasticsearch client instance."""
    global _es_client
    if _es_client is None:
        _es_client = ElasticsearchClient()
    return _es_client
