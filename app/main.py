from fastapi import FastAPI, HTTPException
from contextlib import asynccontextmanager
import uuid
from datetime import datetime

from app.models import (
    DocumentIn, SearchRequest, SearchResponse, 
    SearchResult, HealthResponse
)
from app.embeddings import get_embeddings_generator
from app.elastic import get_elasticsearch_client


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan context manager for startup and shutdown events.
    Initializes Elasticsearch index on startup.
    """
    # Startup: Initialize Elasticsearch index
    es_client = get_elasticsearch_client()
    embeddings_gen = get_embeddings_generator()
    
    try:
        # Create index with proper mapping
        es_client.create_index(embedding_dim=embeddings_gen.get_dimension())
        print(f"Elasticsearch index '{es_client.index_name}' ready.")
    except Exception as e:
        print(f"Warning: Could not connect to Elasticsearch: {e}")
    
    yield
    # Shutdown: cleanup if needed
    print("Shutting down...")


# Create FastAPI application
app = FastAPI(
    title="Agentic RAG Hybrid Retrieval Demo",
    description="""
    A minimal production-style hybrid retrieval system demonstrating:
    - BM25 keyword search
    - Vector similarity search (kNN)
    - Metadata filtering
    - Hybrid scoring
    
    This system uses Elasticsearch as a unified memory backbone for Agentic RAG.
    """,
    version="1.0.0",
    lifespan=lifespan
)


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """
    Health check endpoint.
    
    Returns:
        HealthResponse with status and Elasticsearch connection status.
    """
    es_client = get_elasticsearch_client()
    es_connected = es_client.health_check()
    
    return HealthResponse(
        status="healthy" if es_connected else "unhealthy",
        elasticsearch_connected=es_connected,
        message="Elasticsearch is connected and ready." if es_connected 
                else "Could not connect to Elasticsearch."
    )


@app.post("/index", response_model=dict)
async def index_document(document: DocumentIn):
    """
    Index a document with its embedding and metadata.
    
    This endpoint:
    1. Generates embedding for the document content using sentence-transformers
    2. Stores the document with embedding + metadata in Elasticsearch
    
    Args:
        document: DocumentIn with content, source, timestamp, user_scope
        
    Returns:
        Dictionary with indexed document ID
    """
    try:
        # Get instances
        embeddings_gen = get_embeddings_generator()
        es_client = get_elasticsearch_client()
        
        # Generate embedding for the document content
        embedding = embeddings_gen.generate_embedding(document.content)
        
        # Generate unique document ID
        doc_id = str(uuid.uuid4())
        
        # Index document with embedding and metadata
        indexed_id = es_client.index_document(
            doc_id=doc_id,
            content=document.content,
            embedding=embedding,
            source=document.source,
            timestamp=document.timestamp,
            user_scope=document.user_scope
        )
        
        return {
            "status": "indexed",
            "document_id": indexed_id,
            "source": document.source,
            "timestamp": document.timestamp,
            "user_scope": document.user_scope,
            "embedding_dim": len(embedding)
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to index document: {str(e)}")


@app.post("/search", response_model=SearchResponse)
async def hybrid_search(request: SearchRequest):
    """
    Perform hybrid search combining kNN and BM25 with metadata filters.
    
    This endpoint:
    1. Generates query embedding using sentence-transformers
    2. Performs kNN search on embedding field for semantic similarity
    3. Performs BM25 match on content field for keyword matching
    4. Applies metadata filters (source, user_scope, timestamp range)
    5. Returns top results with combined scores
    
    The hybrid scoring combines both kNN and BM25 relevance scores to provide
    both semantic and keyword matching capabilities.
    
    Args:
        request: SearchRequest with query and optional filters
        
    Returns:
        SearchResponse with top results including content, score, and metadata
    """
    try:
        # Get instances
        embeddings_gen = get_embeddings_generator()
        es_client = get_elasticsearch_client()
        
        # Generate query embedding
        query_embedding = embeddings_gen.generate_embedding(request.query)
        
        # Perform hybrid search with filters
        results = es_client.search(
            query_embedding=query_embedding,
            query_text=request.query,
            source_filter=request.source_filter,
            user_scope=request.user_scope,
            start_date=request.start_date,
            end_date=request.end_date,
            k=5
        )
        
        # Convert to response models
        search_results = [
            SearchResult(
                content=result["content"],
                score=result["score"],
                source=result["source"],
                timestamp=result["timestamp"],
                user_scope=result["user_scope"]
            )
            for result in results
        ]
        
        return SearchResponse(
            results=search_results,
            total=len(search_results)
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
