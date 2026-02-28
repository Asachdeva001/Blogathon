# Agentic RAG Hybrid Retrieval Demo - Implementation Plan

## Project Overview
Build a minimal production-style hybrid retrieval system using FastAPI and Elasticsearch with:
- BM25 keyword search
- Vector similarity search (kNN)
- Metadata filtering
- Hybrid scoring

## Files to Create

### 1. requirements.txt
- fastapi
- uvicorn
- elasticsearch
- sentence-transformers
- python-dotenv
- pydantic

### 2. app/__init__.py
- Empty package initializer

### 3. app/models.py
- DocumentIn model (content, source, timestamp, user_scope)
- SearchRequest model (query, source_filter, user_scope, start_date, end_date)
- SearchResult model (content, score, source, timestamp, user_scope)
- HealthResponse model (status, elasticsearch_connected)

### 4. app/embeddings.py
- EmbeddingsGenerator class using sentence-transformers (all-MiniLM-L6-v2)
- generate_embedding(text) -> list[float]

### 5. app/elastic.py
- ElasticsearchClient class
- create_index() - creates agentic-rag-memory index with proper mapping
- index_document(doc) - stores document with embedding + metadata
- search(query_embedding, query_text, filters) - performs hybrid search
- health_check() - verifies Elasticsearch connection

### 6. app/main.py
- FastAPI application
- POST /index - Document ingestion endpoint
- POST /search - Hybrid search endpoint
- GET /health - Health check endpoint

### 7. Dockerfile
- Python 3.11 base image
- Install dependencies
- Expose port 8000
- Run uvicorn

### 8. README.md
- Setup instructions
- How to run locally
- How to run with Docker
- Example curl commands
- Explanation of hybrid search logic

### 9. .env.example
- ES_HOST=http://localhost:9200
- ES_INDEX=agentic-rag-memory

## Implementation Order
1. Create requirements.txt
2. Create app package and models.py
3. Create embeddings.py
4. Create elastic.py with hybrid search logic
5. Create main.py with all endpoints
6. Create Dockerfile
7. Create README.md
8. Create .env.example
