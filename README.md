# Agentic RAG Hybrid Retrieval Demo

A minimal production-style hybrid retrieval system demonstrating unified memory architecture using Elasticsearch as the backbone for Agentic RAG applications.

## Features

- **BM25 Keyword Search**: Traditional text matching using Elasticsearch's BM25 algorithm
- **Vector Similarity Search (kNN)**: Dense vector search using cosine similarity
- **Metadata Filtering**: Filter by source, user_scope, and timestamp range
- **Hybrid Scoring**: Combines both kNN and BM25 scores for optimal relevance
- **RESTful API**: FastAPI with automatic Swagger UI documentation

## Tech Stack

- **Backend**: Python 3.11, FastAPI
- **Search Engine**: Elasticsearch 8+
- **Embeddings**: sentence-transformers (all-MiniLM-L6-v2, 384 dimensions)
- **Client**: Official elasticsearch Python client

## Project Structure

```
agentic-rag-demo/
├── app/
│   ├── __init__.py          # Package initializer
│   ├── main.py              # FastAPI application and endpoints
│   ├── elastic.py           # Elasticsearch client and hybrid search logic
│   ├── embeddings.py        # Sentence-transformers embeddings generator
│   └── models.py            # Pydantic models for requests/responses
├── Dockerfile               # Docker image definition
├── requirements.txt         # Python dependencies
├── .env.example             # Environment variables template
└── README.md                # This file
```

## Setup Instructions

### Prerequisites

- Python 3.11+
- Elasticsearch 8+ running locally or remotely
- Docker (optional, for containerized deployment)

### Local Development Setup

1. **Clone or navigate to the project directory**

2. **Create a virtual environment** (recommended):
   
```
bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   
```

3. **Install dependencies**:
   
```
bash
   pip install -r requirements.txt
   
```

4. **Configure environment variables**:
   
```
bash
   cp .env.example .env
   # Edit .env with your Elasticsearch configuration
   
```

5. **Start Elasticsearch** (if not already running):
   
```
bash
   # Using Docker
   docker run -p 9200:9200 -e "discovery.type=single-node" \
      -e "xpack.security.enabled=false" elasticsearch:8.12.0
   
```

6. **Run the application**:
   
```
bash
   uvicorn app.main:app --reload
   
```

7. **Access the API documentation**:
   - Swagger UI: http://localhost:8000/docs
   - ReDoc: http://localhost:8000/redoc

### Docker Deployment

1. **Build the Docker image**:
   
```
bash
   docker build -t agentic-rag-demo .
   
```

2. **Run the container**:
   
```
bash
   docker run -p 8000:8000 \
     -e ES_HOST=http://elasticsearch:9200 \
     --network host \
     agentic-rag-demo
   
```

   Or with docker-compose, create a `docker-compose.yml`:
   
```
yaml
   version: '3.8'
   services:
     elasticsearch:
       image: elasticsearch:8.12.0
       environment:
         - discovery.type=single-node
         - xpack.security.enabled=false
       ports:
         - "9200:9200"
   
     app:
       build: .
       ports:
         - "8000:8000"
       environment:
         - ES_HOST=http://elasticsearch:9200
       depends_on:
         - elasticsearch
   
```

3. **Run with docker-compose**:
   
```
bash
   docker-compose up --build
   
```

## API Endpoints

### Health Check

```
bash
GET /health
```

Response:
```
json
{
  "status": "healthy",
  "elasticsearch_connected": true,
  "message": "Elasticsearch is connected and ready."
}
```

### Index Document

```
bash
POST /index
```

Request body:
```
json
{
  "content": "The policy states that clause 4 has been updated with new compliance requirements.",
  "source": "policy",
  "timestamp": "2025-02-01",
  "user_scope": "admin"
}
```

Response:
```
json
{
  "status": "indexed",
  "document_id": "uuid-here",
  "source": "policy",
  "timestamp": "2025-02-01",
  "user_scope": "admin",
  "embedding_dim": 384
}
```

### Hybrid Search

```
bash
POST /search
```

Request body:
```
json
{
  "query": "clause 4 updated policy",
  "source_filter": "policy",
  "user_scope": "admin",
  "start_date": "2024-01-01"
}
```

Response:
```
json
{
  "results": [
    {
      "content": "The policy states that clause 4 has been updated...",
      "score": 8.5,
      "source": "policy",
      "timestamp": "2025-02-01",
      "user_scope": "admin"
    }
  ],
  "total": 1
}
```

## Example curl Commands

### Check health:
```
bash
curl -X GET "http://localhost:8000/health"
```

### Index a document:
```
bash
curl -X POST "http://localhost:8000/index" \
  -H "Content-Type: application/json" \
  -d '{
    "content": "The policy states that clause 4 has been updated with new compliance requirements.",
    "source": "policy",
    "timestamp": "2025-02-01",
    "user_scope": "admin"
  }'
```

### Search with filters:
```
bash
curl -X POST "http://localhost:8000/search" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "clause 4 updated policy",
    "source_filter": "policy",
    "user_scope": "admin",
    "start_date": "2024-01-01"
  }'
```

## Hybrid Search Logic Explained

The hybrid search combines two complementary retrieval methods:

### 1. kNN Vector Search
- Generates embeddings for the query using sentence-transformers (all-MiniLM-L6-v2)
- Performs cosine similarity search on the dense_vector field
- Captures semantic similarity (meaning-based matching)

### 2. BM25 Keyword Search
- Matches query terms against the text field
- Uses Elasticsearch's BM25 algorithm for relevance scoring
- Captures exact keyword matches

### 3. Metadata Filtering
- **source**: Filter by document source (e.g., policy, docs, knowledge)
- **user_scope**: Access control filter (e.g., admin, user, guest)
- **timestamp**: Date range filter for temporal filtering

### 4. Score Combination
The system returns results with scores from both kNN and BM25, allowing you to:
- Weight semantic similarity vs keyword matching
- Filter results based on metadata
- Get the best of both worlds in a single query

### Elasticsearch Query Structure
```
json
{
  "query": {
    "bool": {
      "must": [{ "match": { "content": query_text } }],
      "filter": [
        { "term": { "source": source_filter } },
        { "term": { "user_scope": user_scope } },
        { "range": { "timestamp": { "gte": start_date } } }
      ]
    }
  },
  "knn": {
    "field": "embedding",
    "query_vector": query_embedding,
    "k": 5
  }
}
```

## Deployment to Render/Railway

### Render
1. Connect your repository to Render
2. Set the following:
   - Build Command: `pip install -r requirements.txt`
   - Start Command: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
   - Environment Variables: Add `ES_HOST` pointing to your Elasticsearch instance

### Railway
1. Connect your repository to Railway
2. Add a Elasticsearch plugin or use a managed service
3. Set the `ES_HOST` environment variable
4. Deploy with the default settings

## Constraints & Notes

- This is a **real implementation**, not a mock. It performs actual vector search and BM25 matching.
- Embeddings are generated using `all-MiniLM-L6-v2` which produces 384-dimensional vectors.
- The system uses Elasticsearch's dense_vector type for kNN search.
- No external vector database is required - Elasticsearch handles both text and vector search.
- Total code is kept under 500 lines for maintainability.

## License

MIT License
# Blogathon
# Blogathon
