from pydantic import BaseModel, Field
from typing import Optional, List
from datetime import date


class DocumentIn(BaseModel):
    """Model for document ingestion request."""
    content: str = Field(..., description="Document content text")
    source: str = Field(..., description="Source of the document (e.g., policy, docs)")
    timestamp: str = Field(..., description="Document timestamp in ISO format")
    user_scope: str = Field(..., description="User scope/access level")


class SearchRequest(BaseModel):
    """Model for hybrid search request."""
    query: str = Field(..., description="Search query text")
    source_filter: Optional[str] = Field(None, description="Filter by source")
    user_scope: Optional[str] = Field(None, description="Filter by user scope")
    start_date: Optional[str] = Field(None, description="Filter by start date (ISO format)")
    end_date: Optional[str] = Field(None, description="Filter by end date (ISO format)")


class SearchResult(BaseModel):
    """Model for individual search result."""
    content: str
    score: float
    source: str
    timestamp: str
    user_scope: str


class SearchResponse(BaseModel):
    """Model for search response."""
    results: List[SearchResult]
    total: int


class HealthResponse(BaseModel):
    """Model for health check response."""
    status: str
    elasticsearch_connected: bool
    message: Optional[str] = None
