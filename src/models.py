"""Pydantic schemas/models for API requests and responses."""

from typing import List, Optional
from pydantic import BaseModel, Field


class ChatMessageModel(BaseModel):
    role: str
    text: str


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1)
    history: List[ChatMessageModel] = Field(default_factory=list)
    top_k: Optional[int] = Field(5, ge=1, le=20)


class QueryResponse(BaseModel):
    status: str
    answer: str
    confidence: float
    sources_used: int
    source_files: List[str]
    chunks_total: int
    processing_time: float


class IngestResponse(BaseModel):
    status: str
    message: str
    filename: str
    chunks_created: int
    timestamp: float


class DocumentInfo(BaseModel):
    filename: str
    chunks: int


class DeleteResponse(BaseModel):
    status: str
    message: str
    chunks_deleted: int


class AuthRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=254)
    password: str = Field(..., min_length=6, max_length=128)
    name: Optional[str] = Field(None, max_length=80)


class LoginRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=254)
    password: str = Field(..., min_length=1, max_length=128)


class AuthResponse(BaseModel):
    token: str
    user: dict


class UpdateProfileRequest(BaseModel):
    name: Optional[str] = Field(None, max_length=80)
    current_password: Optional[str] = Field(None, min_length=6, max_length=128)
    new_password: Optional[str] = Field(None, min_length=6, max_length=128)


class VerifyOtpRequest(BaseModel):
    session_id: str = Field(..., min_length=32, max_length=36)
    code: str = Field(..., min_length=6, max_length=6)


class ResendOtpRequest(BaseModel):
    session_id: str = Field(..., min_length=32, max_length=36)

