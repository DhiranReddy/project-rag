"""
Configuration module for the RAG system.
Loads settings from environment variables with sensible defaults.
"""

import os
import logging
from pathlib import Path
from dataclasses import dataclass, field
from dotenv import load_dotenv

load_dotenv(override=True)
logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".txt", ".pdf", ".docx", ".csv", ".html", ".htm", ".md"}


@dataclass
class Settings:
    """Application settings loaded from environment variables."""

    # Model provider: "azure" or "huggingface"
    model_provider: str = field(default_factory=lambda: os.getenv("MODEL_PROVIDER", "azure").strip().lower())

    # Answer-generation provider. Defaults to MODEL_PROVIDER so existing
    # deployments keep their current behavior. Set to "groq" to retain local
    # Hugging Face embeddings while generating answers through Groq.
    chat_provider: str = field(
        default_factory=lambda: os.getenv(
            "CHAT_PROVIDER", os.getenv("MODEL_PROVIDER", "azure")
        ).strip().lower()
    )

    # Azure OpenAI
    azure_openai_endpoint: str = field(default_factory=lambda: os.getenv("AZURE_OPENAI_ENDPOINT", ""))
    azure_openai_api_key: str = field(default_factory=lambda: os.getenv("AZURE_OPENAI_API_KEY", ""))
    azure_openai_api_version: str = field(default_factory=lambda: os.getenv("AZURE_OPENAI_API_VERSION", "2024-08-01-preview"))
    embedding_deployment: str = field(default_factory=lambda: os.getenv("AZURE_DEPLOYMENT_NAME", "text-embedding-ada-002"))
    chat_deployment: str = field(default_factory=lambda: os.getenv("AZURE_CHAT_DEPLOYMENT_NAME", "gpt-35-turbo"))

    # Hugging Face
    huggingface_api_token: str = field(default_factory=lambda: os.getenv("HUGGINGFACEHUB_API_TOKEN", os.getenv("HF_TOKEN", "")))
    huggingface_chat_model: str = field(default_factory=lambda: os.getenv("HUGGINGFACE_CHAT_MODEL", "openai/gpt-oss-20b:fastest"))
    huggingface_embedding_model: str = field(default_factory=lambda: os.getenv("HUGGINGFACE_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"))
    huggingface_task: str = field(default_factory=lambda: os.getenv("HUGGINGFACE_TASK", "chat-completion").strip().lower())
    huggingface_use_inference_api: bool = field(default_factory=lambda: os.getenv("HUGGINGFACE_USE_INFERENCE_API", "false").lower() == "true")
    model_temperature: float = field(default_factory=lambda: float(os.getenv("MODEL_TEMPERATURE", "0.3")))

    # Groq (OpenAI-compatible chat API)
    groq_api_key: str = field(default_factory=lambda: os.getenv("GROQ_API_KEY", "").strip())
    groq_model: str = field(default_factory=lambda: os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip())
    groq_base_url: str = field(default_factory=lambda: os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1").strip())

    # MongoDB
    mongodb_connection_string: str = field(default_factory=lambda: os.getenv("MONGODB_CONNECTION_STRING", "mongodb://localhost:27017/"))
    mongodb_password: str = field(default_factory=lambda: os.getenv("MONGODB_PASSWORD", ""))
    mongodb_database_name: str = field(default_factory=lambda: os.getenv("MONGODB_DATABASE_NAME", "rag_documents"))
    mongodb_collection_name: str = field(default_factory=lambda: os.getenv("MONGODB_COLLECTION_NAME", "document_chunks"))
    vector_search_index_name: str = field(default_factory=lambda: os.getenv("VECTOR_SEARCH_INDEX_NAME", "vector_index"))
    similarity_threshold: float = field(default_factory=lambda: float(os.getenv("SIMILARITY_THRESHOLD", "0.7")))

    # Chunking
    chunk_size: int = field(default_factory=lambda: int(os.getenv("CHUNK_SIZE", "1000")))
    chunk_overlap: int = field(default_factory=lambda: int(os.getenv("CHUNK_OVERLAP", "200")))
    top_k_results: int = field(default_factory=lambda: int(os.getenv("DEFAULT_TOP_K", "5")))

    # Demo mode
    demo_mode: bool = field(default_factory=lambda: os.getenv("DEMO_MODE", "false").lower() == "true")

    # Auth
    auth_secret_key: str = field(default_factory=lambda: os.getenv("AUTH_SECRET_KEY", "dev-secret-change-before-deploy"))
    auth_token_hours: int = field(default_factory=lambda: int(os.getenv("AUTH_TOKEN_HOURS", "24")))
    auth0_domain: str = field(default_factory=lambda: os.getenv("AUTH0_DOMAIN", "").strip())
    auth0_client_id: str = field(default_factory=lambda: os.getenv("AUTH0_CLIENT_ID", "").strip())
    auth0_client_secret: str = field(default_factory=lambda: os.getenv("AUTH0_CLIENT_SECRET", "").strip())
    backend_url: str = field(default_factory=lambda: os.getenv("BACKEND_URL", "http://localhost:8000").strip())

    # Razorpay Payments
    razorpay_key_id: str = field(default_factory=lambda: os.getenv("RAZORPAY_KEY_ID", ""))
    razorpay_key_secret: str = field(default_factory=lambda: os.getenv("RAZORPAY_KEY_SECRET", ""))
    razorpay_webhook_secret: str = field(default_factory=lambda: os.getenv("RAZORPAY_WEBHOOK_SECRET", ""))
    razorpay_pro_amount_paise: int = field(default_factory=lambda: int(os.getenv("RAZORPAY_PRO_AMOUNT_PAISE", "83000")))
    frontend_url: str = field(default_factory=lambda: os.getenv("FRONTEND_URL", "http://localhost:3000"))

    # Upload limits
    max_upload_mb: int = field(default_factory=lambda: int(os.getenv("MAX_UPLOAD_MB", "50")))

    # Rate Limits (free tier)
    rate_limit_free_uploads: int = field(default_factory=lambda: int(os.getenv("RATE_LIMIT_FREE_UPLOADS", "5")))
    rate_limit_free_queries: int = field(default_factory=lambda: int(os.getenv("RATE_LIMIT_FREE_QUERIES", "35")))

    # Appwrite Settings
    appwrite_endpoint: str = field(default_factory=lambda: os.getenv("APPWRITE_ENDPOINT", "https://cloud.appwrite.io/v1").strip())
    appwrite_project_id: str = field(default_factory=lambda: os.getenv("APPWRITE_PROJECT_ID", "").strip())
    appwrite_api_key: str = field(default_factory=lambda: os.getenv("APPWRITE_API_KEY", "").strip())
    appwrite_bucket_id: str = field(default_factory=lambda: os.getenv("APPWRITE_BUCKET_ID", "").strip())

    # SMTP Email Configuration for OTP Verification
    smtp_host: str = field(default_factory=lambda: os.getenv("SMTP_HOST", "smtp.gmail.com").strip())
    smtp_port: int = field(default_factory=lambda: int(os.getenv("SMTP_PORT", "587")))
    smtp_username: str = field(default_factory=lambda: os.getenv("SMTP_USERNAME", "").strip())
    smtp_password: str = field(default_factory=lambda: os.getenv("SMTP_PASSWORD", "").strip())
    smtp_sender: str = field(default_factory=lambda: os.getenv("SMTP_SENDER", "").strip())
    otp_expiry_minutes: int = field(default_factory=lambda: int(os.getenv("OTP_EXPIRY_MINUTES", "5")))

    def __post_init__(self):
        # Auto-generate secure token key if default or empty
        if not self.auth_secret_key or self.auth_secret_key == "dev-secret-change-before-deploy":
            import secrets
            self.auth_secret_key = secrets.token_hex(32)
            logger.warning("AUTH_SECRET_KEY was not configured securely. Auto-generated a secure transient token key for this session.")

        # Replace password placeholder
        if self.mongodb_password and "<db_password>" in self.mongodb_connection_string:
            self.mongodb_connection_string = self.mongodb_connection_string.replace("<db_password>", self.mongodb_password)

        # Validate provider
        if self.model_provider not in {"azure", "huggingface"}:
            raise ValueError("MODEL_PROVIDER must be 'azure' or 'huggingface'")

        if self.chat_provider not in {"azure", "huggingface", "groq"}:
            raise ValueError("CHAT_PROVIDER must be 'azure', 'huggingface', or 'groq'")

        if self.model_provider == "azure":
            if not self.azure_openai_endpoint or not self.azure_openai_api_key:
                raise ValueError("Azure provider requires AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_API_KEY")
        else:
            if not self.huggingface_api_token or self.huggingface_api_token.startswith("your-"):
                raise ValueError("Hugging Face provider requires HUGGINGFACEHUB_API_TOKEN")
            if self.huggingface_task not in {"text-generation", "chat-completion", "conversational", "chat"}:
                raise ValueError("HUGGINGFACE_TASK must be 'text-generation' or 'chat-completion'")

        if self.chat_provider == "groq":
            if not self.groq_api_key or self.groq_api_key.startswith("your-"):
                raise ValueError("Groq chat provider requires GROQ_API_KEY")
            if not self.groq_model:
                raise ValueError("Groq chat provider requires GROQ_MODEL")

        logger.info(
            "Settings loaded: embedding_provider=%s, chat_provider=%s, db=%s",
            self.model_provider,
            self.chat_provider,
            self.mongodb_database_name,
        )
