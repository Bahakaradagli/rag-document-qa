from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    app_name: str = "RAG Document Q&A Service"
    database_url: str = "postgresql+asyncpg://postgres:postgres@localhost:5432/rag_db"
    sync_database_url: str = "postgresql://postgres:postgres@localhost:5432/rag_db"

    openai_api_key: str = "your-openai-api-key"
    openai_base_url: str = "https://api.openai.com/v1"  # swap with Ollama for local
    embedding_model: str = "text-embedding-3-small"
    chat_model: str = "gpt-4o-mini"

    chunk_size: int = 500
    chunk_overlap: int = 50
    top_k_results: int = 5
    max_file_size_mb: int = 20

    class Config:
        env_file = ".env"


settings = Settings()
