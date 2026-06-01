import os
from dotenv import load_dotenv

load_dotenv()

class Settings:
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "learner002")
    openai_base_url: str = os.getenv("OPENAI_BASE_URL", "https://keygateway.arshnivlabs.com/v1")
    chat_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"
    chroma_persist_dir: str = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
    chunk_size: int = 1000
    chunk_overlap: int = 150
    retrieval_k: int = 6

settings = Settings()
