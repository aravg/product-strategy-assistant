from typing import List
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from backend.config import settings


class VectorStore:
    def __init__(self):
        self._embeddings = OpenAIEmbeddings(
            model=settings.embedding_model,
            openai_api_key=settings.openai_api_key,
            openai_api_base=settings.openai_base_url,
        )
        self._store: Chroma | None = None

    def add_documents(self, docs: List[Document]) -> None:
        if not docs:
            return
        if self._store is None:
            self._store = Chroma.from_documents(
                docs,
                self._embeddings,
                persist_directory=settings.chroma_persist_dir,
                collection_name="strategy_docs",
            )
        else:
            self._store.add_documents(docs)

    def similarity_search(self, query: str, k: int | None = None) -> List[Document]:
        if self._store is None:
            return []
        k = k or settings.retrieval_k
        return self._store.similarity_search(query, k=k)

    def get_context(self, query: str, k: int | None = None) -> str:
        docs = self.similarity_search(query, k=k)
        if not docs:
            return "No relevant context found."
        return "\n\n---\n\n".join(d.page_content for d in docs)

    def clear(self) -> None:
        if self._store is not None:
            self._store.delete_collection()
            self._store = None

    @property
    def is_ready(self) -> bool:
        return self._store is not None
