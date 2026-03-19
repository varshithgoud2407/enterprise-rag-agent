"""
Enterprise RAG Pipeline
End-to-end Retrieval-Augmented Generation system with ingestion,
semantic search, and LLM-powered answer generation.
"""

from __future__ import annotations

import hashlib
import logging
import os
from dataclasses import dataclass
from math import sqrt
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.embeddings import Embeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)


class FallbackEmbeddings(Embeddings):
    """Use Gemini embeddings when available and fall back to a local deterministic embedding."""

    def __init__(self, primary: Embeddings, dimensions: int = 256):
        self.primary = primary
        self.dimensions = dimensions

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        try:
            return self.primary.embed_documents(texts)
        except Exception as exc:
            logger.warning("Falling back to local embeddings for documents: %s", exc)
            return [self._embed_text(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        try:
            return self.primary.embed_query(text)
        except Exception as exc:
            logger.warning("Falling back to a local embedding for query: %s", exc)
            return self._embed_text(text)

    def _embed_text(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for token in text.lower().split():
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = digest[0] % self.dimensions
            weight = 1.0 + (digest[1] / 255.0)
            sign = 1.0 if digest[2] % 2 == 0 else -1.0
            vector[index] += sign * weight

        magnitude = sqrt(sum(value * value for value in vector)) or 1.0
        return [value / magnitude for value in vector]


@dataclass
class RAGConfig:
    chunk_size: int = 512
    chunk_overlap: int = 64
    top_k: int = 5
    model: str = "gemini-1.5-flash"
    temperature: float = 0.0
    index_name: str = "enterprise-rag"


RAG_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a precise, helpful assistant. Answer the question using ONLY
the provided context. If the answer is not in the context, say "I don't have enough
information to answer this." Do not fabricate information.

Context:
{context}"""),
    ("human", "{question}"),
])


class RAGPipeline:
    """
    Production-grade RAG pipeline with document ingestion,
    vector storage and grounded answer generation.

    Attributes:
        config: Pipeline configuration (chunk size, top_k, model, etc.)
    """

    def __init__(self, config: RAGConfig | None = None):
        self.config = config or RAGConfig()
        self.embeddings = FallbackEmbeddings(
            GoogleGenerativeAIEmbeddings(
                model="models/embedding-001",
                google_api_key=os.getenv("GEMINI_API_KEY"),
            )
        )
        self.vector_store = self._build_vector_store()
        self.llm = ChatGoogleGenerativeAI(
            model=self.config.model,
            temperature=self.config.temperature,
            google_api_key=os.getenv("GEMINI_API_KEY"),
        )
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
        )
        self.chain = RAG_PROMPT | self.llm

    def _build_vector_store(self):
        try:
            return PineconeVectorStore(
                index_name=self.config.index_name,
                embedding=self.embeddings,
                pinecone_api_key=os.getenv("PINECONE_API_KEY"),
            )
        except Exception as exc:
            logger.warning(
                "Falling back to in-memory vector store because Pinecone index '%s' is unavailable: %s",
                self.config.index_name,
                exc,
            )
            return InMemoryVectorStore(self.embeddings)

    def ingest(self, file_path: str | Path) -> int:
        """
        Load, chunk and index a document into the vector store.

        Args:
            file_path: Path to a .pdf or .txt file.

        Returns:
            Number of chunks indexed.
        """
        path = Path(file_path)
        loader = PyPDFLoader(str(path)) if path.suffix == ".pdf" else TextLoader(str(path))
        docs = loader.load()
        chunks = self.splitter.split_documents(docs)
        self.vector_store.add_documents(chunks)
        logger.info("Indexed %d chunks from %s", len(chunks), path.name)
        return len(chunks)

    def query(self, question: str) -> dict[str, str | list]:
        """
        Retrieve relevant chunks and generate a grounded answer.

        Args:
            question: Natural language question.

        Returns:
            Dict with 'answer' and 'sources'.
        """
        docs = self.vector_store.similarity_search(question, k=self.config.top_k)
        if not docs:
            return {"answer": "I don't have enough information to answer this.", "sources": []}

        context = "\n\n".join(
            f"[Source {i + 1} - {doc.metadata.get('source', 'unknown')}]:\n{doc.page_content}"
            for i, doc in enumerate(docs)
        )
        sources = list({doc.metadata.get("source", "unknown") for doc in docs})

        try:
            response = self.chain.invoke({"question": question, "context": context})
            answer = response.content
        except Exception as exc:
            logger.warning("Falling back to a local extractive answer: %s", exc)
            answer = self._build_fallback_answer(docs)

        return {"answer": answer, "sources": sources}

    def _build_fallback_answer(self, docs) -> str:
        snippets = []
        for doc in docs[: min(len(docs), 3)]:
            snippet = " ".join(doc.page_content.split())
            if snippet:
                snippets.append(snippet[:300])

        if not snippets:
            return "I don't have enough information to answer this."

        return "Retrieved context:\n\n" + "\n\n".join(snippets)
