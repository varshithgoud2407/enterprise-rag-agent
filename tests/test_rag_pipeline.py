"""
Unit tests for Enterprise RAG Pipeline.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch, mock_open
import pytest

from src.rag_pipeline import RAGPipeline, RAGConfig


@pytest.fixture
def mock_pipeline():
    """RAGPipeline with all external dependencies mocked."""
    with patch("src.rag_pipeline.GoogleGenerativeAIEmbeddings"), \
         patch("src.rag_pipeline.PineconeVectorStore") as mock_vs, \
         patch("src.rag_pipeline.ChatGoogleGenerativeAI") as mock_llm:

        pipeline = RAGPipeline(config=RAGConfig(top_k=3))

        # Mock vector store similarity search
        mock_doc = MagicMock()
        mock_doc.page_content = "RAG combines retrieval with generation."
        mock_doc.metadata = {"source": "test.pdf"}
        pipeline.vector_store.similarity_search.return_value = [mock_doc]

        # Mock LLM chain response
        mock_response = MagicMock()
        mock_response.content = "RAG stands for Retrieval-Augmented Generation."
        pipeline.chain = MagicMock()
        pipeline.chain.invoke.return_value = mock_response

        yield pipeline


class TestRAGConfig:
    def test_default_config(self):
        config = RAGConfig()
        assert config.chunk_size == 512
        assert config.top_k == 5
        assert config.temperature == 0.0

    def test_custom_config(self):
        config = RAGConfig(chunk_size=256, top_k=3)
        assert config.chunk_size == 256
        assert config.top_k == 3


class TestRAGPipeline:
    def test_falls_back_to_in_memory_store_when_pinecone_unavailable(self):
        with patch("src.rag_pipeline.GoogleGenerativeAIEmbeddings"), \
             patch("src.rag_pipeline.PineconeVectorStore", side_effect=RuntimeError("index missing")), \
             patch("src.rag_pipeline.InMemoryVectorStore") as mock_memory_store, \
             patch("src.rag_pipeline.ChatGoogleGenerativeAI"):
            RAGPipeline()
            mock_memory_store.assert_called_once()

    def test_query_returns_answer_and_sources(self, mock_pipeline):
        result = mock_pipeline.query("What is RAG?")
        assert "answer" in result
        assert "sources" in result
        assert isinstance(result["sources"], list)

    def test_query_calls_similarity_search(self, mock_pipeline):
        mock_pipeline.query("test question")
        mock_pipeline.vector_store.similarity_search.assert_called_once()

    def test_query_uses_correct_top_k(self, mock_pipeline):
        mock_pipeline.query("test")
        call_args = mock_pipeline.vector_store.similarity_search.call_args
        assert call_args[1]["k"] == 3  # matches RAGConfig(top_k=3)

    def test_sources_deduplicated(self, mock_pipeline):
        doc1 = MagicMock()
        doc1.page_content = "content 1"
        doc1.metadata = {"source": "doc.pdf"}
        doc2 = MagicMock()
        doc2.page_content = "content 2"
        doc2.metadata = {"source": "doc.pdf"}  # same source
        mock_pipeline.vector_store.similarity_search.return_value = [doc1, doc2]

        result = mock_pipeline.query("test")
        assert len(result["sources"]) == 1  # deduplicated

    def test_answer_is_string(self, mock_pipeline):
        result = mock_pipeline.query("What is retrieval augmented generation?")
        assert isinstance(result["answer"], str)
        assert len(result["answer"]) > 0
