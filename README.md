# Enterprise RAG Pipeline

Production-grade Retrieval-Augmented Generation system. Ingest documents, index them into a vector store, and query them with natural language — responses are grounded in retrieved context, not hallucinated.

## Architecture

```
Document (PDF/TXT)
    │
    ▼
┌──────────────┐
│  Text Loader │
│  + Splitter  │  chunk_size=512, overlap=64
└──────┬───────┘
       │
┌──────▼───────────────┐
│  Gemini Embeddings   │  models/embedding-001
└──────┬───────────────┘
       │
┌──────▼───────────────┐
│   Pinecone Vector DB │  millisecond-latency semantic search
└──────┬───────────────┘
       │
  User Question
       │
┌──────▼───────────────┐
│  Similarity Search   │  top_k=5 most relevant chunks
└──────┬───────────────┘
       │
┌──────▼───────────────┐
│  Gemini 1.5 Flash + RAG │  grounded, source-cited answer
│  Prompt              │
└──────────────────────┘
```

## Tech Stack

- **LLM**: Google Gemini 1.5 Flash
- **Embeddings**: Google Gemini Embedding-001
- **Vector DB**: Pinecone
- **Orchestration**: LangChain
- **API**: FastAPI
- **Infra**: Docker, GitHub Actions CI/CD

## Setup

```bash
git clone https://github.com/varshithgoud2407/enterprise-rag-pipeline
cd enterprise-rag-pipeline
pip install -r requirements.txt
cp .env.example .env  # add GEMINI_API_KEY, PINECONE_API_KEY

pytest tests/ -v
uvicorn api.main:app --reload
```

## API

```bash
# Ingest a document
curl -X POST http://localhost:8000/ingest \
  -F "file=@your_document.pdf"

# Query
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the main findings?"}'
```
