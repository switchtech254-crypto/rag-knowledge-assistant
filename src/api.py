import logging
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict,Field
from transformers import AutoTokenizer

from src.embeddings import BGEEmbedder
from src.generation import GeminiGenerator, answer_question
from src.retrievals import HybridRetriever

#------------------------------
#CONFIGURATION
#------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACT_DIR = PROJECT_ROOT / "data" / "artifacts"

TOKENIZER_NAME = "Qwen/Qwen3-4B-Instruct-2507"

CANDIDATE_DEPTH = 20
CONTEXT_BUDGET = 2000

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

#------------------------------
#API SCHEMAS
#------------------------------

class ChatRequest(BaseModel):
    """incoming chat message"""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    query: str = Field(min_length=1, max_length=10000)

class ChatResponse(BaseModel):
    """structured response consumed by the nextjs frontend"""

    query: str
    answer: str
    answer_type: str
    citation_integrity_passed: bool
    invalid_citations: list[str]

    sources: list[dict[str, Any]]

    retrieval_candidate_count: int
    included_count: int
    context_token_count: int
    context_budget: int
    skipped_chunk_ids: list[str]

    timings: dict[str, float]


#---------------------------------
#JSON CONVERSION
#---------------------------------
def make_json_safe(value):
    """Convert NumPy and nested values into JSON-compatible values."""

    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, Path):
        return str(value)

    if isinstance(value, dict):
        return {
            str(key): make_json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [make_json_safe(item) for item in value]

    return value


#--------------------------------------
#APPLICATION LIFECYCLE
#--------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """load shared RAG components once when the API starts"""

    logger.info("Start RAG knowledge assitant API")

    logger.info("loading BGE-M3 ...")
    embedder = BGEEmbedder()

    logger.info("Loading hybrid retrieval artifacts ...")
    retriever = HybridRetriever.from_artifacts(embedder=embedder, artifact_dir=ARTIFACT_DIR)

    logger.info("Loading context tokenizer ...")
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)

    logger.info("Initializing Gemini ...")
    generator = GeminiGenerator()

    app.state.embedder = embedder
    app.state.retriever = retriever
    app.state.tokenizer = tokenizer
    app.state.generator = generator

    #prevent simultanious questions from competing for the shared local embedding model and gemini client
    app.state.rag_lock = threading.Lock()

    app.state.ready = True

    logger.info("RAG knowledge assistant is ready")

    try:
        yield
    finally:
        app.state.ready = False
        generator.close()
        logger.info("Gemini client closed")
        logger.info("RAG knowledge assistant stopped")


#-------------------------------------------
#FASTAPI APPLICATION
#-------------------------------------------

app = FastAPI(title="RAG knowledge assistant API", description="Hybrid retrieval augmented API", version="1.0.0", lifespan=lifespan)

#-------------------------------------
#CORS
#-------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


#-----------------------------------
#HEALTH CHECK
#-----------------------------------

@app.get("/")
def root():
    return {
        "application": "RAG knowledge assistant",
        "status": "running",
        "docs": "/docs"
    }

@app.get("/health")
def health(request: Request):
    ready = getattr(request.app.state, "ready", False)

    return {
        "status": "healthy" if ready else "initializing",
        "ready": ready
    }


#----------------------------------
#CHAT ENDPOINT
#----------------------------------

@app.post("/api/v1/chat", response_model=ChatResponse)
def chat(payload: ChatRequest, request:Request):
    """Process a request through the existing RAG pipeline"""

    if not getattr(request.app.state, "ready", False):
        raise HTTPException(status_code=503, detail="RAG assistant is not ready")

    try:
        with request.app.state.rag_lock:

            result = answer_question(
                query=payload.query,
                retriever=request.app.state.retriever,
                tokenizer=request.app.state.tokenizer,
                generator=request.app.state.generator,
                candidate_depth=CANDIDATE_DEPTH,
                context_budget=CONTEXT_BUDGET,

            )

            source_map = result.get("source_map") or {}

            sources = []

            for source_id, source in source_map.items():
                sources.append({
                    "source_id": source_id,
                    "chunk_id": source.get("chunk_id"),
                    "document_name": source.get("document_name"),
                    "section": source.get("section"),
                    "pages": source.get("pages") or [],
                    "rank": source.get("rank"),
                    "retrieval_score": source.get("retrieval_score"),
                    "dense_score": source.get("dense_score"),
                    "bm25_score": source.get("bm25_score"),
                })

            retrieval_results = result.get('retrieval_results') or []
            evidence = result.get('evidence') or []
            timings = result.get('timings') or {}

            response = {
                "query": result['query'],
                "answer": result['answer'],
                "answer_type": result['answer_type'],
                "citation_integrity_passed": result['citation_integrity_passed'],
                "invalid_citations": result.get('invalid_citations') or [],

                "sources": sources,

                "retrieval_candidate_count": len(retrieval_results),
                "included_count": len(evidence),
                "context_token_count": result.get("token_count", 0),
                "context_budget": result.get("context_budget", CONTEXT_BUDGET),
                "skipped_chunk_ids": result.get("skipped_chunk_ids") or [],

                "timings": timings,

            }

            return make_json_safe(response)
        
    except HTTPException:
        raise

    except Exception:
        logger.exception("RAG processing failed")

        raise HTTPException(status_code=500, detail="an error occured while processing your question")

    