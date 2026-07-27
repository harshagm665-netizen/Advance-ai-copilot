import logging
import os
from typing import Dict, Any, Optional
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field

# Import our system components
try:
    from src.memory.episodic_memory import EpisodicMemoryManager
    from src.agent.guardrails import EnterpriseGuardrails
    from src.retrieval.hybrid_search import HybridRetrievalEngine
except ImportError:
    # Fallback for container structure if needed
    pass

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Savage Sentinel Autonomous AI Copilot API",
    version="1.0.0",
    description="Enterprise-grade hardware robotics copilot powered by LangGraph, Qdrant RRF, Redis VSS, and HyDE."
)

# Initialize core services on startup
memory_manager = None
guardrails = None
retriever = None

@app.on_event("startup")
async def startup_event():
    global memory_manager, guardrails, retriever
    logger.info("Initializing production API services...")
    
    redis_host = os.environ.get("REDIS_HOST", "localhost")
    qdrant_host = os.environ.get("QDRANT_HOST", "localhost")
    
    try:
        memory_manager = EpisodicMemoryManager(redis_host=redis_host)
    except Exception as e:
        logger.warning(f"Could not connect to Redis: {e}")

    try:
        guardrails = EnterpriseGuardrails()
    except Exception as e:
        logger.warning(f"Could not initialize guardrails: {e}")

    try:
        retriever = HybridRetrievalEngine(qdrant_host=qdrant_host)
    except Exception as e:
        logger.warning(f"Could not connect to Qdrant: {e}")

    logger.info("Production API startup complete.")


class QueryRequest(BaseModel):
    user_id: str = Field(..., description="Unique user or robot operator identifier")
    query: str = Field(..., description="Engineering prompt or hardware troubleshooting question")


class QueryResponse(BaseModel):
    status: str
    user_id: str
    query: str
    response: str
    memory_injected: bool


@app.get("/health", status_code=status.HTTP_200_OK)
async def health_check():
    return {
        "status": "healthy",
        "service": "savage-sentinel-copilot-api",
        "architecture": "LangGraph + Qdrant RRF + Redis VSS + HyDE"
    }


@app.post("/api/v1/copilot/query", response_model=QueryResponse)
async def process_copilot_query(payload: QueryRequest):
    """
    Main enterprise endpoint: Inspects guardrails, loads episodic memory, 
    executes multi-query RAG search, and returns structured copilot intelligence.
    """
    logger.info(f"Received API query from user '{payload.user_id}': '{payload.query}'")

    # 1. Enterprise Guardrail Input Check
    if guardrails:
        is_safe, reason = guardrails.validate_input(payload.query)
        if not is_safe:
            logger.warning(f"Query blocked by guardrails: {reason}")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=reason
            )

    # 2. Retrieve Episodic Memory Context
    memory_context = ""
    if memory_manager:
        memory_context = memory_manager.compile_memory_prompt(payload.user_id)

    # 3. Execute Hybrid RAG Search (with HyDE & Step-Back)
    retrieved_chunks = []
    if retriever:
        try:
            retrieved_chunks = retriever.search_and_rerank(
                query=payload.query,
                top_k_initial=5,
                top_k_final=2,
                use_query_transform=True
            )
        except Exception as e:
            logger.error(f"Retrieval error: {e}")

    # Format context for simulated final response
    context_text = "\n".join([chunk.text for chunk in retrieved_chunks]) if retrieved_chunks else "No specific hardware documentation matched."

    # 4. Log episode milestone
    if memory_manager:
        memory_manager.log_episode(payload.user_id, f"Queried: '{payload.query}'")

    simulated_answer = f"Analyzed hardware request against Savage Sentinel specifications. Top matching document source: {retrieved_chunks[0].source if retrieved_chunks else 'None'}. Context summary: {context_text[:150]}..."

    # Sanitize final output
    if guardrails:
        simulated_answer = guardrails.validate_output(simulated_answer)

    return QueryResponse(
        status="success",
        user_id=payload.user_id,
        query=payload.query,
        response=simulated_answer,
        memory_injected=bool(memory_context)
    )