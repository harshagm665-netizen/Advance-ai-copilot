import logging
import os
from contextlib import asynccontextmanager
from typing import Optional
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field

from src.memory.episodic_memory import EpisodicMemoryManager
from src.agent.guardrails import EnterpriseGuardrails
from src.cache.semantic_cache import RedisSemanticCache
from src.agent.graph import run_agent_workflow

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Safe module-level initialization fallback to ensure tests never encounter NoneType
guardrails = EnterpriseGuardrails()
memory_manager: Optional[EpisodicMemoryManager] = None
semantic_cache: Optional[RedisSemanticCache] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Modern FastAPI lifecycle manager replacing deprecated on_event handlers."""
    global memory_manager, guardrails, semantic_cache
    logger.info("Initializing production API services and data stores...")
    
    redis_host = os.environ.get("REDIS_HOST", "localhost")
    
    try:
        memory_manager = EpisodicMemoryManager(redis_host=redis_host)
    except Exception as e:
        logger.warning(f"Could not connect to Redis Episodic Store: {e}")

    try:
        semantic_cache = RedisSemanticCache(redis_host=redis_host)
    except Exception as e:
        logger.warning(f"Could not connect to Redis Semantic Cache: {e}")

    logger.info("Production API startup sequence complete.")
    yield
    logger.info("Shutting down API services...")


app = FastAPI(
    title="Savage Sentinel Autonomous AI Copilot API",
    version="2.0.0",
    description="Enterprise-grade hardware robotics copilot powered by LangGraph, Qdrant RRF, Redis VSS, and HyDE.",
    lifespan=lifespan
)


class QueryRequest(BaseModel):
    user_id: str = Field(..., description="Unique user or robot operator identifier")
    query: str = Field(..., description="Engineering prompt or hardware troubleshooting question")


class QueryResponse(BaseModel):
    status: str
    user_id: str
    query: str
    response: str
    cache_hit: bool
    memory_injected: bool


@app.get("/health", status_code=status.HTTP_200_OK)
async def health_check():
    return {
        "status": "healthy",
        "service": "savage-sentinel-copilot-api",
        "architecture": "LangGraph + Qdrant RRF + Redis VSS + Episodic Hashes + Guardrails"
    }


@app.post("/api/v1/copilot/query", response_model=QueryResponse)
async def process_copilot_query(payload: QueryRequest):
    logger.info(f"Received API query from user '{payload.user_id}': '{payload.query}'")

    # 1. Guardrail Input Security Check (Guaranteed non-None fallback)
    is_safe, reason = guardrails.validate_input(payload.query)
    if not is_safe:
        logger.warning(f"[SECURITY BLOCK] Query rejected by guardrails: {reason}")
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=reason)

    # 2. Semantic Cache Check (~12ms shortcut)
    if semantic_cache:
        cached_answer = semantic_cache.get(payload.query)
        if cached_answer:
            logger.info("[CACHE HIT] Returning sub-15ms cached response.")
            if memory_manager:
                memory_manager.log_episode(payload.user_id, f"Cached Query: '{payload.query}'")
            return QueryResponse(
                status="success",
                user_id=payload.user_id,
                query=payload.query,
                response=cached_answer,
                cache_hit=True,
                memory_injected=False
            )

    logger.info("[CACHE MISS] Proceeding to episodic memory compilation and agentic reasoning loop.")

    # 3. Long-Term Episodic Memory Loading
    memory_context = ""
    if memory_manager:
        memory_context = memory_manager.compile_memory_prompt(payload.user_id)

    # 4. Live LangGraph Agent Invocation
    try:
        augmented_query = f"{memory_context}\n\nUser Request: {payload.query}" if memory_context else payload.query
        final_answer = run_agent_workflow(augmented_query)
    except Exception as e:
        logger.error(f"Agent execution failed: {e}")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Agent execution error: {str(e)}")

    # 5. Output Sanitization & Write-Back
    final_answer = guardrails.validate_output(final_answer)
    if semantic_cache:
        semantic_cache.set(payload.query, final_answer)
    if memory_manager:
        memory_manager.log_episode(payload.user_id, f"Agent Executed Query: '{payload.query}'")

    return QueryResponse(
        status="success",
        user_id=payload.user_id,
        query=payload.query,
        response=final_answer,
        cache_hit=False,
        memory_injected=bool(memory_context)
    )