import logging
import os
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field

# Direct explicit imports; fails fast on startup if dependencies are broken
from src.memory.episodic_memory import EpisodicMemoryManager
from src.agent.guardrails import EnterpriseGuardrails
from src.cache.semantic_cache import RedisSemanticCache
from src.agent.graph import run_agent_workflow

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Savage Sentinel Autonomous AI Copilot API",
    version="2.0.0",
    description="Enterprise-grade hardware robotics copilot powered by LangGraph, Qdrant RRF, Redis VSS, and HyDE."
)

memory_manager: EpisodicMemoryManager = None
guardrails: EnterpriseGuardrails = None
semantic_cache: RedisSemanticCache = None


@app.on_event("startup")
async def startup_event():
    global memory_manager, guardrails, semantic_cache
    logger.info("Initializing production API services and data stores...")
    
    redis_host = os.environ.get("REDIS_HOST", "localhost")
    
    memory_manager = EpisodicMemoryManager(redis_host=redis_host)
    guardrails = EnterpriseGuardrails()
    semantic_cache = RedisSemanticCache(redis_host=redis_host)

    logger.info("Production API startup sequence complete.")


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
    """
    Enterprise Copilot Execution Funnel:
    1. Guardrails Input Check (Blocks prompt injections and voltage/thermal overrides)
    2. Redis Semantic Cache Check (Sub-15ms bypass on cosine similarity >= 0.92)
    3. Episodic Memory Loading (Injects persistent user constraints into system instructions)
    4. Live LangGraph Cyclic Agent Execution (Multi-hop RRF search + AST math + self-healing)
    5. Cache & Episodic Write-Back
    """
    logger.info(f"Received API query from user '{payload.user_id}': '{payload.query}'")

    # 1. Guardrail Input Security Check
    is_safe, reason = guardrails.validate_input(payload.query)
    if not is_safe:
        logger.warning(f"[SECURITY BLOCK] Query rejected by guardrails: {reason}")
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=reason)

    # 2. Semantic Cache Check (~12ms shortcut)
    cached_answer = semantic_cache.get(payload.query)
    if cached_answer:
        logger.info("[CACHE HIT] Returning sub-15ms cached response.")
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
    semantic_cache.set(payload.query, final_answer)
    memory_manager.log_episode(payload.user_id, f"Agent Executed Query: '{payload.query}'")

    return QueryResponse(
        status="success",
        user_id=payload.user_id,
        query=payload.query,
        response=final_answer,
        cache_hit=False,
        memory_injected=bool(memory_context)
    )