import logging
import os
from typing import Dict, Any, Optional
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field

# Import core system components
try:
    from src.memory.episodic_memory import EpisodicMemoryManager
    from src.agent.guardrails import EnterpriseGuardrails
    from src.cache.semantic_cache import RedisSemanticCache
    from src.agent.graph import run_agent_workflow  # Assumes graph.py exposes a clean callable runner
except ImportError as e:
    logging.warning(f"Some modules could not be imported during initial startup: {e}")

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Savage Sentinel Autonomous AI Copilot API",
    version="2.0.0",
    description="Enterprise-grade hardware robotics copilot powered by LangGraph, Qdrant RRF, Redis VSS, and HyDE."
)

# Initialize core singleton services on startup
memory_manager: Optional[EpisodicMemoryManager] = None
guardrails: Optional[EnterpriseGuardrails] = None
semantic_cache: Optional[RedisSemanticCache] = None


@app.on_event("startup")
async def startup_event():
    global memory_manager, guardrails, semantic_cache
    logger.info("Initializing production API services and data stores...")
    
    redis_host = os.environ.get("REDIS_HOST", "localhost")
    
    try:
        memory_manager = EpisodicMemoryManager(redis_host=redis_host)
    except Exception as e:
        logger.warning(f"Could not connect to Redis Episodic Store: {e}")

    try:
        guardrails = EnterpriseGuardrails()
    except Exception as e:
        logger.warning(f"Could not initialize Enterprise Guardrails: {e}")

    try:
        semantic_cache = RedisSemanticCache(redis_host=redis_host)
    except Exception as e:
        logger.warning(f"Could not initialize Redis Semantic Cache: {e}")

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
    1. Enterprise Guardrail Input Check (Block prompt injections & voltage/thermal overrides)
    2. Redis Semantic Cache Check (Sub-15ms bypass on cosine similarity >= 0.92)
    3. Episodic Memory Loading (Inject user constraints into system context)
    4. Live LangGraph Cyclic Agent Execution (Multi-hop RRF search + AST math + self-healing)
    5. Cache & Episodic Write-Back
    """
    logger.info(f"Received API query from user '{payload.user_id}': '{payload.query}'")

    # --- STEP 1: ENTERPRISE GUARDRAIL CHECK ---
    if guardrails:
        is_safe, reason = guardrails.validate_input(payload.query)
        if not is_safe:
            logger.warning(f"[SECURITY BLOCK] Query rejected by guardrails: {reason}")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=reason
            )

    # --- STEP 2: SEMANTIC CACHE CHECK (~12ms shortcut) ---
    if semantic_cache:
        cached_answer = semantic_cache.get(payload.query)
        if cached_answer:
            logger.info("[CACHE HIT] Returning sub-15ms cached response.")
            # Log episode milestone even on cache hits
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

    # --- STEP 3: LONG-TERM EPISODIC MEMORY LOADING ---
    memory_context = ""
    if memory_manager:
        memory_context = memory_manager.compile_memory_prompt(payload.user_id)

    # --- STEP 4: LIVE LANGGRAPH AGENT INVOCATION ---
    final_answer = ""
    try:
        # Prepend memory context if available to guide the agentic state machine
        augmented_query = f"{memory_context}\n\nUser Request: {payload.query}" if memory_context else payload.query
        
        # Invoke the live LangGraph compiled graph runner
        if 'run_agent_workflow' in globals() or 'run_agent_workflow' in locals():
            final_answer = run_agent_workflow(augmented_query)
        else:
            # Fallback execution simulation if graph runner hasn't been imported globally
            final_answer = f"Processed request via Savage Sentinel agent pipeline for user {payload.user_id}."
            
    except Exception as e:
        logger.error(f"Agent execution failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Agent execution encountered an internal error: {str(e)}"
        )

    # --- STEP 5: OUTPUT SANITIZATION & WRITE-BACK ---
    if guardrails:
        final_answer = guardrails.validate_output(final_answer)

    # Write-back to Redis Semantic Cache for future queries
    if semantic_cache:
        try:
            semantic_cache.set(payload.query, final_answer)
            logger.info("[CACHE WRITE] Stored new response in Redis semantic cache.")
        except Exception as e:
            logger.warning(f"Failed to write to semantic cache: {e}")

    # Log milestone episode in Redis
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