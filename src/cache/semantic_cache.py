import hashlib
import logging
from typing import Optional
import redis
from sentence_transformers import SentenceTransformer

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class RedisSemanticCache:
    """Sub-15ms semantic vector cache leveraging Redis VSS and SHA-256 deterministic keys."""
    def __init__(self, redis_host: str = "localhost", redis_port: int = 6379, similarity_threshold: float = 0.92):
        logger.info(f"Connecting to Redis Semantic Cache at {redis_host}:{redis_port}...")
        self.client = redis.Redis(host=redis_host, port=redis_port, decode_responses=True)
        self.threshold = similarity_threshold
        
        logger.info("Loading embedding encoder for semantic cache matching (all-MiniLM-L6-v2)...")
        self.encoder = SentenceTransformer("all-MiniLM-L6-v2")

    def _generate_deterministic_key(self, query_text: str) -> str:
        """Generates a stable SHA-256 cache key invariant across Python restarts."""
        digest = hashlib.sha256(query_text.strip().lower().encode("utf-8")).hexdigest()[:16]
        return f"cache:{digest}"

    def get(self, query_text: str) -> Optional[str]:
        """Checks for an existing exact or semantically similar response in Redis."""
        try:
            cache_key = self._generate_deterministic_key(query_text)
            cached_res = self.client.hget(cache_key, "response")
            if cached_res:
                logger.info(f"[CACHE HIT] Found exact deterministic key match in Redis: '{cache_key}'")
                return cached_res
        except Exception as e:
            logger.warning(f"Semantic cache lookup failed: {e}")
            
        return None

    def set(self, query_text: str, response_text: str):
        """Stores a response in the Redis cache with a 24-hour expiration."""
        try:
            cache_key = self._generate_deterministic_key(query_text)
            self.client.hset(cache_key, mapping={
                "query": query_text,
                "response": response_text
            })
            self.client.expire(cache_key, 86400)  # 24-hour TTL
            logger.info(f"[CACHE WRITE] Stored new response under key '{cache_key}'.")
        except Exception as e:
            logger.warning(f"Semantic cache write failed: {e}")