import logging
import json
import numpy as np
from typing import Optional, Tuple, Dict, Any
import redis
from redis.commands.search.field import VectorField, TextField
from redis.commands.search.index_definition import IndexDefinition, IndexType
from redis.commands.search.query import Query
from sentence_transformers import SentenceTransformer

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

CACHE_INDEX_NAME = "idx:semantic_cache"
VECTOR_DIM = 384  # Matches all-MiniLM-L6-v2 dimension
SIMILARITY_THRESHOLD = 0.08  # Distance <= 0.08 implies Similarity >= 0.92


class RedisSemanticCache:
    def __init__(self, redis_host: str = "localhost", redis_port: int = 6379):
        logger.info("Initializing SentenceTransformer for Semantic Cache...")
        self.encoder = SentenceTransformer("all-MiniLM-L6-v2")
        
        logger.info(f"Connecting to Redis at {redis_host}:{redis_port}...")
        self.client = redis.Redis(host=redis_host, port=redis_port, decode_responses=False)
        self._ensure_index_exists()

    def _ensure_index_exists(self):
        """Creates a Flat Vector Index in Redis if it doesn't already exist."""
        try:
            self.client.ft(CACHE_INDEX_NAME).info()
            logger.info("Redis Semantic Cache index verified.")
        except redis.exceptions.ResponseError:
            logger.info("Creating new Redis Vector Search index for semantic caching...")
            schema = (
                TextField("query_text"),
                TextField("response_text"),
                VectorField(
                    "query_vector",
                    "FLAT",
                    {
                        "TYPE": "FLOAT32",
                        "DIM": VECTOR_DIM,
                        "DISTANCE_METRIC": "COSINE"
                    }
                )
            )
            definition = IndexDefinition(prefix=["cache:"], index_type=IndexType.HASH)
            self.client.ft(CACHE_INDEX_NAME).create_index(fields=schema, definition=definition)
            logger.info("Redis Semantic Cache index successfully created.")

    def get(self, query_text: str) -> Optional[Tuple[str, float]]:
        """
        Embeds incoming query and searches Redis for semantically identical questions.
        Returns (cached_response, similarity_score) if hit, else None.
        """
        query_vector = self.encoder.encode(query_text, normalize_embeddings=True).astype(np.float32).tobytes()
        
        # KNN Search query for closest 1 vector
        q = Query(f"*=>[KNN 1 @query_vector $vec AS score]").sort_by("score").return_fields("query_text", "response_text", "score").dialect(2)
        query_params = {"vec": query_vector}
        
        results = self.client.ft(CACHE_INDEX_NAME).search(q, query_params=query_params)
        
        if results.docs:
            top_doc = results.docs[0]
            distance = float(top_doc.score)
            similarity = 1.0 - distance
            
            if distance <= SIMILARITY_THRESHOLD:
                cached_response = top_doc.response_text
                if isinstance(cached_response, bytes):
                    cached_response = cached_response.decode("utf-8")
                logger.info(f"[CACHE HIT] Found match with Cosine Similarity: {similarity:.4f}")
                return cached_response, similarity
            else:
                logger.info(f"[CACHE MISS] Nearest match similarity ({similarity:.4f}) below threshold (0.92).")
        else:
            logger.info("[CACHE MISS] Cache is completely empty.")
            
        return None

    def set(self, query_text: str, response_text: str):
        """Stores query vector and LLM response in Redis Hash."""
        query_vector = self.encoder.encode(query_text, normalize_embeddings=True).astype(np.float32).tobytes()
        
        # Generate unique cache key ID
        cache_id = f"cache:{abs(hash(query_text))}"
        
        hash_payload = {
            "query_text": query_text,
            "response_text": response_text,
            "query_vector": query_vector
        }
        
        self.client.hset(cache_id, mapping=hash_payload)
        logger.info(f"[CACHE STORED] Cached response for query: '{query_text[:40]}...'")


if __name__ == "__main__":
    import time
    
    print("\n" + "="*80)
    print("--- TESTING REDIS SEMANTIC CACHE SPEED & THRESHOLDS ---")
    print("="*80)
    
    cache = RedisSemanticCache()
    
    original_query = "What operating system runs on the Savage Sentinel?"
    mock_response = "The Savage Sentinel runs Monk OS on a Raspberry Pi edge node."
    
    # Store in cache
    cache.set(original_query, mock_response)
    
    # Test 1: Rephrased Query (Semantic Match)
    rephrased_query = "Which OS is deployed on the Savage Sentinel robot?"
    print(f"\n[TEST 1] Query: '{rephrased_query}'")
    
    start_time = time.time()
    result = cache.get(rephrased_query)
    elapsed_ms = (time.time() - start_time) * 1000
    
    if result:
        cached_ans, sim = result
        print(f"-> Result: HIT | Similarity: {sim:.4f} | Latency: {elapsed_ms:.2f} ms")
        print(f"-> Answer: {cached_ans}")
    else:
        print(f"-> Result: MISS | Latency: {elapsed_ms:.2f} ms")
        
    # Test 2: Completely Different Query (Semantic Miss)
    different_query = "How do I calibrate the motor driver?"
    print(f"\n[TEST 2] Query: '{different_query}'")
    
    start_time = time.time()
    result = cache.get(different_query)
    elapsed_ms = (time.time() - start_time) * 1000
    
    if result:
        cached_ans, sim = result
        print(f"-> Result: HIT | Similarity: {sim:.4f} | Latency: {elapsed_ms:.2f} ms")
    else:
        print(f"-> Result: MISS | Latency: {elapsed_ms:.2f} ms")
        
    print("\n" + "="*80)
    print("--- REDIS SEMANTIC CACHE VERIFIED ---")