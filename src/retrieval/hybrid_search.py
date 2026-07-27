import logging
from typing import List, Dict, Any
from sentence_transformers import SentenceTransformer, CrossEncoder
from qdrant_client import QdrantClient
from qdrant_client.http import models

from src.models.schemas import RetrievalResult, DocumentMetadata
from src.ingestion.pipeline import COLLECTION_NAME, EMBEDDING_MODEL_NAME

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# We use a standard, lightweight Cross-Encoder for deep token-to-token reranking
RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class HybridRetrievalEngine:
    def __init__(self, qdrant_host: str = "localhost", qdrant_port: int = 6333):
        logger.info(f"Loading Dense Encoder ({EMBEDDING_MODEL_NAME})...")
        self.dense_encoder = SentenceTransformer(EMBEDDING_MODEL_NAME)
        
        logger.info(f"Loading Cross-Encoder Reranker ({RERANKER_MODEL_NAME})...")
        self.reranker = CrossEncoder(RERANKER_MODEL_NAME, max_length=512)
        
        self.qdrant = QdrantClient(host=qdrant_host, port=qdrant_port)

    def _generate_sparse_query(self, text: str) -> models.SparseVector:
        """Must match the exact same hashing logic used during ingestion!"""
        words = text.lower().split()
        freq: Dict[int, float] = {}
        for word in words:
            idx = abs(hash(word)) % 1000000
            freq[idx] = freq.get(idx, 0.0) + 1.0
        return models.SparseVector(indices=list(freq.keys()), values=list(freq.values()))

    def search_and_rerank(self, query_text: str, top_k_initial: int = 30, top_k_final: int = 3) -> List[RetrievalResult]:
        logger.info(f"Executing Hybrid Search for query: '{query_text}'...")
        
        # 1. Generate query embeddings
        dense_vector = self.dense_encoder.encode(query_text, normalize_embeddings=True).tolist()
        sparse_vector = self._generate_sparse_query(query_text)

        # 2. Qdrant Prefetch API: Query both vector spaces in parallel and fuse via RRF
        prefetch_dense = models.Prefetch(
            query=dense_vector,
            using="dense",
            limit=top_k_initial
        )
        prefetch_sparse = models.Prefetch(
            query=sparse_vector,
            using="sparse",
            limit=top_k_initial
        )

        # Execute Reciprocal Rank Fusion (RRF) natively inside Qdrant
        results = self.qdrant.query_points(
            collection_name=COLLECTION_NAME,
            prefetch=[prefetch_dense, prefetch_sparse],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=top_k_initial,
            with_payload=True
        ).points

        if not results:
            logger.warning("No candidate chunks found in database.")
            return []

        logger.info(f"Retrieved {len(results)} RRF candidates. Running deep Cross-Encoder reranking...")

        # 3. Two-Stage Rerank: Prepare pairs of [Query, Document Text] for the Deep Reader
        candidate_texts = [point.payload.get("text", "") for point in results]
        rerank_pairs = [[query_text, doc_text] for doc_text in candidate_texts]
        
        # Calculate deep self-attention similarity scores
        rerank_scores = self.reranker.predict(rerank_pairs)

        # Attach new scores to our candidates and sort highest to lowest
        scored_candidates = list(zip(results, rerank_scores))
        scored_candidates.sort(key=lambda x: x[1], reverse=True)

        # 4. Extract Top-K and perform the Parent-Child Hand-off!
        final_results: List[RetrievalResult] = []
        for point, score in scored_candidates[:top_k_final]:
            payload = point.payload or {}
            
            # THE PARENT-CHILD HAND-OFF:
            # We grab 'parent_text' if it exists so the LLM gets full context,
            # falling back to the child text if it's an atomic table.
            full_context_text = payload.get("parent_text") or payload.get("text", "")
            
            meta_dict = payload.get("metadata", {})
            metadata = DocumentMetadata(**meta_dict)

            final_results.append(
                RetrievalResult(
                    chunk_id=str(point.id),
                    text=full_context_text,
                    score=float(score),
                    metadata=metadata
                )
            )

        logger.info("Reranking complete. Top results locked.")
        return final_results


if __name__ == "__main__":
    engine = HybridRetrievalEngine()
    
    # Test our pipeline on a tricky domain-specific query!
    test_query = "What is the stall torque and max current for the Johnson N20 motor?"
    
    top_matches = engine.search_and_rerank(query_text=test_query, top_k_initial=10, top_k_final=2)
    
    print("\n" + "="*80)
    print(f"QUERY: {test_query}")
    print("="*80)
    for idx, match in enumerate(top_matches, 1):
        print(f"\n--- MATCH #{idx} (Cross-Encoder Logit Score: {match.score:.4f}) ---")
        print(f"File Source: {match.metadata.file_name} | Content Type: {match.metadata.content_type.value}")
        print(f"Retrieved Full Context:\n{match.text}")
    print("\n" + "="*80)
    print("--- DAY 1 HYBRID RETRIEVAL PIPELINE COMPLETE ---")