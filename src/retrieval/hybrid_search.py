import logging
from typing import List, Dict, Any
from pydantic import BaseModel
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer, CrossEncoder
from rank_bm25 import BM25Okapi

try:
    from src.retrieval.query_transform import QueryTransformationEngine
except ImportError:
    QueryTransformationEngine = None

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

COLLECTION_NAME = "savage_sentinel_docs"


class RetrievedChunk(BaseModel):
    id: str
    text: str
    source: str
    score: float = 0.0


class HybridRetrievalEngine:
    def __init__(self, qdrant_host: str = "localhost", qdrant_port: int = 6333):
        logger.info("Initializing Upgraded Hybrid RRF Retrieval Engine...")
        self.client = QdrantClient(host=qdrant_host, port=qdrant_port)
        
        logger.info("Loading dense embedding model (all-MiniLM-L6-v2)...")
        self.dense_model = SentenceTransformer("all-MiniLM-L6-v2")
        
        logger.info("Loading local Cross-Encoder reranker (ms-marco-MiniLM-L-6-v2)...")
        self.reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        
        self.query_transformer = QueryTransformationEngine() if QueryTransformationEngine else None
        self.bm25: BM25Okapi = None
        self.doc_store: Dict[str, Dict[str, Any]] = {}
        self._sync_bm25_index()

    def _sync_bm25_index(self):
        """Fetches all documents from Qdrant to build an in-memory BM25 keyword index."""
        try:
            scroll_res, _ = self.client.scroll(
                collection_name=COLLECTION_NAME,
                limit=10000,
                with_payload=True,
                with_vectors=False
            )
            corpus = []
            for point in scroll_res:
                doc_id = str(point.id)
                text = point.payload.get("text", "")
                self.doc_store[doc_id] = point.payload
                corpus.append(text.lower().split())
                
            if corpus:
                self.bm25 = BM25Okapi(corpus)
                logger.info(f"Successfully synchronized BM25 index across {len(corpus)} document chunks.")
            else:
                logger.warning("Qdrant collection is empty! Run ingestion script first.")
        except Exception as e:
            logger.error(f"Failed to sync Qdrant index: {e}")

    def _single_query_search(self, query: str, top_k: int = 10) -> List[Dict[str, Any]]:
        """Executes RRF (BM25 Keyword + Dense Vector) for a single query string."""
        if not self.bm25 or not self.doc_store:
            return []

        # 1. Sparse BM25 Keyword Lookup
        tokenized_query = query.lower().split()
        bm25_scores = self.bm25.get_scores(tokenized_query)
        top_bm25_indices = sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)[:top_k]
        
        doc_ids = list(self.doc_store.keys())
        bm25_hits = {doc_ids[idx]: bm25_scores[idx] for idx in top_bm25_indices if bm25_scores[idx] > 0}

        # 2. Dense Vector Lookup in Qdrant (Modern v1.18+ API)
        query_vector = self.dense_model.encode(query, normalize_embeddings=True).tolist()
        dense_results = self.client.query_points(
            collection_name=COLLECTION_NAME, query=query_vector, limit=top_k
        ).points
        dense_hits = {str(hit.id): hit.score for hit in dense_results}

        # 3. Reciprocal Rank Fusion (RRF) Scoring
        rrf_scores = {}
        k_param = 60
        
        for rank, doc_id in enumerate(sorted(bm25_hits.keys(), key=lambda k: bm25_hits[k], reverse=True)):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + (1.0 / (k_param + rank + 1))
            
        for rank, doc_id in enumerate(sorted(dense_hits.keys(), key=lambda k: dense_hits[k], reverse=True)):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + (1.0 / (k_param + rank + 1))

        sorted_doc_ids = sorted(rrf_scores.keys(), key=lambda k: rrf_scores[k], reverse=True)[:top_k]
        
        return [
            {
                "id": doc_id,
                "text": self.doc_store[doc_id].get("text", ""),
                "source": self.doc_store[doc_id].get("source", "unknown"),
                "rrf_score": rrf_scores[doc_id]
            }
            for doc_id in sorted_doc_ids
        ]

    def search_and_rerank(
        self,
        query: str,
        top_k_initial: int = 10,
        top_k_final: int = 3,
        use_query_transform: bool = True
    ) -> List[RetrievedChunk]:
        """Executes Multi-Query RRF across Original, HyDE, and Step-Back queries, then reranks with Cross-Encoder."""
        pooled_candidates: Dict[str, Dict[str, Any]] = {}
        queries_to_run = [query]
        
        if use_query_transform and self.query_transformer:
            logger.info("Executing HyDE and Step-Back query transformations...")
            transforms = self.query_transformer.transform_for_retrieval(query)
            queries_to_run.append(transforms["hyde_document"])
            queries_to_run.append(transforms["step_back_query"])
            
        for idx, q_var in enumerate(queries_to_run):
            q_label = ["Original", "HyDE", "Step-Back"][idx] if idx < 3 else f"Var-{idx}"
            logger.info(f"[Multi-Query Pool] Searching Qdrant for ({q_label}): '{q_var[:50]}...'")
            
            hits = self._single_query_search(q_var, top_k=top_k_initial)
            for hit in hits:
                doc_id = hit["id"]
                if doc_id not in pooled_candidates:
                    pooled_candidates[doc_id] = hit
                else:
                    pooled_candidates[doc_id]["rrf_score"] += hit["rrf_score"]

        candidate_list = list(pooled_candidates.values())
        if not candidate_list:
            logger.warning("No candidate chunks retrieved across any query variation.")
            return []

        logger.info(f"[Cross-Encoder] Reranking {len(candidate_list)} unique pooled chunks against raw query...")
        rerank_pairs = [[query, item["text"]] for item in candidate_list]
        cross_scores = self.reranker.predict(rerank_pairs)

        for i, score in enumerate(cross_scores):
            candidate_list[i]["cross_score"] = float(score)

        reranked_candidates = sorted(candidate_list, key=lambda x: x["cross_score"], reverse=True)[:top_k_final]

        return [
            RetrievedChunk(
                id=item["id"],
                text=item["text"],
                source=item["source"],
                score=item["cross_score"]
            )
            for item in reranked_candidates
        ]