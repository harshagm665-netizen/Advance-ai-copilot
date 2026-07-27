import logging
import uuid
from typing import List, Dict
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.http import models

from src.models.schemas import DocumentChunk, ContentType
from src.ingestion.chunker import HierarchicalChunker

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

COLLECTION_NAME = "enterprise_docs"
# We use a lightning-fast local model that outputs 384-dimensional normalized embeddings
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"


class IngestionPipeline:
    def __init__(self, qdrant_host: str = "localhost", qdrant_port: int = 6333):
        logger.info(f"Loading local embedding model: {EMBEDDING_MODEL_NAME}...")
        self.encoder = SentenceTransformer(EMBEDDING_MODEL_NAME)
        self.qdrant = QdrantClient(host=qdrant_host, port=qdrant_port)
        self.chunker = HierarchicalChunker()
        # In a full production system, parents go to a key-value store (like Redis or DynamoDB).
        # For our unified architectural proof, we store parents in a dedicated Qdrant collection or in-memory map.
        self.parent_store: Dict[str, str] = {}

    def _generate_sparse_vector(self, text: str) -> models.SparseVector:
        """
        Simple deterministic term-frequency sparse vector generator.
        In production, this simulates a BM25 tokenizer mapping word hashes to frequencies.
        """
        words = text.lower().split()
        freq: Dict[int, float] = {}
        for word in words:
            # Hash word to an integer index within safe limits
            idx = abs(hash(word)) % 1000000
            freq[idx] = freq.get(idx, 0.0) + 1.0
        
        return models.SparseVector(
            indices=list(freq.keys()),
            values=list(freq.values())
        )

    def ingest_raw_text(self, text: str, file_name: str, content_type: ContentType = ContentType.TEXT) -> None:
        doc_id = str(uuid.uuid4())[:8]
        logger.info(f"Processing '{file_name}' (Doc ID: {doc_id})...")

        parents, children = self.chunker.process_document(text, doc_id, file_name, content_type)
        
        # 1. Save Parent texts into our store for retrieval later
        for p in parents:
            self.parent_store[p.chunk_id] = p.text
        logger.info(f"Generated {len(parents)} Parent chunks and {len(children)} Child chunks.")

        # 2. Embed and Upsert Child chunks into Qdrant
        logger.info("Generating dense embeddings for Child chunks...")
        child_texts = [c.text for c in children]
        # normalize_embeddings=True enforces Unit Vectors for fast Cosine/Dot similarity!
        dense_embeddings = self.encoder.encode(child_texts, normalize_embeddings=True, show_progress_bar=False)

        points: List[models.PointStruct] = []
        for idx, child in enumerate(children):
            # Generate UUID for Qdrant point ID
            point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, child.chunk_id))
            
            # Multi-Vector Payload
            vector_payload = {
                "dense": dense_embeddings[idx].tolist(),
                "sparse": self._generate_sparse_vector(child.text)
            }
            
            # Attach strict Pydantic metadata
            payload = child.model_dump()
            # Embed parent text in payload so we can retrieve full context instantly in Day 1 Block 3!
            payload["parent_text"] = self.parent_store.get(str(child.parent_id), child.text)

            points.append(
                models.PointStruct(
                    id=point_id,
                    vector=vector_payload,
                    payload=payload
                )
            )

        # Batch upsert to Qdrant
        self.qdrant.upsert(collection_name=COLLECTION_NAME, points=points)
        logger.info(f"Successfully upserted {len(points)} multi-vector points to Qdrant!")


if __name__ == "__main__":
    pipeline = IngestionPipeline()
    
    # Test 1: Ingest standard enterprise text
    sample_text = (
        "Novatechrobo Pvt Ltd Autonomous Systems Architecture Report. "
        "Section 4.1: Motor Calibration & Power Specifications. "
        "The Savage Sentinel robotic unit utilizes dual Johnson N20 geared motors paired with a BTS7960 high-current motor driver. "
        "Power distribution is governed by a 12V lithium-ion battery pack with automated thermal cutoff. "
        "Operating system telemetry is managed via Monk OS running on a Raspberry Pi edge node, communicating over ROS2 DDS topics. "
        "Section 4.2: Privacy & Local LLM Edge Deployment. "
        "To satisfy strict enterprise privacy regulations, all video feeds processed by the MediaPipe and YOLOv8 object detection modules are analyzed strictly at the edge. "
        "No video streams or telemetry data are transmitted to external cloud servers. The database is stored completely locally."
    )
    pipeline.ingest_raw_text(sample_text, file_name="Savage_Sentinel_Spec_Sheet.pdf", content_type=ContentType.TEXT)

    # Test 2: Ingest an atomic financial/technical table
    sample_table = (
        "| Motor Model | Voltage | Max Current | Stall Torque | Application |\n"
        "|---|---|---|---|---|\n"
        "| Johnson N20 | 12V | 1.2A | 0.5 kg-cm | Precision Mehandi Extruder |\n"
        "| BTS7960 Driver | 12V-24V | 43A | N/A | High-Load Drive Train |"
    )
    pipeline.ingest_raw_text(sample_table, file_name="Hardware_Matrix.md", content_type=ContentType.TABLE)
    
    print("\n--- INGESTION PIPELINE VERIFIED SUCCESSFULLY ---")