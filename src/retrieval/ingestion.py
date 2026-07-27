import logging
import uuid
from typing import List, Dict
from qdrant_client import QdrantClient
from qdrant_client.http import models as rest
from sentence_transformers import SentenceTransformer

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

COLLECTION_NAME = "savage_sentinel_docs"
VECTOR_DIM = 384  # Matches all-MiniLM-L6-v2 output dimension


# --- RAW SAVAGE SENTINEL HARDWARE & SOFTWARE SPECIFICATIONS ---
RAW_DOCUMENTATION = [
    {
        "source": "savage_sentinel_sys_arch_v2.md",
        "text": "The Savage Sentinel autonomous robotics platform utilizes Monk OS as its core telemetry and real-time operating system. Monk OS is deployed directly onto a Raspberry Pi 5 edge compute node, which manages sensor fusion, telemetry streaming, and high-level path planning."
    },
    {
        "source": "johnson_n20_motor_spec_sheet.md",
        "text": "The Johnson N20 DC gearmotor is the primary actuator for the Savage Sentinel drive train. Electrical and mechanical specifications: Nominal operating voltage is 12V DC. The motor delivers a stall torque of exactly 0.5 kg-cm. Under peak stall load, maximum current draw reaches 1.2A per motor."
    },
    {
        "source": "power_distribution_guidelines.md",
        "text": "When calculating total power draw across multiple Savage Sentinel units, engineers must account for dual N20 motors per chassis. For example, running 2 robots simultaneously at maximum stall load across dual N20 motors at 12V results in a peak electrical power draw of exactly 57.6 Watts (calculated as 4 motors * 1.2A * 12V)."
    },
    {
        "source": "thermal_management_protocol.md",
        "text": "Excessive heat generation in the Johnson N20 motor or dual H-bridge motor driver typically indicates mechanical binding, sustained stall currents exceeding 1.0A, or voltage spikes above 14V DC. To mitigate thermal degradation, ensure continuous airflow across the chassis and verify that Monk OS current telemetry triggers an emergency cut-off if temperatures exceed 75 degrees Celsius."
    },
    {
        "source": "savage_sentinel_boot_sequence.md",
        "text": "During system initialization, the Savage Sentinel startup script checks hardware interlocks, initializes the local Redis instance for sub-15ms semantic memory retrieval, and synchronizes vector embeddings with the local Qdrant collection before enabling motor driver PWM outputs."
    }
]


def run_ingestion_pipeline(qdrant_host: str = "localhost", qdrant_port: int = 6333):
    logger.info(f"Connecting to Qdrant Vector Database at {qdrant_host}:{qdrant_port}...")
    client = QdrantClient(host=qdrant_host, port=qdrant_port)

    logger.info("Loading embedding encoder (all-MiniLM-L6-v2)...")
    encoder = SentenceTransformer("all-MiniLM-L6-v2")

    # 1. Recreate Collection with proper schema
    logger.info(f"Creating / Resetting Qdrant collection: '{COLLECTION_NAME}'...")
    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=rest.VectorParams(
            size=VECTOR_DIM,
            distance=rest.Distance.COSINE
        )
    )
    logger.info("Qdrant collection schema initialized successfully.")

    # 2. Encode text and prepare points
    points_to_upsert = []
    logger.info(f"Processing and embedding {len(RAW_DOCUMENTATION)} technical documentation chunks...")

    for doc in RAW_DOCUMENTATION:
        doc_id = str(uuid.uuid4())
        vector = encoder.encode(doc["text"], normalize_embeddings=True).tolist()
        
        payload = {
            "text": doc["text"],
            "source": doc["source"]
        }

        points_to_upsert.append(
            rest.PointStruct(
                id=doc_id,
                vector=vector,
                payload=payload
            )
        )

    # 3. Upsert into Qdrant
    client.upsert(
        collection_name=COLLECTION_NAME,
        points=points_to_upsert
    )
    logger.info(f"[SUCCESS] Ingested {len(points_to_upsert)} vectors into '{COLLECTION_NAME}'!")


if __name__ == "__main__":
    print("\n" + "="*80)
    print("--- STARTING DAY 1 / DAY 4 QDRANT DATA INGESTION PIPELINE ---")
    print("="*80)
    run_ingestion_pipeline()
    print("="*80)
    print("--- INGESTION COMPLETE ---")