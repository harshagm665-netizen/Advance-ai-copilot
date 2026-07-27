import logging
from qdrant_client import QdrantClient
from qdrant_client.http import models
from qdrant_client.http.exceptions import UnexpectedResponse

# Configure structured logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

COLLECTION_NAME = "enterprise_docs"
DENSE_DIMENSION = 384  # Size for standard sentence-transformers like all-MiniLM-L6-v2


def setup_qdrant_collection(client: QdrantClient) -> None:
    """
    Creates a multi-vector Qdrant collection configured for Hybrid Search.
    Sets up both a 'dense' space (Cosine distance) and a 'sparse' space (BM25 IDF).
    """
    try:
        # Check if collection already exists
        if client.collection_exists(collection_name=COLLECTION_NAME):
            logger.info(f"Collection '{COLLECTION_NAME}' already exists. Skipping creation.")
            return

        logger.info(f"Creating collection '{COLLECTION_NAME}' with Dense and Sparse spaces...")
        
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config={
                "dense": models.VectorParams(
                    size=DENSE_DIMENSION,
                    distance=models.Distance.COSINE,  # Remember: Normalized vectors make this blazing fast
                    on_disk=False  # Keep in RAM for sub-millisecond search
                )
            },
            sparse_vectors_config={
                "sparse": models.SparseVectorParams(
                    index=models.SparseIndexParams(
                        on_disk=False,
                    )
                )
            }
        )
        
        # Create payload index on 'parent_doc_id' for lightning-fast filtering later
        client.create_payload_index(
            collection_name=COLLECTION_NAME,
            field_name="metadata.parent_doc_id",
            field_schema=models.PayloadSchemaType.KEYWORD,
        )
        
        logger.info(f"Collection '{COLLECTION_NAME}' and payload indexes created successfully!")

    except UnexpectedResponse as e:
        logger.error(f"Failed to communicate with Qdrant: {str(e)}")
        raise
    except Exception as e:
        logger.error(f"An unexpected error occurred during DB setup: {str(e)}")
        raise


if __name__ == "__main__":
    # Connect to local Docker container
    qdrant_client = QdrantClient(host="localhost", port=6333)
    setup_qdrant_collection(client=qdrant_client)