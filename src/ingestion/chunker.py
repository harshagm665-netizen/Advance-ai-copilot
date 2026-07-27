import uuid
from typing import List, Tuple
from src.models.schemas import DocumentChunk, DocumentMetadata, ContentType


class HierarchicalChunker:
    """
    Implements Parent-Child chunking to decouple embedding precision from LLM context size.
    """
    def __init__(self, parent_size: int = 2000, child_size: int = 400, overlap: int = 50):
        self.parent_size = parent_size
        self.child_size = child_size
        self.overlap = overlap

    def _split_text(self, text: str, chunk_size: int, overlap: int) -> List[str]:
        """Simple deterministic sliding window splitter for clean text."""
        chunks = []
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunks.append(text[start:end].strip())
            if end >= len(text):
                break
            start += chunk_size - overlap
        return [c for c in chunks if c]

    def process_document(
        self, 
        raw_text: str, 
        doc_id: str, 
        file_name: str, 
        content_type: ContentType = ContentType.TEXT
    ) -> Tuple[List[DocumentChunk], List[DocumentChunk]]:
        """
        Generates linked Parent and Child chunks.
        Returns: (parent_chunks, child_chunks)
        """
        parent_chunks: List[DocumentChunk] = []
        child_chunks: List[DocumentChunk] = []

        # RULE: If it's a structured TABLE, never split it! Treat as atomic Parent & Child.
        if content_type == ContentType.TABLE:
            chunk_id = str(uuid.uuid4())
            meta = DocumentMetadata(
                parent_doc_id=doc_id, file_name=file_name, page_num=1, content_type=ContentType.TABLE
            )
            atomic_chunk = DocumentChunk(chunk_id=chunk_id, parent_id=chunk_id, text=raw_text, metadata=meta)
            return [atomic_chunk], [atomic_chunk]

        # 1. Generate large Parent Chunks (for LLM context)
        raw_parents = self._split_text(raw_text, self.parent_size, self.overlap * 2)
        
        for p_idx, p_text in enumerate(raw_parents):
            parent_id = f"parent_{doc_id}_{p_idx}_{uuid.uuid4().hex[:6]}"
            p_meta = DocumentMetadata(
                parent_doc_id=doc_id, file_name=file_name, page_num=1, content_type=ContentType.TEXT
            )
            parent_chunks.append(DocumentChunk(chunk_id=parent_id, parent_id=None, text=p_text, metadata=p_meta))

            # 2. Generate smaller Child Chunks (for high-precision vector embedding)
            raw_children = self._split_text(p_text, self.child_size, self.overlap)
            for c_idx, c_text in enumerate(raw_children):
                child_id = f"child_{parent_id}_{c_idx}"
                c_meta = DocumentMetadata(
                    parent_doc_id=doc_id, file_name=file_name, page_num=1, content_type=ContentType.TEXT
                )
                # CRITICAL: Attach parent_id so we can trace back during search
                child_chunks.append(
                    DocumentChunk(chunk_id=child_id, parent_id=parent_id, text=c_text, metadata=c_meta)
                )

        return parent_chunks, child_chunks