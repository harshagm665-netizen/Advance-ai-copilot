import logging
import os
from typing import List, Dict
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq

# We import our RotatingGroqLLM if available, or fall back to standard ChatGroq
try:
    from src.evals.ragas_benchmark import RotatingGroqLLM
except ImportError:
    RotatingGroqLLM = None

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class QueryTransformationEngine:
    """
    Transforms raw, low-context user queries into synthetic technical documents (HyDE)
    and conceptual step-back questions to eliminate vector retrieval blindness.
    """
    def __init__(self, model_name: str = "llama-3.1-8b-instant"):
        logger.info(f"Initializing Query Transformation Engine with model: {model_name}...")
        
        # Collect keys for rotation if available
        key1 = os.environ.get("GROQ_API_KEY_1") or os.environ.get("GROQ_API_KEY")
        key2 = os.environ.get("GROQ_API_KEY_2")
        api_keys = [k for k in [key1, key2] if k]
        
        if not api_keys:
            raise ValueError("No Groq API keys found! Set $env:GROQ_API_KEY")
            
        if RotatingGroqLLM and len(api_keys) > 1:
            self.llm = RotatingGroqLLM(api_keys=api_keys, model_name=model_name)
        else:
            self.llm = ChatGroq(groq_api_key=api_keys[0], model=model_name, temperature=0.0)

        self._build_pipelines()

    def _build_pipelines(self):
        # 1. HyDE Pipeline: Generates a hypothetical engineering spec excerpt
        hyde_prompt = ChatPromptTemplate.from_template(
            """You are a senior hardware systems architect writing technical documentation for the Savage Sentinel robot.
Write a dense, technical excerpt (3-4 sentences) from an engineering manual that would perfectly answer the following user query.
Include typical hardware terminology, electrical parameters, or architectural names (like Monk OS, Johnson N20, Raspberry Pi) where relevant.
Do NOT explain yourself. Write ONLY the hypothetical manual excerpt.

User Query: {question}
Hypothetical Manual Excerpt:"""
        )
        self.hyde_chain = hyde_prompt | self.llm | StrOutputParser()

        # 2. Step-Back Pipeline: Generates a broader, foundational engineering question
        step_back_prompt = ChatPromptTemplate.from_template(
            """You are an expert systems engineer. Given a specific user query about the Savage Sentinel robot, 
step back and write a broader, more general electrical, mechanical, or software engineering question that encompasses the underlying principles of the user's prompt.
Write ONLY the single step-back question. No introductory text.

User Query: {question}
Step-Back Question:"""
        )
        self.step_back_chain = step_back_prompt | self.llm | StrOutputParser()

    def generate_hyde_doc(self, query: str) -> str:
        """Generates a synthetic document for vector similarity matching."""
        logger.info(f"[HyDE] Generating synthetic document for: '{query}'")
        synthetic_doc = self.hyde_chain.invoke({"question": query}).strip()
        logger.info(f"[HyDE] Generated excerpt -> '{synthetic_doc[:80]}...'")
        return synthetic_doc

    def generate_step_back_query(self, query: str) -> str:
        """Generates a foundational question to catch high-level documentation chunks."""
        logger.info(f"[Step-Back] Generating conceptual abstraction for: '{query}'")
        step_back_q = self.step_back_chain.invoke({"question": query}).strip()
        logger.info(f"[Step-Back] Abstraction -> '{step_back_q}'")
        return step_back_q

    def transform_for_retrieval(self, query: str) -> Dict[str, str]:
        """Returns a payload containing the original, HyDE, and Step-Back variations."""
        return {
            "original_query": query,
            "hyde_document": self.generate_hyde_doc(query),
            "step_back_query": self.generate_step_back_query(query)
        }


if __name__ == "__main__":
    print("\n" + "="*80)
    print("--- TESTING DAY 4 ADVANCED QUERY TRANSFORMATION ENGINE ---")
    print("="*80)
    
    engine = QueryTransformationEngine()
    
    # Let's test a short, vague prompt that usually fails standard semantic RAG
    vague_prompt = "N20 motor hot"
    
    print(f"\n[INPUT] Raw User Query: '{vague_prompt}'\n")
    print("-" * 80)
    
    results = engine.transform_for_retrieval(vague_prompt)
    
    print("\n[OUTPUT 1] HyDE Synthetic Document (To be embedded for Qdrant Search):")
    print(f"-> \"{results['hyde_document']}\"")
    
    print("\n[OUTPUT 2] Step-Back Conceptual Query (To catch architectural overview chunks):")
    print(f"-> \"{results['step_back_query']}\"")
    
    print("\n" + "="*80)
    print("--- QUERY TRANSFORMATION VERIFIED ---")