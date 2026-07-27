import logging
import os
from typing import Dict
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class QueryTransformationEngine:
    """Transforms low-context user queries into synthetic technical documents and conceptual step-back questions."""
    def __init__(self, model_name: str = "llama-3.1-8b-instant"):
        logger.info(f"Initializing Query Transformation Engine with model: {model_name}...")
        
        api_key = os.environ.get("GROQ_API_KEY_1") or os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise ValueError("No Groq API key found! Set $env:GROQ_API_KEY_1")
            
        self.llm = ChatGroq(groq_api_key=api_key, model=model_name, temperature=0.0)
        self._build_pipelines()

    def _build_pipelines(self):
        hyde_prompt = ChatPromptTemplate.from_template(
            """You are a senior hardware systems architect writing technical documentation for the Savage Sentinel robot.
Write a dense, technical excerpt (3-4 sentences) from an engineering manual that would perfectly answer the following user query.
Include typical hardware terminology, electrical parameters, or architectural names (like Monk OS, Johnson N20, Raspberry Pi) where relevant.
Do NOT explain yourself. Write ONLY the hypothetical manual excerpt.

User Query: {question}
Hypothetical Manual Excerpt:"""
        )
        self.hyde_chain = hyde_prompt | self.llm | StrOutputParser()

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
        return self.hyde_chain.invoke({"question": query}).strip()

    def generate_step_back_query(self, query: str) -> str:
        """Generates a foundational question to catch high-level documentation chunks."""
        logger.info(f"[Step-Back] Generating conceptual abstraction for: '{query}'")
        return self.step_back_chain.invoke({"question": query}).strip()

    def transform_for_retrieval(self, query: str) -> Dict[str, str]:
        """Returns a payload containing the original, HyDE, and Step-Back variations."""
        return {
            "original_query": query,
            "hyde_document": self.generate_hyde_doc(query),
            "step_back_query": self.generate_step_back_query(query)
        }