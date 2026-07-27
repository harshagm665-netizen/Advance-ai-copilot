import logging
import os
import itertools
from typing import Any, List, Optional
import numpy as np
from datasets import Dataset

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.outputs import ChatResult
from langchain_groq import ChatGroq

from ragas import evaluate
from ragas.metrics import (
    context_precision,
    faithfulness,
    answer_relevancy
)
from ragas.run_config import RunConfig
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_community.embeddings import HuggingFaceEmbeddings

# Import our Day 1 Retriever & Day 2 LangGraph Agent
from src.retrieval.hybrid_search import HybridRetrievalEngine
from src.agent.graph import agent_app

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


# --- ROUND-ROBIN KEY ROTATION LOAD BALANCER ---
class RotatingGroqLLM(BaseChatModel):
    """
    Round-robin load balancer that alternates API keys across distinct Groq accounts
    on every single request to bypass free-tier Rate Limits (429).
    """
    models: List[ChatGroq] = []
    _cycle: Any = None

    def __init__(self, api_keys: List[str], model_name: str = "llama-3.3-70b-versatile", **kwargs):
        super().__init__(**kwargs)
        # Instantiate a dedicated ChatGroq client for each provided API key
        self.models = [
            ChatGroq(groq_api_key=key.strip(), model=model_name, temperature=0.0)
            for key in api_keys if key and key.strip()
        ]
        if not self.models:
            raise ValueError("No valid Groq API keys provided for RotatingGroqLLM.")
        self._cycle = itertools.cycle(self.models)
        logger.info(f"Successfully initialized Key Rotator across {len(self.models)} Groq account(s).")

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[Any] = None,
        **kwargs: Any
    ) -> ChatResult:
        selected_model = next(self._cycle)
        # Call .get_secret_value() to safely inspect the key string
        key_preview = selected_model.groq_api_key.get_secret_value()[:8] if hasattr(selected_model.groq_api_key, "get_secret_value") else str(selected_model.groq_api_key)[:8]
        logger.info(f"[LOAD BALANCER] Routing request to Groq account (Key prefix: {key_preview}...)")
        return selected_model._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

    async def _agenerate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[Any] = None,
        **kwargs: Any
    ) -> ChatResult:
        selected_model = next(self._cycle)
        key_preview = selected_model.groq_api_key.get_secret_value()[:8] if hasattr(selected_model.groq_api_key, "get_secret_value") else str(selected_model.groq_api_key)[:8]
        logger.info(f"[LOAD BALANCER] Routing async request to Groq account (Key prefix: {key_preview}...)")
        return await selected_model._agenerate(messages, stop=stop, run_manager=run_manager, **kwargs)

    @property
    def _llm_type(self) -> str:
        return "groq-key-rotator"


def generate_evaluation_dataset() -> Dataset:
    test_questions = [
        "What operating system is used for telemetry management on the Savage Sentinel?",
        "What is the stall torque and max current for the Johnson N20 motor?",
        "If I run 2 Savage Sentinel robots simultaneously, each drawing max current across dual N20 motors at 12V, what is the total power draw in Watts?"
    ]

    ground_truths = [
        "Operating system telemetry is managed via Monk OS running on a Raspberry Pi edge node.",
        "The Johnson N20 motor has a stall torque of 0.5 kg-cm and a max current of 1.2A at 12V.",
        "The total power draw across 2 robots running dual N20 motors at 12V is exactly 57.6 Watts (2 * 2 * 1.2A * 12V)."
    ]

    logger.info("Initializing Day 1 Hybrid Retrieval Engine for test suite...")
    retriever = HybridRetrievalEngine()

    questions_list = []
    answers_list = []
    contexts_list = []
    ground_truths_list = []

    for idx, query in enumerate(test_questions):
        logger.info(f"Running CI/CD Benchmark on Query #{idx+1}: '{query}'")
        
        # 1. Fetch Context Chunks from Day 1 Qdrant Pipeline
        retrieved_results = retriever.search_and_rerank(query, top_k_initial=10, top_k_final=2)
        extracted_contexts = [res.text for res in retrieved_results]
        
        # 2. Fetch Agent Answer from Day 2 LangGraph Pipeline
        initial_state = {"messages": [HumanMessage(content=query)]}
        final_state = agent_app.invoke(initial_state, config={"recursion_limit": 6})
        agent_answer = final_state["messages"][-1].content

        questions_list.append(query)
        answers_list.append(agent_answer)
        contexts_list.append(extracted_contexts)
        ground_truths_list.append(ground_truths[idx])

    eval_dict = {
        "user_input": questions_list,
        "question": questions_list,
        "response": answers_list,
        "answer": answers_list,
        "retrieved_contexts": contexts_list,
        "contexts": contexts_list,
        "reference": ground_truths_list,
        "ground_truth": ground_truths_list
    }
    return Dataset.from_dict(eval_dict)


def run_ragas_evaluation():
    # Collect available Groq keys from environment
    key1 = os.environ.get("GROQ_API_KEY_1") or os.environ.get("GROQ_API_KEY")
    key2 = os.environ.get("GROQ_API_KEY_2")
    
    api_keys = [k for k in [key1, key2] if k]
    if not api_keys:
        raise ValueError("No Groq API keys found! Please set $env:GROQ_API_KEY_1 and $env:GROQ_API_KEY_2")

    logger.info("Generating evaluation dataset from live pipeline execution...")
    eval_dataset = generate_evaluation_dataset()

    logger.info("Configuring Load-Balanced Groq Key Rotator as automated RAGAS judge...")
    rotating_groq = RotatingGroqLLM(api_keys=api_keys, model_name="llama-3.3-70b-versatile")
    judge_llm = LangchainLLMWrapper(rotating_groq)

    logger.info("Loading local embeddings for RAGAS relevancy distance math...")
    hf_embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    judge_embeddings = LangchainEmbeddingsWrapper(hf_embeddings)

    logger.info("Executing RAGAS CI/CD Evaluation Suite with Multi-Account Load Balancing...")
    
    # Run with max_workers=2 since we have 2 accounts active!
    results = evaluate(
        dataset=eval_dataset,
        metrics=[
            context_precision,
            faithfulness,
            answer_relevancy
        ],
        llm=judge_llm,
        embeddings=judge_embeddings,
        run_config=RunConfig(max_workers=2, max_retries=5)
    )

    df = results.to_pandas()

    print("\n" + "="*80)
    print("--- 2026 RAGAS AUTOMATED CI/CD BENCHMARK REPORT ---")
    print("="*80)
    print(f"Overall Context Precision : {df['context_precision'].mean():.4f} (Target: > 0.85)")
    print(f"Overall Faithfulness      : {df['faithfulness'].mean():.4f} (Target: > 0.90)")
    print(f"Overall Answer Relevancy  : {df['answer_relevancy'].mean():.4f} (Target: > 0.85)")
    print("-" * 80)
    
    for index, row in df.iterrows():
        print(f"\n[Test Case #{index+1}]")
        print(f"Q: {row['user_input']}")
        print(f"A: {str(row['response'])[:120]}...")
        print(f"Scores -> Precision: {row['context_precision']:.2f} | Faithfulness: {row['faithfulness']:.2f} | Relevancy: {row['answer_relevancy']:.2f}")
    print("\n" + "="*80)
    print("--- EVALUATION SUITE COMPLETE ---")


if __name__ == "__main__":
    run_ragas_evaluation()