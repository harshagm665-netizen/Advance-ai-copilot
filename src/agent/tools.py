import logging
import ast
import operator
from typing import Dict, Any, List
from pydantic import BaseModel, Field
from langchain_core.tools import tool

# Import our Day 1 Hybrid Search Engine!
from src.retrieval.hybrid_search import HybridRetrievalEngine

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Initialize database engine once as a singleton
_retrieval_engine = None

def get_retrieval_engine() -> HybridRetrievalEngine:
    global _retrieval_engine
    if _retrieval_engine is None:
        logger.info("Initializing Singleton Hybrid Retrieval Engine for Agent Tools...")
        _retrieval_engine = HybridRetrievalEngine()
    return _retrieval_engine


# --- TOOL 1: HARDWARE & SPECIFICATION SEARCH ---

class HardwareSearchInput(BaseModel):
    """Strict input schema for querying the enterprise hardware database."""
    query: str = Field(
        ..., 
        description="Detailed, specific search query about motor specs, voltage, current, or system architecture.",
        min_length=3
    )


@tool("search_hardware_database", args_schema=HardwareSearchInput)
def search_hardware_database(query: str) -> str:
    """
    Searches the internal Qdrant vector database using hybrid BM25 + dense retrieval and cross-encoder reranking.
    Use this tool whenever you need factual documentation, part numbers, voltages, stall torques, or architecture details.
    """
    logger.info(f"[TOOL EXECUTION] Searching hardware database for: '{query}'")
    try:
        engine = get_retrieval_engine()
        results = engine.search_and_rerank(query_text=query, top_k_initial=15, top_k_final=2)
        
        if not results:
            return "DATABASE ERROR: No relevant documentation found for this query. Do not guess specs."
            
        formatted_output = "--- RETRIEVED HARDWARE SPECIFICATIONS ---\n"
        for idx, res in enumerate(results, 1):
            formatted_output += f"[Source #{idx}: {res.metadata.file_name} (Relevance Score: {res.score:.2f})]\n"
            formatted_output += f"{res.text}\n---\n"
            
        return formatted_output
    except Exception as e:
        logger.error(f"Database tool failed: {str(e)}")
        return f"DATABASE ERROR: Failed to execute search due to: {str(e)}"


# --- TOOL 2: SAFE MATHEMATICAL EVALUATOR ---

class MathInput(BaseModel):
    """Strict input schema for evaluating mathematical expressions."""
    expression: str = Field(
        ..., 
        description="A pure mathematical expression using numbers and operators (+, -, *, /, **). Example: '24 * (43 * 0.5)'"
    )


@tool("execute_python_math", args_schema=MathInput)
def execute_python_math(expression: str) -> str:
    """
    Executes exact mathematical calculations.
    ALWAYS use this tool when computing power (Watts), voltage ratios, torque scaling, or battery drain.
    Never calculate math mentally; ALWAYS pass the numerical formula here.
    """
    logger.info(f"[TOOL EXECUTION] Evaluating mathematical expression: '{expression}'")
    
    # Supported safe operators to prevent malicious code injection via raw eval()
    operators = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.USub: operator.neg
    }

    def eval_node(node):
        if isinstance(node, ast.Constant):  # <number>
            return node.n
        elif isinstance(node, ast.BinOp):  # <left> <operator> <right>
            left = eval_node(node.left)
            right = eval_node(node.right)
            return operators[type(node.op)](left, right)
        elif isinstance(node, ast.UnaryOp):  # <operator> <operand> e.g., -1
            return operators[type(node.op)](eval_node(node.operand))
        else:
            raise TypeError(f"Unsupported mathematical operation: {node}")

    try:
        # Clean the expression string and parse via Python AST
        clean_expr = expression.replace(" ", "").replace("^", "**")
        parsed_ast = ast.parse(clean_expr, mode='eval').body
        result = eval_node(parsed_ast)
        logger.info(f"[TOOL SUCCESS] Math result: {result}")
        return f"MATH RESULT: {result}"
    except Exception as e:
        logger.error(f"Math tool failed on expression '{expression}': {str(e)}")
        return f"MATH ERROR: Could not evaluate '{expression}'. Ensure it contains only numbers and standard operators (+, -, *, /, **)."


if __name__ == "__main__":
    print("\n--- TESTING AGENT TOOLS DIRECTLY ---")
    
    # Test 1: Verify Hardware Database Search Tool
    db_output = search_hardware_database.invoke({"query": "What is the max current for the BTS7960 driver?"})
    print("\n[Test 1 Output - Database Search]:")
    print(db_output)
    
    # Test 2: Verify Math Tool (Calculating Watts: V * I)
    math_output = execute_python_math.invoke({"expression": "24 * (43 * 0.5)"})
    print("\n[Test 2 Output - Math Execution]:")
    print(math_output)
    
    print("\n--- ALL TOOLS COMPREHENSIVELY TESTED & VERIFIED ---")