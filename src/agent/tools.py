import ast
import logging
import operator
from typing import Optional
from langchain_core.tools import tool
from src.retrieval.hybrid_search import HybridRetrievalEngine

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Singleton retriever instance initialized on first tool call
_retriever_instance: Optional[HybridRetrievalEngine] = None


def get_retriever() -> HybridRetrievalEngine:
    global _retriever_instance
    if _retriever_instance is None:
        _retriever_instance = HybridRetrievalEngine()
    return _retriever_instance


@tool
def search_hardware_database(query: str) -> str:
    """
    Searches the Savage Sentinel technical database for hardware specs, wiring diagrams, 
    thermal thresholds, and Monk OS operational guidelines.
    
    Args:
        query: Specific technical question or part name to look up.
    """
    logger.info(f"[TOOL EXECUTION] Searching hardware database for: '{query}'")
    try:
        retriever = get_retriever()
        chunks = retriever.search_and_rerank(query=query, top_k_initial=5, top_k_final=2, use_query_transform=True)
        if not chunks:
            return "No matching hardware documentation found in Qdrant vector database."
            
        results = []
        for i, chunk in enumerate(chunks, 1):
            results.append(f"[Source: {chunk.source} | Relevancy Score: {chunk.score:.4f}]\n{chunk.text}")
        return "\n\n".join(results)
    except Exception as e:
        logger.error(f"Hardware database search failed: {e}")
        return f"Database lookup error: {str(e)}"


@tool
def execute_python_math(expression: str) -> str:
    """
    Safely executes deterministic mathematical expressions (e.g., Ohm's Law, power dissipation, torque ratios).
    
    Args:
        expression: A mathematical expression string containing numbers and arithmetic operators (+, -, *, /, **, ()).
    """
    logger.info(f"[TOOL EXECUTION] Evaluating arithmetic expression: '{expression}'")
    
    supported_operators = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.USub: operator.neg,
        ast.UAdd: operator.pos,
    }

    def _eval(node):
        if isinstance(node, ast.Num):  # < Python 3.8 compatibility
            return node.n
        elif isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)):
                return node.value
            raise ValueError("Only numeric constants are permitted.")
        elif isinstance(node, ast.BinOp):
            op_type = type(node.op)
            if op_type in supported_operators:
                return supported_operators[op_type](_eval(node.left), _eval(node.right))
            raise ValueError(f"Unsupported binary operator: {op_type.__name__}")
        elif isinstance(node, ast.UnaryOp):
            op_type = type(node.op)
            if op_type in supported_operators:
                return supported_operators[op_type](_eval(node.operand))
            raise ValueError(f"Unsupported unary operator: {op_type.__name__}")
        else:
            raise ValueError(f"Unsupported AST node type: {type(node).__name__}")

    try:
        clean_expr = expression.strip().replace("^", "**")
        parsed_ast = ast.parse(clean_expr, mode="eval")
        result = _eval(parsed_ast.body)
        logger.info(f"[MATH SUCCESS] {clean_expr} = {result}")
        return str(result)
    except Exception as e:
        logger.warning(f"[MATH FAILED] Could not evaluate '{expression}': {e}")
        return f"Mathematical evaluation error: {str(e)}"