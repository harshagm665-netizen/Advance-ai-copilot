import logging
import os
import operator
from typing import TypedDict, Annotated, Sequence
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode, tools_condition
from src.agent.tools import search_hardware_database, execute_python_math

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Core tools bound to the reasoning node
COPILOT_TOOLS = [search_hardware_database, execute_python_math]

SYSTEM_PROMPT = """You are the autonomous hardware engineering copilot for the Savage Sentinel robotics platform.
You assist engineers with electrical power calculations, Monk OS real-time telemetry configuration, and Johnson N20 actuator troubleshooting.
Always use `search_hardware_database` to look up physical specifications before answering.
Never perform mental arithmetic; always route numerical expressions through `execute_python_math`.
If a tool execution fails, read the error message, correct your parameters, and try again."""


class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], operator.add]


def _get_llm():
    api_key = os.environ.get("GROQ_API_KEY_1") or os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise ValueError("Missing Groq API Key! Set $env:GROQ_API_KEY_1")
    llm = ChatGroq(groq_api_key=api_key, model="llama-3.3-70b-versatile", temperature=0.0)
    return llm.bind_tools(COPILOT_TOOLS)


def reason_node(state: AgentState):
    """Executes the core LLM reasoning step, generating tool calls or final engineering answers."""
    logger.info("Executing LangGraph reasoning node...")
    llm = _get_llm()
    messages = list(state["messages"])
    
    # Prepend system prompt if not already present in the history
    if not messages or not isinstance(messages[0], SystemMessage):
        messages.insert(0, SystemMessage(content=SYSTEM_PROMPT))
        
    response = llm.invoke(messages)
    return {"messages": [response]}


# Construct cyclic ReAct StateGraph
workflow = StateGraph(AgentState)
workflow.add_node("reason", reason_node)
workflow.add_node("tools", ToolNode(COPILOT_TOOLS))

workflow.set_entry_point("reason")
workflow.add_conditional_edges("reason", tools_condition, {"tools": "tools", END: END})
workflow.add_edge("tools", "reason")  # Loops back to reason node for self-healing tool retry

agent_app = workflow.compile()


def run_agent_workflow(query: str) -> str:
    """Clean callable wrapper function invoked directly by the FastAPI web server."""
    logger.info(f"Invoking compiled LangGraph workflow with query: '{query[:80]}...'")
    initial_state = {"messages": [HumanMessage(content=query)]}
    final_state = agent_app.invoke(initial_state, config={"recursion_limit": 8})
    return final_state["messages"][-1].content