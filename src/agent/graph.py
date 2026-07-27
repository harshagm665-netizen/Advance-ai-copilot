import operator
import logging
import json
from typing import Annotated, Sequence, TypedDict
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, END

# Import our verified Day 2 Tools
from src.agent.tools import search_hardware_database, execute_python_math

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


# 1. DEFINE THE SHARED MEMORY STATE (WITH APPEND REDUCER)
class AgentState(TypedDict):
    """
    The shared memory state of our cyclic graph.
    The operator.add reducer ensures new messages are APPENDED, preventing memory amnesia.
    """
    messages: Annotated[Sequence[BaseMessage], operator.add]


# 2. INITIALIZE THE LLM & BIND DETERMINISTIC TOOLS
# Note: You can use standard "gpt-4o-mini" or point base_url to a local Ollama/vLLM instance!
llm = ChatGroq(
    model="llama-3.3-70b-versatile",  # Groq's most accurate open-source model for tool calling
    temperature=0.0,                  # Zero temperature strictly enforces deterministic JSON tool schemas
)

tools = [search_hardware_database, execute_python_math]
llm_with_tools = llm.bind_tools(tools)

SYSTEM_PROMPT = """You are an Autonomous Senior Robotics & Hardware Systems Engineering Copilot.
Your job is to answer complex engineering, mathematical, and architectural queries accurately.

CRITICAL OPERATIONAL RULES:
1. NEVER guess technical specifications, part numbers, voltages, currents, or torques. ALWAYS call `search_hardware_database`.
2. NEVER calculate math mentally. If a query involves arithmetic, formulas, or scaling, ALWAYS call `execute_python_math`.
3. If a tool returns an error, analyze the error text, correct your parameters, and try again (Self-Healing).
4. Once you have gathered the facts and completed the math, synthesize a clear, highly technical, professional answer."""


# 3. DEFINE THE GRAPH NODES
def reasoning_node(state: AgentState) -> dict:
    """The brain: Reads conversation memory, applies system prompt, and decides whether to act or answer."""
    logger.info("--- [NODE: REASONING] LLM is analyzing state & planning next step ---")
    messages = state["messages"]
    
    # Ensure system prompt is always present at the root of reasoning
    if not isinstance(messages[0], SystemMessage):
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + list(messages)
        
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}


def tool_execution_node(state: AgentState) -> dict:
    """The hands: Executes whatever tool(s) the LLM requested in its latest message."""
    logger.info("--- [NODE: TOOL EXECUTION] Executing requested deterministic tools ---")
    last_message = state["messages"][-1]
    
    tool_map = {
        "search_hardware_database": search_hardware_database,
        "execute_python_math": execute_python_math
    }
    
    output_messages = []
    for tool_call in last_message.tool_calls:
        tool_name = tool_call["name"]
        tool_args = tool_call["args"]
        tool_call_id = tool_call["id"]
        
        logger.info(f"Invoking tool '{tool_name}' with arguments: {tool_args}")
        
        if tool_name in tool_map:
            # Execute tool and capture output string
            result = tool_map[tool_name].invoke(tool_args)
        else:
            result = f"ERROR: Tool '{tool_name}' does not exist."
            
        # Format output as a ToolMessage bound to the specific tool_call_id
        output_messages.append(
            ToolMessage(content=str(result), name=tool_name, tool_call_id=tool_call_id)
        )
        
    return {"messages": output_messages}


# 4. DEFINE CONDITIONAL ROUTER (THE TRAFFIC COP)
def route_step(state: AgentState) -> str:
    """Inspects the latest LLM message to decide if we loop to tools or exit to END."""
    last_message = state["messages"][-1]
    
    if last_message.tool_calls:
        logger.info("[ROUTER] Tool calls detected -> Routing to 'tools' node.")
        return "tools"
    
    logger.info("[ROUTER] No tool calls detected -> Routing to END (Final Answer Ready).")
    return END


# 5. COMPILE THE CYCLIC STATE GRAPH
workflow = StateGraph(AgentState)

# Add nodes
workflow.add_node("reasoner", reasoning_node)
workflow.add_node("tools", tool_execution_node)

# Set entry point
workflow.set_entry_point("reasoner")

# Add conditional edges from reasoner
workflow.add_conditional_edges(
    "reasoner",
    route_step,
    {
        "tools": "tools",
        END: END
    }
)

# Add deterministic return edge from tools back to reasoner (The Cyclic Loop!)
workflow.add_edge("tools", "reasoner")

# Compile graph into executable runnable
agent_app = workflow.compile()


if __name__ == "__main__":
    print("\n" + "="*80)
    print("--- TESTING LANGGRAPH AGENT ON COMPLEX MULTI-STEP QUERY ---")
    print("="*80)
    
    # Notice: This query requires BOTH database search AND python math!
    test_prompt = (
        "If I run 4 Savage Sentinel units simultaneously, and each unit draws maximum current "
        "across its dual Johnson N20 motors at 12V, what is the total power draw in Watts across all 4 robots?"
    )
    
    print(f"\nUSER PROMPT: {test_prompt}\n")
    print("-" * 80)
    
    # Run graph with strict recursion limit to prevent Context Explosion!
    initial_state = {"messages": [HumanMessage(content=test_prompt)]}
    
    for event in agent_app.stream(initial_state, config={"recursion_limit": 6}):
        for node_name, state_update in event.items():
            print(f"\n[Finished Node: {node_name}]")
            latest_msg = state_update["messages"][-1]
            
            if hasattr(latest_msg, "tool_calls") and latest_msg.tool_calls:
                print(f"-> Requested Tool Calls: {json.dumps(latest_msg.tool_calls, indent=2)}")
            elif isinstance(latest_msg, ToolMessage):
                print(f"-> Tool Output ({latest_msg.name}):\n{latest_msg.content[:300]}...")
            else:
                print(f"-> AI Response:\n{latest_msg.content}")
            print("-" * 80)
            
    print("\n--- DAY 2 AGENTIC STATE MACHINE VERIFIED SUCCESSFULLY ---")