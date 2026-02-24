from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver

from agents.state import State
from agents.tools import get_market_data, lookup_zip_codes
from agents.nodes import intent_parser_node, clarifier_node, data_agent_node, analyst_node


def _route_after_intent(state: State) -> str:
    """After intent parsing: go to clarifier if ambiguous, else data agent."""
    if state["intent"].get("ambiguous"):
        return "clarifier"
    return "data_agent"


def _route_after_data_agent(state: State) -> str:
    """After data agent: execute tool calls if any, else move to analyst."""
    last = state["messages"][-1]
    if hasattr(last, "tool_calls") and last.tool_calls:
        return "tools"
    return "analyst"


def build_graph():
    tools_node = ToolNode([get_market_data, lookup_zip_codes])

    builder = StateGraph(State)

    # Nodes
    builder.add_node("intent_parser", intent_parser_node)
    builder.add_node("clarifier",     clarifier_node)
    builder.add_node("data_agent",    data_agent_node)
    builder.add_node("tools",         tools_node)
    builder.add_node("analyst",       analyst_node)

    # Edges
    builder.add_edge(START, "intent_parser")

    builder.add_conditional_edges("intent_parser", _route_after_intent, {
        "clarifier":  "clarifier",
        "data_agent": "data_agent",
    })

    # Clarifier loops back to intent_parser with the user's clarification added
    builder.add_edge("clarifier", "intent_parser")

    builder.add_conditional_edges("data_agent", _route_after_data_agent, {
        "tools":   "tools",
        "analyst": "analyst",
    })

    # Tools loop back to data_agent (ReAct loop)
    builder.add_edge("tools", "data_agent")

    builder.add_edge("analyst", END)

    # MemorySaver checkpointer is required for human-in-the-loop interrupts
    memory = MemorySaver()
    return builder.compile(checkpointer=memory)
