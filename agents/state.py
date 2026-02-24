from typing import Annotated, TypedDict
from langgraph.graph.message import add_messages


class State(TypedDict):
    messages: Annotated[list, add_messages]  # full conversation including tool calls/results
    intent: dict                              # populated by intent_parser node
    analysis: str                             # final answer from analyst node
