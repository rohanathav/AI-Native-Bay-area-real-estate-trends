import json
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.types import interrupt

from agents.state import State
from agents.tools import get_market_data, lookup_zip_codes

# Shared LLM — reads OPENAI_API_KEY from environment
_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)


# ---------------------------------------------------------------------------
# Intent Parser
# ---------------------------------------------------------------------------

class Intent(BaseModel):
    zip_codes: list[str] = Field(
        description="Zip codes explicitly mentioned by the user. Empty list if none given."
    )
    cities: list[str] = Field(
        description="City or area names mentioned if no zip codes were given."
    )
    property_type: str = Field(
        description=(
            "One of: 'Single Family Residential', 'Condo/Co-op', 'Townhouse'. "
            "Default to 'Single Family Residential' if not specified."
        )
    )
    query_type: str = Field(
        description=(
            "One of: 'current' (latest snapshot), "
            "'trend' (how things changed over time), "
            "'comparison' (comparing two or more areas)."
        )
    )
    ambiguous: bool = Field(
        description="True only when NO location (city or zip) is present in the query."
    )
    clarification_question: str = Field(
        description="Question to ask the user if ambiguous. Empty string otherwise."
    )


_INTENT_SYSTEM = """\
You are a parser for Bay Area real estate queries.

Extract the user's intent into structured fields. Rules:
- Put explicit zip codes in zip_codes[]. Put city/area names in cities[].
- Set ambiguous=True only when there is NO location at all in the query.
- Default property_type to 'Single Family Residential' unless the user specifies otherwise.
- query_type: use 'trend' for questions about changes over time, 'comparison' for
  side-by-side area comparisons, 'current' for everything else.
"""

_intent_llm = _llm.with_structured_output(Intent)


def intent_parser_node(state: State) -> dict:
    messages = [SystemMessage(content=_INTENT_SYSTEM)] + state["messages"]
    intent: Intent = _intent_llm.invoke(messages)
    return {"intent": intent.model_dump()}


# ---------------------------------------------------------------------------
# Clarifier  (human-in-the-loop)
# ---------------------------------------------------------------------------

def clarifier_node(state: State) -> dict:
    """Pause the graph and ask the user for clarification."""
    question = state["intent"].get("clarification_question", "Could you clarify your question?")
    user_response = interrupt(question)
    return {"messages": [HumanMessage(content=user_response)]}


# ---------------------------------------------------------------------------
# Data Agent
# ---------------------------------------------------------------------------

_DATA_SYSTEM = """\
You are a real estate data retrieval agent for the Bay Area.
Your job is to call the available tools to fetch the data the user is asking about.

User intent: {intent}

Guidelines:
- If cities are provided but no zip codes, call lookup_zip_codes first for each city.
- For 'trend' queries use num_periods=12 (~3 years). For 'current' use num_periods=4.
- For 'comparison' queries fetch data for each area separately.
- Fetch data for the most representative zip code(s) — do not over-fetch.
- Once you have all the data you need, stop calling tools.
"""

_data_llm = _llm.bind_tools([get_market_data, lookup_zip_codes])


def data_agent_node(state: State) -> dict:
    intent = state["intent"]
    system = _DATA_SYSTEM.format(intent=json.dumps(intent))
    messages = [SystemMessage(content=system)] + state["messages"]
    response = _data_llm.invoke(messages)
    return {"messages": [response]}


# ---------------------------------------------------------------------------
# Analyst
# ---------------------------------------------------------------------------

_ANALYST_SYSTEM = """\
You are a Bay Area real estate market analyst.
Using the data that was just fetched, answer the user's question clearly and concisely.

Guidelines:
- Lead with the single most important insight.
- Use specific numbers (prices, percentages, days on market).
- Explain YoY/MoM changes in plain English (e.g. "prices rose 8% year-over-year").
- Comment on competitiveness: mention sold_above_list and avg_sale_to_list when relevant.
- Keep the tone informative but accessible — no jargon.
"""

_analyst_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)


def analyst_node(state: State) -> dict:
    messages = [SystemMessage(content=_ANALYST_SYSTEM)] + state["messages"]
    response = _analyst_llm.invoke(messages)
    return {"messages": [response], "analysis": response.content}
