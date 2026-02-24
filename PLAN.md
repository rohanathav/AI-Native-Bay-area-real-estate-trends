# Real Estate AI — Project Plan

## Goal
Build a working Bay Area real estate market analysis app that:
1. Answers natural language questions about housing prices and trends by zip code or city
2. Serves as a learning vehicle for AI-native development (LangGraph, agents, tools)

---

## Current State

### Data pipeline — DONE
- `etl/pipeline.py` downloads Redfin zip code market data weekly
- Filters to Bay Area (SF, East Bay, South Bay, North Bay) and 3 property types
- Stores 105,601 rows across 334 zip codes into `data/redfin.db` (SQLite)
- Run with: `source venv/bin/activate && python -m etl.pipeline`

### Data characteristics
- Source: Redfin Data Center (free, weekly updated)
- Granularity: zip code level, 3-month rolling windows
- History: 2012 – present
- Property types: Single Family Residential, Condo/Co-op, Townhouse
- Key metrics: median_sale_price, median_ppsf, homes_sold, inventory, median_dom,
  avg_sale_to_list, sold_above_list, months_of_supply, and YoY/MoM changes for most

### Old agents — TO BE REPLACED
- `agents/orchestrator.py`, `data_agent.py`, `analyst_agent.py`, `tools.py`
- These use a hardcoded sequential pipeline in `main.py` (no LangGraph, no real tools)
- Data was a 5-row dummy CSV — now replaced by redfin.db

---

## Next Step: Build the Agentic System

### Architecture
- **Framework:** LangGraph
- **Model:** Replace OpenAI with Anthropic (claude-sonnet-4-6)
- **3 agents (nodes)**, **2 tools**, **conditional edges**

### 2 Tools
1. `get_market_data(zip_code, property_type, num_periods)`
   - Queries SQLite housing_market table
   - Returns recent snapshots for a zip code

2. `lookup_zip_codes(city_or_neighborhood)`
   - Maps a city/area name (e.g. "Mountain View") to zip codes
   - Needed because city column in DB is null at zip code level

### 3 Agents (LangGraph nodes)
1. **Intent Parser**
   - Extracts structured intent: location, property type, what they want to know
   - Outputs routing decision: `clear` → data agent, `ambiguous` → clarifier

2. **Data Agent**
   - Has both tools bound via `llm.bind_tools([...])`
   - Decides what to fetch, can call tools multiple times (e.g. multi-zip comparison)

3. **Analyst**
   - Receives fetched data
   - Writes coherent natural language analysis

### LangGraph flow
```
START
  → [intent_parser]
      → ambiguous?  → [clarifier] → asks user for more info → back to intent_parser
      → clear?      → [data_agent]
                          → [analyst]
                                → END
```

### State (shared across nodes)
```python
class State(TypedDict):
    user_prompt: str
    intent: dict          # extracted by intent_parser
    fetched_data: list    # populated by data_agent tool calls
    analysis: str         # written by analyst
```

---

## Key Concepts Covered So Far
- Agent = prompt + LLM call + output parser (narrow, well-scoped job)
- Tools = functions with metadata bound to an LLM via `llm.bind_tools([...])`
- Nodes = stages in the LangGraph graph (don't have to be LLM calls)
- Edges = directed connections between nodes
- Conditional edges = LLM output determines which node runs next
- ReAct loop = LLM thinks → calls tool → gets result → thinks again → ...
- LangChain handles serializing tool schemas into the API request
- The LLM reads tool descriptions and decides whether/which to call
- Each agent gets its own LLM instance with its own bound tool set
