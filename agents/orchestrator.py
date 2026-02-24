from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate
import json
import re


llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)

prompt = PromptTemplate(
    input_variables=["user_prompt"],
    template="""
You are a parser.

Extract intent from the user request.
Return ONLY valid JSON.
Do NOT include explanations or extra text.

JSON format:
{{
  "city": "<city>",
  "intent": "price_trends",
  "time_range": "last_5_years"
}}

User request:
{user_prompt}
"""
)

def run_orchestrator(user_prompt: str) -> dict:
    response = llm.invoke(prompt.format(user_prompt=user_prompt))
    text = response.content.strip()

    # 🔑 THIS is the real fix
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"LLM did not return JSON:\n{text}")

    return json.loads(match.group())