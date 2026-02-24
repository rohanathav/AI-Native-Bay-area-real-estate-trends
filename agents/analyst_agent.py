from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate
import json

llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)

prompt = PromptTemplate(
    input_variables=["payload"],
    template="""
You are a real estate analyst.

Given this structured housing data:
{payload}

Explain price trends clearly in plain English.
Mention increases, decreases, and overall direction.
"""
)

def run_analyst_agent(payload: dict) -> str:
    response = llm.invoke(prompt.format(payload=json.dumps(payload, indent=2)))
    return response.content
