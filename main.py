from dotenv import load_dotenv
load_dotenv()

from langchain_core.messages import HumanMessage
from langgraph.types import Command

from agents.graph import build_graph


def main():
    graph = build_graph()
    config = {"configurable": {"thread_id": "session"}}

    user_prompt = input("Ask about Bay Area housing:\n> ")

    result = graph.invoke(
        {"messages": [HumanMessage(content=user_prompt)], "intent": {}, "analysis": ""},
        config,
    )

    # Handle clarification interrupts — graph pauses when query is ambiguous
    while True:
        state = graph.get_state(config)
        interrupts = [i for task in state.tasks for i in task.interrupts]
        if not interrupts:
            break
        question = interrupts[0].value
        print(f"\n{question}")
        user_input = input("> ")
        result = graph.invoke(Command(resume=user_input), config)

    print("\n" + result.get("analysis", result["messages"][-1].content))


if __name__ == "__main__":
    main()
