import os
from pathlib import Path

from crewai import Agent, Crew, Process, Task
from dotenv import load_dotenv

from backend.rag_tool import policy_rag_search


# Load the API key and model setting from the project's .env file.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")


def answer_policy_question(question: str) -> str:
    policy_agent = Agent(
        role="Northstar Policy Support Agent",
        goal=(
            "Answer customer questions using only evidence returned by "
            "the Northstar policy search tool."
        ),
        backstory=(
            "You are a careful customer support specialist. "
            "You never invent company policy."
        ),
        tools=[policy_rag_search],
        llm=os.getenv("LLM_MODEL", "openai/gpt-4o-mini"),
        verbose=True,
        allow_delegation=False,
    )

    policy_task = Task(
        description=(
            f"Customer question: {question}\n\n"
    "You must search the Northstar policy using your tool before answering. "
    "Use only the passages returned by that tool. If the tool returns "
    "NO_POLICY_EVIDENCE, begin your response exactly with "
    "'POLICY_NOT_FOUND:' and say the policy does not contain the answer. "
    "If the tool returns relevant evidence, begin with 'POLICY_ANSWER:' "
    "and answer using only that evidence. Do not guess."
        ),
        expected_output=(
            "A concise answer based only on the company policy, or a clear "
            "statement that the policy does not contain the answer."
        ),
        agent=policy_agent,
    )

    crew = Crew(
        agents=[policy_agent],
        tasks=[policy_task],
        process=Process.sequential,
        verbose=True,
    )

    result = crew.kickoff()
    return str(result)


if __name__ == "__main__":
    customer_question = input("Enter a customer question: ")
    print("\nAgent answer:")
    print(answer_policy_question(customer_question))