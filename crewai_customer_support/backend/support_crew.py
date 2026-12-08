import os
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from crewai import Agent, Crew, Process, Task
from dotenv import load_dotenv

from backend.log_tool import append_support_log
from backend.rag_tool import policy_rag_search
from backend.web_tool import public_web_search


PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")
MODEL = os.getenv("LLM_MODEL", "openai/gpt-4o-mini")


def _task_text(task_output) -> str:
    """Get the readable text from one CrewAI task result."""
    return str(getattr(task_output, "raw", task_output)).strip()


def run_support_crew(customer_name: str, question: str) -> dict[str, str]:
    policy_agent = Agent(
        role="Northstar Policy Support Agent",
        goal="Answer from the Northstar policy only, or clearly mark the answer as not found.",
        backstory="You are a careful support specialist who never invents company policy.",
        tools=[policy_rag_search],
        llm=MODEL,
        verbose=True,
        allow_delegation=False,
    )

    web_agent = Agent(
        role="Web Research Fallback Agent",
        goal="Use web evidence only when the policy agent cannot answer.",
        backstory=(
            "You distinguish external information from company policy, cite sources, "
            "and never invent findings."
        ),
        tools=[public_web_search],
        llm=MODEL,
        verbose=True,
        allow_delegation=False,
    )

    log_agent = Agent(
        role="Support Interaction Logging Agent",
        goal="Record every interaction accurately in the support CSV using the logging tool.",
        backstory="You maintain a reliable support interaction log.",
        tools=[append_support_log],
        llm=MODEL,
        verbose=True,
        allow_delegation=False,
    )

    policy_task = Task(
        description=(
            "Customer: {customer_name}\n"
            "Question: {question}\n\n"
            "You must search the Northstar policy using your tool. Use only "
            "retrieved policy evidence. If the tool returns NO_POLICY_EVIDENCE, "
            "begin exactly with POLICY_NOT_FOUND: and say the policy does not "
            "contain the answer. If relevant evidence is returned, begin exactly "
            "with POLICY_ANSWER: and answer using only that evidence. Do not guess."
        ),
        expected_output="A policy-grounded answer marked POLICY_ANSWER:, or POLICY_NOT_FOUND:.",
        agent=policy_agent,
    )

    web_task = Task(
        description=(
            "Customer name: {customer_name}\n"
    "Customer question: {question}\n\n"
    "Read the policy agent's result from the prior task context. "
    "If it starts with POLICY_ANSWER:, do not search. Preserve the answer "
    "and start with SOURCE: company_policy.\n"
    "If it starts with POLICY_NOT_FOUND:, you MUST call the "
    "'Public web search and page extraction' tool exactly once, using the "
    "exact Customer question above as the search query. Do not replace it "
    "with a different topic. Answer only with claims supported by the tool "
    "results. Start with SOURCE: web_fallback, label the answer as external, "
    "and cite URLs. If the results do not answer the exact customer question, "
    "start with SOURCE: unresolved and say it could not be verified. "
    "Never present web information as Northstar policy."
        ),
        expected_output=(
            "The policy answer, a clearly labeled external answer with URLs, "
            "or an unresolved answer."
        ),
        agent=web_agent,
        context=[policy_task],
    )

    log_task = Task(
        description=(
            "Record this interaction using the append support log tool.\n"
    "Use these exact values; do not copy the customer name or question "
    "from prior task results:\n"
    "Timestamp: {timestamp}\n"
    "Customer name: {customer_name}\n"
    "Customer question: {question}\n\n"
    "Read the final answer and SOURCE marker from the prior task context. "
    "Call the logging tool exactly once with the timestamp, customer name, "
    "customer question, final answer, and source. The source must be "
    "company_policy, web_fallback, or unresolved according to the SOURCE marker. "
    "Return the tool's confirmation or error."
        ),
        expected_output="Confirmation that the interaction was logged, or a logging error.",
        agent=log_agent,
        context=[policy_task, web_task],
    )

    crew = Crew(
        agents=[policy_agent, web_agent, log_agent],
        tasks=[policy_task, web_task, log_task],
        process=Process.sequential,
        verbose=True,
    )

    timestamp = datetime.now(ZoneInfo("Asia/Kolkata")).isoformat(timespec="seconds")

    result = crew.kickoff(
        inputs={
            "customer_name": customer_name,
            "question": question,
            "timestamp": timestamp,
        }
    )

    outputs = getattr(result, "tasks_output", [])
    policy_answer = _task_text(outputs[0]) if len(outputs) > 0 else ""
    final_answer = _task_text(outputs[1]) if len(outputs) > 1 else _task_text(result)
    log_status = _task_text(outputs[2]) if len(outputs) > 2 else "No logging result returned."

    return {
        "customer_name": customer_name,
        "question": question,
        "timestamp": timestamp,
        "policy_answer": policy_answer,
        "answer": final_answer,
        "log_status": log_status,
    }


if __name__ == "__main__":
    name = input("Customer name: ")
    question = input("Customer question: ")

    response = run_support_crew(name, question)

    print("\nFinal response:")
    print(response["answer"])
    print("\nLog status:")
    print(response["log_status"])