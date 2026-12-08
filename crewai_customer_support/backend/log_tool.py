import csv
from pathlib import Path

from crewai.tools import tool


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOG_FILE = PROJECT_ROOT / "data" / "support_log.csv"

LOG_FIELDS = [
    "timestamp",
    "customer_name",
    "question",
    "answer",
    "source",
]

ALLOWED_SOURCES = {
    "company_policy",
    "web_fallback",
    "unresolved",
}


@tool("Append support interaction to CSV log")
def append_support_log(
    timestamp: str,
    customer_name: str,
    question: str,
    answer: str,
    source: str,
) -> str:
    """Append a customer question and answer to the support log CSV file."""
    if source not in ALLOWED_SOURCES:
        return (
            "LOG_ERROR: source must be company_policy, "
            "web_fallback, or unresolved."
        )

    try:
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        file_exists = LOG_FILE.exists() and LOG_FILE.stat().st_size > 0

        with LOG_FILE.open("a", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=LOG_FIELDS)

            if not file_exists:
                writer.writeheader()

            writer.writerow(
                {
                    "timestamp": timestamp,
                    "customer_name": customer_name,
                    "question": question,
                    "answer": answer,
                    "source": source,
                }
            )

        return f"Logged interaction to {LOG_FILE.relative_to(PROJECT_ROOT)}."

    except OSError as error:
        return f"LOG_ERROR: {error}"