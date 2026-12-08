# CrewAI Customer Support Agent

A learning project that answers customer questions using a company policy document, falls back to public web search when policy evidence is missing, and records each interaction.

## Architecture

```mermaid
flowchart TD
    U[Customer] --> S[Streamlit chat UI]
    S -->|POST /api/support| F[FastAPI backend]
    F --> C[CrewAI sequential crew]
    C --> A1[1. Company Policy Agent]
    A1 --> R[RAG search tool]
    R --> D[(northstar_support_policy.txt)]
    A1 -->|POLICY_ANSWER or POLICY_NOT_FOUND| A2[2. Web Research Agent]
    A2 -->|Only if policy evidence is missing| W[Web search and page extraction tool]
    A2 --> A3[3. Logging Agent]
    A3 --> L[CSV logging tool]
    L --> X[(data/support_log.csv)]
    A2 --> F
    F --> S
```

## How it works

1. The policy agent searches the local Northstar policy document using a TF-IDF similarity search.
2. If relevant policy evidence is found, it answers from that evidence.
3. If the policy does not contain the answer, the web agent searches public pages. Web information is labeled as external and includes source links; it is never presented as Northstar policy.
4. The logging agent records the timestamp, customer name, question, answer, and source in `data/support_log.csv`.

The crew uses CrewAI's sequential process: the policy task runs first, the web task receives its result, and the logging task records the final response.

## Project files

- `company_docs/northstar_support_policy.txt` — sample company policy used as the RAG source.
- `validation_cases.csv` — sample questions and expected routes for manual checks.
- `backend/rag_tool.py` — retrieves relevant passages and marks missing evidence.
- `backend/web_tool.py` — searches the public web and extracts page text.
- `backend/log_tool.py` — appends interactions to a CSV file.
- `backend/support_crew.py` — defines and runs the three-agent CrewAI workflow.
- `backend/main.py` — FastAPI endpoints.
- `streamlit_app.py` — Streamlit chat interface.
- `.env` — local OpenAI key and model configuration; do not commit this file.
- `data/support_log.csv` — generated interaction log; excluded from Git.

## Setup

Use Python 3.13 for this project.

```cmd
py -3.13 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
```

Create a `.env` file in the project root with your own OpenAI API key:

```text
OPENAI_API_KEY=your_api_key_here
LLM_MODEL=openai/gpt-4o-mini
```

Keep the real API key private. The `.gitignore` file excludes `.env`.

## Run the application

Start FastAPI in the first terminal:

```cmd
.venv\Scripts\activate.bat
python -m uvicorn backend.main:app --reload
```

Start Streamlit in a second terminal:

```cmd
.venv\Scripts\activate.bat
python -m streamlit run streamlit_app.py
```

FastAPI health check: `http://127.0.0.1:8000/health`  
Interactive API docs: `http://127.0.0.1:8000/docs`  
Streamlit chat: `http://localhost:8501`

## Validation

Use the cases in `validation_cases.csv` to check the main routes:

- Ask when subscription access ends after cancellation; expect a policy-based answer.
- Ask what multifactor authentication is; expect an externally sourced answer with URLs.
- Ask for information absent from the policy and not verifiable on the web; expect an unresolved response rather than a guess.
- Open `data/support_log.csv` and confirm each interaction includes the correct customer name, question, timestamp, answer, and source.

## Limitations

This is a learning demo with a fictional company policy. TF-IDF retrieval is a simple word-based method and may miss related wording. Web results can be irrelevant or unavailable, so the agent should only answer from relevant evidence and mark unsupported questions unresolved.

## References

- [CrewAI documentation](https://docs.crewai.com/)
- [FastAPI documentation](https://fastapi.tiangolo.com/)
- [Streamlit documentation](https://docs.streamlit.io/)
- [DDGS project](https://github.com/deedy5/ddgs)