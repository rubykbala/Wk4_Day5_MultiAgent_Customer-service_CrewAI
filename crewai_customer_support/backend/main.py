from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from backend.support_crew import run_support_crew


app = FastAPI(
    title="Northstar Customer Support API",
    version="1.0.0",
)


class SupportRequest(BaseModel):
    customer_name: str = Field(min_length=1, max_length=120)
    question: str = Field(min_length=3, max_length=2000)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/api/support")
def support(request: SupportRequest):
    try:
        return run_support_crew(
            customer_name=request.customer_name.strip(),
            question=request.question.strip(),
        )
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="The support workflow failed. Check the backend terminal for details.",
        ) from error