from pathlib import Path

from crewai.tools import tool
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


POLICY_PATH = (
    Path(__file__).resolve().parents[1]
    / "company_docs"
    / "northstar_support_policy.txt"
)


def retrieve_policy(query: str, top_k: int = 3) -> list[tuple[float, str]]:
    """Find the policy paragraphs most relevant to a question."""
    text = POLICY_PATH.read_text(encoding="utf-8")
    chunks = [paragraph.strip() for paragraph in text.split("\n\n") if paragraph.strip()]

    if not chunks:
        return []

    # Turn each policy paragraph and the question into word-based vectors.
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    vectors = vectorizer.fit_transform(chunks + [query])

    # Compare the question vector with each policy paragraph.
    scores = cosine_similarity(vectors[-1], vectors[:-1]).ravel()
    ranked = sorted(
        enumerate(scores),
        key=lambda item: item[1],
        reverse=True,
    )[:top_k]

    return [(float(score), chunks[index]) for index, score in ranked]


@tool("Northstar policy search")
def policy_rag_search(query: str) -> str:
    """Search the Northstar support policy and return relevant passages as evidence."""
    results = retrieve_policy(query)

    # Low similarity means the policy may not contain an answer.
    if not results or results[0][0] < 0.06:
        return (
            "NO_POLICY_EVIDENCE: No relevant passage was found. "
            "Do not answer using general knowledge."
        )

    return "\n\n".join(
        f"[similarity={score:.3f}] {passage}"
        for score, passage in results
        if score >= 0.06
    )