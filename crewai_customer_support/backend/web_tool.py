from ddgs import DDGS
from crewai.tools import tool


@tool("Public web search and page extraction")
def public_web_search(query: str) -> str:
    """Search public web pages and extract text for an external-information fallback."""
    try:
        search = DDGS()
        results = search.text(query, max_results=5)

        if not results:
            return "NO_WEB_RESULTS: The search returned no results."

        evidence = []

        for result in results[:3]:
            title = result.get("title", "Untitled")
            url = result.get("href", "")
            snippet = result.get("body", "")
            page_text = ""

            if url:
                try:
                    extracted = search.extract(url, fmt="text_plain")
                    page_text = str(extracted)[:1500]
                except Exception:
                    page_text = "Page text could not be extracted; use the search snippet only."

            evidence.append(
                f"Title: {title}\n"
                f"URL: {url}\n"
                f"Search snippet: {snippet}\n"
                f"Extracted page text: {page_text}"
            )

        return "\n\n---\n\n".join(evidence)

    except Exception as error:
        return (
            "WEB_SEARCH_UNAVAILABLE: "
            f"{type(error).__name__}. Do not invent search results."
        )