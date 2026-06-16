from langchain_core.tools import tool
from langchain_community.retrievers import WikipediaRetriever
from ddgs import DDGS

@tool
def wiki_search(query: str) -> str:
    """Search Wikipedia for a given query and return the result."""
    retriever = WikipediaRetriever()
    docs = retriever.invoke(query)
    return "\n\n".join([doc.page_content for doc in docs])

@tool
def duckduckgo_search(query: str) -> str:
    """Search DuckDuckGo for a given query and return the live and real data result."""
    with DDGS() as ddgs:
        results = ddgs.text(query, max_results=3)
        if not results:
            return "No results found."
        return "\n\n".join([f"Title: {r['title']}\nSnippet: {r['body']}" for r in results])