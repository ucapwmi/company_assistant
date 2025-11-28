# src/tools.py
"""
Tools module for search and information retrieval.

This module provides two primary capabilities:
1. External internet search and lightweight content scraping.
2. Internal knowledge search through the local RAG (Retrieval-Augmented Generation) system.

The goal is to supply grounded factual context that the routing agent can use
to answer user questions. The internet search prioritizes verifiable primary
sources by fetching not only search snippets but also the contents of web pages.
The internal search uses FAISS-based vector retrieval.

Functions:
    search_internet(query): Perform a real-time internet search and aggregate sources.
    search_internal_knowledge(query): Retrieve internal company knowledge via RAG.

Dependencies:
    - DDGS or duckduckgo_search (automatic compatibility handling)
    - BeautifulSoup for HTML parsing
    - src.rag.retrieve_context
"""

import requests
from typing import List

try:
    from ddgs import DDGS
except ImportError:  # Backwards compatibility with older package name
    from duckduckgo_search import DDGS
from bs4 import BeautifulSoup

from src.rag import retrieve_context

USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 Safari/605.1.15"
)


def _fetch_url_content(url: str, max_chars: int = 1200) -> str:
    """Best-effort fetch of a web page to extract clean text."""
    try:
        response = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=10)
        response.raise_for_status()
    except requests.RequestException:
        return ""

    soup = BeautifulSoup(response.text, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()

    text = " ".join(soup.stripped_strings)
    return text[:max_chars]

def search_internet(query: str, max_results: int = 4) -> str:
    """Performs a real-time search and fetches primary sources for better grounding."""
    try:
        ddgs = DDGS()
        results = ddgs.text(query, max_results=max_results)
        
        if not results:
            return "Internet search yielded no results."

        snippets: List[str] = []
        for i, res in enumerate(results):
            title = res.get("title", "Untitled Result")
            body = res.get("body", "").strip()
            url = res.get("href", "")

            fetched = _fetch_url_content(url) if url else ""
            merged_context = body
            if fetched:
                merged_context += f"\n[Fetched Content]: {fetched}"

            snippets.append(
                f"Result {i+1}: {title}\nURL: {url}\nSummary: {merged_context.strip()}\n"
            )
        
        return "\n".join(snippets)
    except Exception as e:
        return f"Internet search failed: {e}"

def search_internal_knowledge(query: str) -> str:
    """Retrieves context from the local Faiss RAG system."""
    return retrieve_context(query)