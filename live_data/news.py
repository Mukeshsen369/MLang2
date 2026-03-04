"""
MLang Phase 4 — News Headlines
================================
Sources: BBC RSS, Reuters RSS (free, no API key)
"""

import re
from .client_v2 import fetch_data

_SOURCES = {
    "bbc":     "https://feeds.bbci.co.uk/news/world/rss.xml",
    "reuters": "https://feeds.reuters.com/reuters/topNews",
    "ap":      "https://rsshub.app/apnews/topics/world-news",
}


def _get_news() -> tuple:
    data, citation = fetch_data(
        endpoint_key="news",
        url=_SOURCES["bbc"],
        ttl_type="news",
        source_name="BBC News / Reuters",
        freshness="updated frequently",
    )
    return data, citation


def _parse_rss_mock(data: list, topic: str = None, n: int = 5) -> list:
    """Filter and return news items."""
    if topic:
        topic_lower = topic.lower()
        filtered = [item for item in data
                    if topic_lower in item["title"].lower()
                    or topic_lower in item.get("source", "").lower()]
        if not filtered:
            # Broaden: split topic words
            words = topic_lower.split()
            filtered = [item for item in data
                        if any(w in item["title"].lower() for w in words if len(w) > 3)]
        if not filtered:
            filtered = data  # No match, return all
    else:
        filtered = data
    return filtered[:n]


def latest_news(topic: str = None, n: int = 5) -> str:
    data, citation = _get_news()
    if data is None:
        return "[Offline] News feed unavailable."

    items = _parse_rss_mock(data, topic, n)
    if not items:
        return f"No news found for: {topic}"

    if topic:
        header = f"Latest news — \"{topic}\":"
    else:
        header = "Latest headlines:"

    lines = [header]
    for item in items:
        src   = item.get("source", "")
        time_ = item.get("time", "")
        title = item["title"]
        url   = item.get("url", "")
        lines.append(f"\n  [{src}]  {time_}")
        lines.append(f"  {title}")
        if url:
            lines.append(f"  {url}")

    return "\n".join(lines) + "\n" + citation.format()


def news_summary(topic: str = None) -> str:
    """Compact news summary — just titles."""
    data, citation = _get_news()
    if data is None:
        return "[Offline] News feed unavailable."

    items = _parse_rss_mock(data, topic, 5)
    header = f"News ({topic or 'top headlines'}):"
    lines  = [header]
    for i, item in enumerate(items, 1):
        lines.append(f"  {i}. {item['title']}  [{item.get('source','')}  {item.get('time','')}]")

    return "\n".join(lines) + "\n" + citation.format()
