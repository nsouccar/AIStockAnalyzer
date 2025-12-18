"""
News fetcher using Google News RSS feeds.
Retrieves recent news headlines for stock analysis.
"""

import feedparser
import re
from datetime import datetime
from typing import List, Optional
from urllib.parse import quote


def get_stock_news(ticker: str, company_name: str = "", num_articles: int = 10) -> List[dict]:
    """
    Fetch recent news articles for a stock from Google News RSS.

    Args:
        ticker: Stock ticker symbol
        company_name: Full company name for better search results
        num_articles: Number of articles to fetch

    Returns:
        List of news articles with title, source, date, and link
    """
    articles = []

    # Search terms - try both ticker and company name
    search_terms = [f"{ticker} stock"]
    if company_name and company_name != "N/A":
        # Clean company name (remove Inc., Corp., etc.)
        clean_name = re.sub(r'\s+(Inc\.?|Corp\.?|Ltd\.?|LLC|Company|Co\.?)$', '', company_name, flags=re.IGNORECASE)
        search_terms.append(f"{clean_name} stock")

    seen_titles = set()

    for term in search_terms:
        try:
            # Google News RSS URL
            encoded_term = quote(term)
            url = f"https://news.google.com/rss/search?q={encoded_term}&hl=en-US&gl=US&ceid=US:en"

            feed = feedparser.parse(url)

            for entry in feed.entries:
                # Skip duplicates
                title_lower = entry.title.lower()
                if title_lower in seen_titles:
                    continue
                seen_titles.add(title_lower)

                # Parse the date
                published = None
                if hasattr(entry, 'published_parsed') and entry.published_parsed:
                    published = datetime(*entry.published_parsed[:6])

                # Extract source from title (Google News format: "Title - Source")
                title = entry.title
                source = "Unknown"
                if " - " in title:
                    parts = title.rsplit(" - ", 1)
                    if len(parts) == 2:
                        title = parts[0]
                        source = parts[1]

                articles.append({
                    "title": title,
                    "source": source,
                    "published": published,
                    "link": entry.link,
                    "summary": getattr(entry, 'summary', '')
                })

                if len(articles) >= num_articles:
                    break

        except Exception as e:
            print(f"Error fetching news for '{term}': {e}")
            continue

        if len(articles) >= num_articles:
            break

    # Sort by date (newest first)
    articles.sort(key=lambda x: x['published'] or datetime.min, reverse=True)

    return articles[:num_articles]


def format_news_for_analysis(articles: List[dict]) -> str:
    """
    Format news articles into a text summary for LLM analysis.
    """
    if not articles:
        return "No recent news articles found."

    lines = ["Recent News Headlines:\n"]

    for i, article in enumerate(articles, 1):
        date_str = ""
        if article['published']:
            date_str = article['published'].strftime("%Y-%m-%d")

        lines.append(f"{i}. [{date_str}] {article['title']} (Source: {article['source']})")

    return "\n".join(lines)


def get_news_summary(articles: List[dict], max_articles: int = 5) -> str:
    """
    Get a brief summary of the most recent news for display.
    """
    if not articles:
        return "No recent news found."

    summaries = []
    for article in articles[:max_articles]:
        date_str = ""
        if article['published']:
            date_str = article['published'].strftime("%b %d")

        summaries.append(f"- {article['title']} ({article['source']}, {date_str})")

    return "\n".join(summaries)


if __name__ == "__main__":
    # Test the module
    articles = get_stock_news("AAPL", "Apple Inc.")
    print(f"Found {len(articles)} articles:\n")
    for article in articles[:5]:
        print(f"- {article['title']}")
        print(f"  Source: {article['source']}")
        if article['published']:
            print(f"  Date: {article['published'].strftime('%Y-%m-%d')}")
        print()
