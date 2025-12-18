"""
Stock analyzer using Claude API.
Generates investment analysis based on financial data and news.
"""

import os
import json
import re
from typing import Optional
from anthropic import Anthropic
from dotenv import load_dotenv

from stock_fetcher import format_large_number, format_percentage, format_ratio

load_dotenv()


def create_analysis_prompt(financials: dict, news_text: str) -> str:
    """Create a structured prompt for Claude to analyze the stock."""

    # Format financial data for the prompt
    metrics_text = f"""
COMPANY OVERVIEW:
- Name: {financials.get('name', 'N/A')}
- Sector: {financials.get('sector', 'N/A')}
- Industry: {financials.get('industry', 'N/A')}
- Employees: {financials.get('employees', 'N/A'):,} if isinstance(financials.get('employees'), int) else 'N/A'

PRICE INFORMATION:
- Current Price: ${financials.get('current_price', 'N/A')}
- 52-Week High: ${financials.get('fifty_two_week_high', 'N/A')}
- 52-Week Low: ${financials.get('fifty_two_week_low', 'N/A')}
- Market Cap: {format_large_number(financials.get('market_cap'))}

VALUATION METRICS:
- P/E Ratio (TTM): {format_ratio(financials.get('pe_ratio'))}
- Forward P/E: {format_ratio(financials.get('forward_pe'))}
- PEG Ratio: {format_ratio(financials.get('peg_ratio'))}
- Price/Book: {format_ratio(financials.get('price_to_book'))}
- Price/Sales: {format_ratio(financials.get('price_to_sales'))}

PROFITABILITY:
- Profit Margin: {format_percentage(financials.get('profit_margin'))}
- Operating Margin: {format_percentage(financials.get('operating_margin'))}
- Gross Margin: {format_percentage(financials.get('gross_margin'))}
- ROE: {format_percentage(financials.get('roe'))}
- ROA: {format_percentage(financials.get('roa'))}

GROWTH:
- Revenue Growth (YoY): {format_percentage(financials.get('revenue_growth'))}
- Earnings Growth (YoY): {format_percentage(financials.get('earnings_growth'))}

FINANCIAL HEALTH:
- Debt/Equity: {format_ratio(financials.get('debt_to_equity'))}
- Current Ratio: {format_ratio(financials.get('current_ratio'))}
- Quick Ratio: {format_ratio(financials.get('quick_ratio'))}

DIVIDENDS:
- Dividend Yield: {format_percentage(financials.get('dividend_yield'))}
- Payout Ratio: {format_percentage(financials.get('payout_ratio'))}

ANALYST CONSENSUS:
- Target Price: ${financials.get('target_price', 'N/A')}
- Upside to Target: {format_percentage(financials.get('target_upside') / 100 if financials.get('target_upside') else None)}
- Analyst Rating: {financials.get('analyst_rating', 'N/A')}
- Number of Analysts: {financials.get('num_analysts', 'N/A')}

REVENUE & CASH FLOW:
- Total Revenue: {format_large_number(financials.get('revenue'))}
- EBITDA: {format_large_number(financials.get('ebitda'))}
- Free Cash Flow: {format_large_number(financials.get('free_cash_flow'))}
- EPS: ${financials.get('eps', 'N/A')}

BUSINESS DESCRIPTION:
{financials.get('description', 'No description available.')}
"""

    prompt = f"""You are an expert stock analyst providing investment analysis for long-term investors.

Analyze the following stock based on the financial data and recent news provided.

{metrics_text}

{news_text}

Please provide your analysis in the following JSON format:
{{
    "summary": "A 2-3 sentence overview of the company and its current situation",
    "investment_rating": <number from 1-10, where 10 is strong buy and 1 is strong sell>,
    "rating_explanation": "Brief explanation of the rating",
    "bull_case": [
        "Point 1 supporting bullish thesis",
        "Point 2 supporting bullish thesis",
        "Point 3 supporting bullish thesis"
    ],
    "bear_case": [
        "Point 1 for bearish concerns",
        "Point 2 for bearish concerns",
        "Point 3 for bearish concerns"
    ],
    "key_metrics_analysis": "Analysis of the most important financial metrics",
    "news_sentiment": "positive/neutral/negative - brief explanation of recent news impact",
    "entry_price_range": {{
        "low": <suggested low entry price>,
        "high": <suggested high entry price>,
        "explanation": "Why this price range makes sense"
    }},
    "investment_horizon": "Suggested holding period and what to watch for",
    "risks": ["Key risk 1", "Key risk 2", "Key risk 3"]
}}

Important:
- Be objective and balanced in your analysis
- Consider both quantitative metrics and qualitative factors
- The rating should reflect risk-adjusted return potential for a long-term investor
- If data is missing (N/A), acknowledge the limitation
- Base entry prices on current price and valuation metrics

Respond ONLY with the JSON object, no additional text."""

    return prompt


def analyze_stock(financials: dict, news_text: str, api_key: Optional[str] = None) -> Optional[dict]:
    """
    Send stock data to Claude for analysis and parse the response.

    Args:
        financials: Financial metrics dictionary from stock_fetcher
        news_text: Formatted news text from news_fetcher
        api_key: Optional API key (uses env var if not provided)

    Returns:
        Parsed analysis dictionary or None if failed
    """
    key = api_key or os.getenv("ANTHROPIC_API_KEY")
    if not key:
        raise ValueError("ANTHROPIC_API_KEY not found. Set it in .env file or pass as argument.")

    client = Anthropic(api_key=key)

    prompt = create_analysis_prompt(financials, news_text)

    try:
        message = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=2000,
            messages=[
                {"role": "user", "content": prompt}
            ]
        )

        response_text = message.content[0].text

        # Try to parse JSON from response
        # Handle potential markdown code blocks
        json_match = re.search(r'```(?:json)?\s*(.*?)\s*```', response_text, re.DOTALL)
        if json_match:
            response_text = json_match.group(1)

        analysis = json.loads(response_text)
        return analysis

    except json.JSONDecodeError as e:
        print(f"Failed to parse Claude response as JSON: {e}")
        print(f"Response was: {response_text[:500]}...")
        return None
    except Exception as e:
        print(f"Error calling Claude API: {e}")
        return None


def format_analysis_for_display(analysis: dict) -> str:
    """Format analysis dictionary into readable text."""
    if not analysis:
        return "Analysis not available."

    output = []

    output.append(f"## Summary\n{analysis.get('summary', 'N/A')}\n")

    rating = analysis.get('investment_rating', 'N/A')
    output.append(f"## Investment Rating: {rating}/10")
    output.append(f"{analysis.get('rating_explanation', '')}\n")

    output.append("## Bull Case")
    for point in analysis.get('bull_case', []):
        output.append(f"- {point}")
    output.append("")

    output.append("## Bear Case")
    for point in analysis.get('bear_case', []):
        output.append(f"- {point}")
    output.append("")

    output.append(f"## Key Metrics Analysis\n{analysis.get('key_metrics_analysis', 'N/A')}\n")

    output.append(f"## News Sentiment\n{analysis.get('news_sentiment', 'N/A')}\n")

    entry = analysis.get('entry_price_range', {})
    if entry:
        output.append(f"## Suggested Entry Price Range")
        output.append(f"${entry.get('low', 'N/A')} - ${entry.get('high', 'N/A')}")
        output.append(f"{entry.get('explanation', '')}\n")

    output.append(f"## Investment Horizon\n{analysis.get('investment_horizon', 'N/A')}\n")

    output.append("## Key Risks")
    for risk in analysis.get('risks', []):
        output.append(f"- {risk}")

    return "\n".join(output)


if __name__ == "__main__":
    # Test the module (requires API key)
    from stock_fetcher import get_stock_data
    from news_fetcher import get_stock_news, format_news_for_analysis

    data = get_stock_data("AAPL")
    if data:
        news = get_stock_news("AAPL", data['financials']['name'])
        news_text = format_news_for_analysis(news)

        print("Analyzing AAPL...")
        analysis = analyze_stock(data['financials'], news_text)

        if analysis:
            print(format_analysis_for_display(analysis))
        else:
            print("Analysis failed")
