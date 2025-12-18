"""
Stock data fetcher using yfinance.
Retrieves price history, financial metrics, and company info.
"""

import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta
from typing import Optional


def get_stock_data(ticker: str) -> Optional[dict]:
    """
    Fetch comprehensive stock data for a given ticker.

    Returns dict with:
    - info: Company information and key metrics
    - history: Price history DataFrame
    - financials: Key financial ratios and metrics
    """
    try:
        stock = yf.Ticker(ticker)
        info = stock.info

        # Check if valid ticker
        if not info or info.get('regularMarketPrice') is None:
            return None

        # Get price history (1 year)
        history = stock.history(period="1y")

        # Extract key metrics
        financials = extract_financials(info)

        return {
            "ticker": ticker.upper(),
            "info": info,
            "history": history,
            "financials": financials
        }
    except Exception as e:
        print(f"Error fetching data for {ticker}: {e}")
        return None


def extract_financials(info: dict) -> dict:
    """Extract key financial metrics from stock info."""

    def safe_get(key, default=None):
        value = info.get(key)
        if value is None or (isinstance(value, float) and pd.isna(value)):
            return default
        return value

    # Calculate some derived metrics
    current_price = safe_get('regularMarketPrice', 0)
    target_price = safe_get('targetMeanPrice')

    upside = None
    if current_price and target_price:
        upside = ((target_price - current_price) / current_price) * 100

    return {
        # Company basics
        "name": safe_get('longName', safe_get('shortName', 'N/A')),
        "sector": safe_get('sector', 'N/A'),
        "industry": safe_get('industry', 'N/A'),
        "description": safe_get('longBusinessSummary', 'No description available.'),
        "employees": safe_get('fullTimeEmployees'),
        "website": safe_get('website'),

        # Price metrics
        "current_price": current_price,
        "currency": safe_get('currency', 'USD'),
        "market_cap": safe_get('marketCap'),
        "fifty_two_week_high": safe_get('fiftyTwoWeekHigh'),
        "fifty_two_week_low": safe_get('fiftyTwoWeekLow'),

        # Valuation ratios
        "pe_ratio": safe_get('trailingPE'),
        "forward_pe": safe_get('forwardPE'),
        "peg_ratio": safe_get('pegRatio'),
        "price_to_book": safe_get('priceToBook'),
        "price_to_sales": safe_get('priceToSalesTrailing12Months'),

        # Profitability
        "profit_margin": safe_get('profitMargins'),
        "operating_margin": safe_get('operatingMargins'),
        "gross_margin": safe_get('grossMargins'),
        "roe": safe_get('returnOnEquity'),
        "roa": safe_get('returnOnAssets'),

        # Growth
        "revenue_growth": safe_get('revenueGrowth'),
        "earnings_growth": safe_get('earningsGrowth'),

        # Dividends
        "dividend_yield": safe_get('dividendYield'),
        "payout_ratio": safe_get('payoutRatio'),

        # Financial health
        "debt_to_equity": safe_get('debtToEquity'),
        "current_ratio": safe_get('currentRatio'),
        "quick_ratio": safe_get('quickRatio'),

        # Analyst info
        "target_price": target_price,
        "target_upside": upside,
        "analyst_rating": safe_get('recommendationKey'),
        "num_analysts": safe_get('numberOfAnalystOpinions'),

        # Revenue & Earnings
        "revenue": safe_get('totalRevenue'),
        "ebitda": safe_get('ebitda'),
        "free_cash_flow": safe_get('freeCashflow'),
        "eps": safe_get('trailingEps'),
    }


def format_large_number(num: Optional[float]) -> str:
    """Format large numbers for display (e.g., 1.5B, 250M)."""
    if num is None:
        return "N/A"

    if abs(num) >= 1e12:
        return f"${num/1e12:.2f}T"
    elif abs(num) >= 1e9:
        return f"${num/1e9:.2f}B"
    elif abs(num) >= 1e6:
        return f"${num/1e6:.2f}M"
    elif abs(num) >= 1e3:
        return f"${num/1e3:.2f}K"
    else:
        return f"${num:.2f}"


def format_percentage(num: Optional[float]) -> str:
    """Format decimal as percentage."""
    if num is None:
        return "N/A"
    return f"{num * 100:.2f}%"


def format_ratio(num: Optional[float]) -> str:
    """Format ratio for display."""
    if num is None:
        return "N/A"
    return f"{num:.2f}"


def get_price_change(history: pd.DataFrame, days: int = 30) -> Optional[float]:
    """Calculate price change over specified number of days."""
    if history.empty or len(history) < 2:
        return None

    try:
        current = history['Close'].iloc[-1]
        if len(history) >= days:
            past = history['Close'].iloc[-days]
        else:
            past = history['Close'].iloc[0]

        return ((current - past) / past) * 100
    except:
        return None


if __name__ == "__main__":
    # Test the module
    data = get_stock_data("AAPL")
    if data:
        print(f"Company: {data['financials']['name']}")
        print(f"Price: ${data['financials']['current_price']}")
        print(f"P/E Ratio: {format_ratio(data['financials']['pe_ratio'])}")
        print(f"Market Cap: {format_large_number(data['financials']['market_cap'])}")
    else:
        print("Failed to fetch data")
