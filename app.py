"""
AI Stock Picker - Streamlit Web Application
Uses Claude AI to analyze stocks for long-term investing.
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import json
import os
from datetime import datetime

from stock_fetcher import get_stock_data, format_large_number, format_percentage, format_ratio, get_price_change
from news_fetcher import get_stock_news, format_news_for_analysis
from analyzer import analyze_stock
from technical_analysis import (
    calculate_all_indicators, calculate_support_resistance,
    calculate_fibonacci_levels, get_signal_summary, get_overall_signal,
    format_indicator_value
)

# Page config
st.set_page_config(
    page_title="AI Stock Picker",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .big-font {
        font-size: 24px !important;
        font-weight: bold;
    }
    .metric-card {
        background-color: #f0f2f6;
        border-radius: 10px;
        padding: 15px;
        margin: 5px 0;
    }
    .rating-high {
        color: #00c853;
        font-size: 48px;
        font-weight: bold;
    }
    .rating-medium {
        color: #ffc107;
        font-size: 48px;
        font-weight: bold;
    }
    .rating-low {
        color: #ff5252;
        font-size: 48px;
        font-weight: bold;
    }
    .bull-case {
        background-color: #e8f5e9;
        padding: 15px;
        border-radius: 10px;
        border-left: 4px solid #4caf50;
    }
    .bear-case {
        background-color: #ffebee;
        padding: 15px;
        border-radius: 10px;
        border-left: 4px solid #f44336;
    }
</style>
""", unsafe_allow_html=True)

# Watchlist file
WATCHLIST_FILE = "watchlist.json"


def load_watchlist():
    """Load watchlist from JSON file."""
    if os.path.exists(WATCHLIST_FILE):
        with open(WATCHLIST_FILE, 'r') as f:
            return json.load(f)
    return []


def save_watchlist(watchlist):
    """Save watchlist to JSON file."""
    with open(WATCHLIST_FILE, 'w') as f:
        json.dump(watchlist, f)


def create_price_chart(history: pd.DataFrame, ticker: str):
    """Create an interactive price chart with Plotly."""
    fig = go.Figure()

    fig.add_trace(go.Candlestick(
        x=history.index,
        open=history['Open'],
        high=history['High'],
        low=history['Low'],
        close=history['Close'],
        name='Price'
    ))

    # Add volume as bar chart on secondary y-axis
    fig.add_trace(go.Bar(
        x=history.index,
        y=history['Volume'],
        name='Volume',
        yaxis='y2',
        opacity=0.3,
        marker_color='gray'
    ))

    fig.update_layout(
        title=f'{ticker} - 1 Year Price History',
        yaxis_title='Price ($)',
        yaxis2=dict(
            title='Volume',
            overlaying='y',
            side='right',
            showgrid=False
        ),
        xaxis_rangeslider_visible=False,
        height=500,
        template='plotly_white'
    )

    return fig


def display_metrics_grid(financials: dict):
    """Display key metrics in a grid layout."""
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "P/E Ratio",
            format_ratio(financials.get('pe_ratio')),
            help="Price to Earnings ratio"
        )
        st.metric(
            "PEG Ratio",
            format_ratio(financials.get('peg_ratio')),
            help="P/E to Growth ratio"
        )

    with col2:
        st.metric(
            "Profit Margin",
            format_percentage(financials.get('profit_margin')),
            help="Net profit margin"
        )
        st.metric(
            "ROE",
            format_percentage(financials.get('roe')),
            help="Return on Equity"
        )

    with col3:
        st.metric(
            "Revenue Growth",
            format_percentage(financials.get('revenue_growth')),
            help="Year over year revenue growth"
        )
        st.metric(
            "Debt/Equity",
            format_ratio(financials.get('debt_to_equity')),
            help="Debt to Equity ratio"
        )

    with col4:
        st.metric(
            "Dividend Yield",
            format_percentage(financials.get('dividend_yield')),
            help="Annual dividend yield"
        )
        st.metric(
            "Free Cash Flow",
            format_large_number(financials.get('free_cash_flow')),
            help="Free cash flow"
        )


def display_analysis(analysis: dict):
    """Display AI analysis results."""
    if not analysis:
        st.error("Analysis not available")
        return

    # Rating with color coding
    rating = analysis.get('investment_rating', 0)
    if rating >= 7:
        rating_class = "rating-high"
    elif rating >= 4:
        rating_class = "rating-medium"
    else:
        rating_class = "rating-low"

    col1, col2 = st.columns([1, 3])
    with col1:
        st.markdown(f'<p class="{rating_class}">{rating}/10</p>', unsafe_allow_html=True)
        st.caption("Investment Rating")
    with col2:
        st.subheader("Summary")
        st.write(analysis.get('summary', 'N/A'))
        st.caption(analysis.get('rating_explanation', ''))

    st.divider()

    # Bull and Bear cases side by side
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 🐂 Bull Case")
        st.markdown('<div class="bull-case">', unsafe_allow_html=True)
        for point in analysis.get('bull_case', []):
            st.markdown(f"• {point}")
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown("### 🐻 Bear Case")
        st.markdown('<div class="bear-case">', unsafe_allow_html=True)
        for point in analysis.get('bear_case', []):
            st.markdown(f"• {point}")
        st.markdown('</div>', unsafe_allow_html=True)

    st.divider()

    # Key Metrics Analysis
    st.subheader("📊 Key Metrics Analysis")
    st.write(analysis.get('key_metrics_analysis', 'N/A'))

    # News Sentiment
    st.subheader("📰 News Sentiment")
    st.write(analysis.get('news_sentiment', 'N/A'))

    # Entry Price Range
    entry = analysis.get('entry_price_range', {})
    if entry:
        st.subheader("💰 Suggested Entry Price Range")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Low", f"${entry.get('low', 'N/A')}")
        with col2:
            st.metric("High", f"${entry.get('high', 'N/A')}")
        with col3:
            st.info(entry.get('explanation', ''))

    # Investment Horizon
    st.subheader("⏱️ Investment Horizon")
    st.write(analysis.get('investment_horizon', 'N/A'))

    # Risks
    st.subheader("⚠️ Key Risks")
    for risk in analysis.get('risks', []):
        st.markdown(f"• {risk}")


def main():
    st.title("📈 AI Stock Picker")
    st.caption("Powered by Claude AI - Long-term Investment Analysis")

    # Sidebar
    with st.sidebar:
        st.header("⚙️ Settings")

        # API Key input
        api_key = st.text_input(
            "Anthropic API Key",
            type="password",
            help="Enter your Anthropic API key. Get one at console.anthropic.com"
        )

        if api_key:
            os.environ["ANTHROPIC_API_KEY"] = api_key

        st.divider()

        # Watchlist
        st.header("📋 Watchlist")
        watchlist = load_watchlist()

        if watchlist:
            for ticker in watchlist:
                col1, col2 = st.columns([3, 1])
                with col1:
                    if st.button(ticker, key=f"watch_{ticker}", use_container_width=True):
                        st.session_state.ticker_input = ticker
                        st.rerun()
                with col2:
                    if st.button("❌", key=f"remove_{ticker}"):
                        watchlist.remove(ticker)
                        save_watchlist(watchlist)
                        st.rerun()
        else:
            st.caption("No stocks in watchlist")

    # Main content
    col1, col2 = st.columns([3, 1])
    with col1:
        ticker = st.text_input(
            "Enter Stock Ticker",
            value=st.session_state.get('ticker_input', ''),
            placeholder="e.g., AAPL, GOOGL, MSFT",
            key="ticker_search"
        ).upper().strip()

    with col2:
        st.write("")  # Spacing
        st.write("")
        analyze_button = st.button("🔍 Analyze", type="primary", use_container_width=True)

    if ticker and analyze_button:
        # Check for API key
        if not os.getenv("ANTHROPIC_API_KEY"):
            st.error("Please enter your Anthropic API key in the sidebar to use AI analysis.")
            st.stop()

        with st.spinner(f"Fetching data for {ticker}..."):
            stock_data = get_stock_data(ticker)

        if not stock_data:
            st.error(f"Could not find stock data for '{ticker}'. Please check the ticker symbol.")
            st.stop()

        financials = stock_data['financials']
        history = stock_data['history']

        # Add to watchlist button
        watchlist = load_watchlist()
        if ticker not in watchlist:
            if st.button(f"➕ Add {ticker} to Watchlist"):
                watchlist.append(ticker)
                save_watchlist(watchlist)
                st.success(f"Added {ticker} to watchlist!")
                st.rerun()

        # Company header
        st.header(f"{financials['name']} ({ticker})")
        st.caption(f"{financials['sector']} | {financials['industry']}")

        # Price info
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric(
                "Current Price",
                f"${financials['current_price']:.2f}",
                delta=f"{get_price_change(history, 30):.1f}% (30d)" if get_price_change(history, 30) else None
            )
        with col2:
            st.metric("Market Cap", format_large_number(financials['market_cap']))
        with col3:
            st.metric("52W High", f"${financials['fifty_two_week_high']:.2f}" if financials['fifty_two_week_high'] else "N/A")
        with col4:
            st.metric("52W Low", f"${financials['fifty_two_week_low']:.2f}" if financials['fifty_two_week_low'] else "N/A")

        # Tabs for different sections
        tab1, tab2, tab3, tab4, tab5 = st.tabs(["📊 AI Analysis", "📈 Charts", "📉 Technical Analysis", "💼 Financials", "📰 News"])

        with tab1:
            with st.spinner("🤖 Claude is analyzing this stock..."):
                # Fetch news
                news = get_stock_news(ticker, financials['name'])
                news_text = format_news_for_analysis(news)

                # Get AI analysis
                analysis = analyze_stock(financials, news_text)

            if analysis:
                display_analysis(analysis)
            else:
                st.error("Failed to generate analysis. Please check your API key and try again.")

        with tab2:
            # Price chart
            if not history.empty:
                fig = create_price_chart(history, ticker)
                st.plotly_chart(fig, use_container_width=True)

                # Price change metrics
                col1, col2, col3 = st.columns(3)
                with col1:
                    change_7d = get_price_change(history, 7)
                    st.metric("7 Day Change", f"{change_7d:.1f}%" if change_7d else "N/A")
                with col2:
                    change_30d = get_price_change(history, 30)
                    st.metric("30 Day Change", f"{change_30d:.1f}%" if change_30d else "N/A")
                with col3:
                    change_ytd = get_price_change(history, len(history))
                    st.metric("1 Year Change", f"{change_ytd:.1f}%" if change_ytd else "N/A")
            else:
                st.warning("No price history available")

        with tab3:
            # Technical Analysis Tab
            if not history.empty:
                # Calculate all indicators
                ta_df = calculate_all_indicators(history)
                signals = get_signal_summary(ta_df)
                overall_signal, signal_type, confidence = get_overall_signal(signals)

                # Overall Signal Summary
                st.subheader("📊 Overall Technical Signal")
                col1, col2, col3 = st.columns([1, 2, 1])
                with col1:
                    signal_color = "#00c853" if signal_type == "bullish" else "#ff5252" if signal_type == "bearish" else "#ffc107"
                    st.markdown(f'<h2 style="color: {signal_color}; text-align: center;">{overall_signal}</h2>', unsafe_allow_html=True)
                with col2:
                    st.progress(min(confidence, 1.0))
                    st.caption(f"Confidence: {confidence:.0%}")
                with col3:
                    bullish_count = sum(1 for _, (_, s) in signals.items() if s == 'bullish')
                    bearish_count = sum(1 for _, (_, s) in signals.items() if s == 'bearish')
                    st.metric("Bullish Signals", bullish_count)
                    st.metric("Bearish Signals", bearish_count)

                st.divider()

                # Individual Signals
                st.subheader("📈 Indicator Signals")
                cols = st.columns(3)
                for i, (name, (desc, sig_type)) in enumerate(signals.items()):
                    with cols[i % 3]:
                        icon = "🟢" if sig_type == "bullish" else "🔴" if sig_type == "bearish" else "🟡"
                        st.markdown(f"**{name}**")
                        st.markdown(f"{icon} {desc}")

                st.divider()

                # Key Indicator Values
                st.subheader("📉 Current Indicator Values")
                latest = ta_df.iloc[-1]

                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("RSI (14)", format_indicator_value(latest.get('RSI')))
                    st.metric("MACD", format_indicator_value(latest.get('MACD')))
                with col2:
                    st.metric("Stochastic %K", format_indicator_value(latest.get('Stoch_K')))
                    st.metric("Stochastic %D", format_indicator_value(latest.get('Stoch_D')))
                with col3:
                    st.metric("ADX", format_indicator_value(latest.get('ADX')))
                    st.metric("ATR", format_indicator_value(latest.get('ATR')))
                with col4:
                    st.metric("BB %B", format_indicator_value(latest.get('BB_Pct')))
                    st.metric("BB Width", format_indicator_value(latest.get('BB_Width')))

                st.divider()

                # Moving Averages
                st.subheader("📊 Moving Averages")
                col1, col2, col3, col4 = st.columns(4)
                current_price = latest['Close']
                with col1:
                    sma20 = latest.get('SMA_20')
                    delta = f"{((current_price - sma20) / sma20 * 100):.1f}%" if pd.notna(sma20) else None
                    st.metric("SMA 20", f"${format_indicator_value(sma20)}", delta=delta)
                with col2:
                    sma50 = latest.get('SMA_50')
                    delta = f"{((current_price - sma50) / sma50 * 100):.1f}%" if pd.notna(sma50) else None
                    st.metric("SMA 50", f"${format_indicator_value(sma50)}", delta=delta)
                with col3:
                    sma200 = latest.get('SMA_200')
                    delta = f"{((current_price - sma200) / sma200 * 100):.1f}%" if pd.notna(sma200) else None
                    st.metric("SMA 200", f"${format_indicator_value(sma200)}", delta=delta)
                with col4:
                    st.metric("Current Price", f"${current_price:.2f}")

                st.divider()

                # Support & Resistance
                st.subheader("🎯 Support & Resistance Levels")
                sr_levels = calculate_support_resistance(history)

                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("**Resistance Levels** 🔺")
                    for i, level in enumerate(sr_levels['resistance']):
                        pct_away = ((level - current_price) / current_price) * 100
                        st.markdown(f"R{i+1}: ${level:.2f} (+{pct_away:.1f}%)")
                    if not sr_levels['resistance']:
                        st.caption("No resistance levels found")
                with col2:
                    st.markdown("**Support Levels** 🔻")
                    for i, level in enumerate(sr_levels['support']):
                        pct_away = ((current_price - level) / current_price) * 100
                        st.markdown(f"S{i+1}: ${level:.2f} (-{pct_away:.1f}%)")
                    if not sr_levels['support']:
                        st.caption("No support levels found")

                st.divider()

                # Fibonacci Levels
                st.subheader("🔢 Fibonacci Retracement (100-day)")
                fib_levels = calculate_fibonacci_levels(history)

                if fib_levels:
                    cols = st.columns(7)
                    level_names = ['High', '23.6%', '38.2%', '50%', '61.8%', '78.6%', 'Low']
                    level_keys = ['high', 'fib_0.236', 'fib_0.382', 'fib_0.5', 'fib_0.618', 'fib_0.786', 'low']

                    for col, name, key in zip(cols, level_names, level_keys):
                        with col:
                            value = fib_levels.get(key)
                            if value:
                                st.metric(name, f"${value:.2f}")

                st.divider()

                # Technical Charts
                st.subheader("📈 Technical Charts")

                chart_type = st.selectbox("Select Chart", ["RSI", "MACD", "Bollinger Bands", "Stochastic", "Volume & OBV"])

                if chart_type == "RSI":
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(x=ta_df.index, y=ta_df['RSI'], name='RSI', line=dict(color='purple')))
                    fig.add_hline(y=70, line_dash="dash", line_color="red", annotation_text="Overbought")
                    fig.add_hline(y=30, line_dash="dash", line_color="green", annotation_text="Oversold")
                    fig.update_layout(title='RSI (14)', yaxis_title='RSI', height=400)
                    st.plotly_chart(fig, use_container_width=True)

                elif chart_type == "MACD":
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(x=ta_df.index, y=ta_df['MACD'], name='MACD', line=dict(color='blue')))
                    fig.add_trace(go.Scatter(x=ta_df.index, y=ta_df['MACD_Signal'], name='Signal', line=dict(color='orange')))
                    colors = ['green' if val >= 0 else 'red' for val in ta_df['MACD_Histogram']]
                    fig.add_trace(go.Bar(x=ta_df.index, y=ta_df['MACD_Histogram'], name='Histogram', marker_color=colors))
                    fig.update_layout(title='MACD', yaxis_title='Value', height=400)
                    st.plotly_chart(fig, use_container_width=True)

                elif chart_type == "Bollinger Bands":
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(x=ta_df.index, y=ta_df['BB_Upper'], name='Upper Band', line=dict(color='gray', dash='dash')))
                    fig.add_trace(go.Scatter(x=ta_df.index, y=ta_df['BB_Middle'], name='Middle Band', line=dict(color='blue')))
                    fig.add_trace(go.Scatter(x=ta_df.index, y=ta_df['BB_Lower'], name='Lower Band', line=dict(color='gray', dash='dash')))
                    fig.add_trace(go.Scatter(x=ta_df.index, y=ta_df['Close'], name='Close', line=dict(color='green')))
                    fig.update_layout(title='Bollinger Bands', yaxis_title='Price', height=400)
                    st.plotly_chart(fig, use_container_width=True)

                elif chart_type == "Stochastic":
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(x=ta_df.index, y=ta_df['Stoch_K'], name='%K', line=dict(color='blue')))
                    fig.add_trace(go.Scatter(x=ta_df.index, y=ta_df['Stoch_D'], name='%D', line=dict(color='orange')))
                    fig.add_hline(y=80, line_dash="dash", line_color="red", annotation_text="Overbought")
                    fig.add_hline(y=20, line_dash="dash", line_color="green", annotation_text="Oversold")
                    fig.update_layout(title='Stochastic Oscillator', yaxis_title='Value', height=400)
                    st.plotly_chart(fig, use_container_width=True)

                elif chart_type == "Volume & OBV":
                    fig = go.Figure()
                    fig.add_trace(go.Bar(x=ta_df.index, y=ta_df['Volume'], name='Volume', marker_color='lightblue'))
                    fig.add_trace(go.Scatter(x=ta_df.index, y=ta_df['OBV'], name='OBV', yaxis='y2', line=dict(color='purple')))
                    fig.update_layout(
                        title='Volume & On-Balance Volume',
                        yaxis_title='Volume',
                        yaxis2=dict(title='OBV', overlaying='y', side='right'),
                        height=400
                    )
                    st.plotly_chart(fig, use_container_width=True)
            else:
                st.warning("No price history available for technical analysis")

        with tab4:
            st.subheader("Key Financial Metrics")
            display_metrics_grid(financials)

            st.divider()

            st.subheader("Company Description")
            st.write(financials.get('description', 'No description available.'))

            if financials.get('website'):
                st.link_button("🌐 Company Website", financials['website'])

        with tab5:
            st.subheader("Recent News")
            news = get_stock_news(ticker, financials['name'])

            if news:
                for article in news:
                    with st.container():
                        st.markdown(f"**{article['title']}**")
                        col1, col2 = st.columns([3, 1])
                        with col1:
                            st.caption(f"Source: {article['source']}")
                        with col2:
                            if article['published']:
                                st.caption(article['published'].strftime("%Y-%m-%d"))
                        st.link_button("Read Article", article['link'], use_container_width=False)
                        st.divider()
            else:
                st.info("No recent news found")

    elif not ticker:
        # Welcome message
        st.info("👆 Enter a stock ticker above to get started!")

        st.markdown("""
        ### How it works:
        1. Enter a stock ticker symbol (e.g., AAPL, GOOGL, MSFT)
        2. Click "Analyze" to fetch data and generate AI insights
        3. Review the analysis including bull/bear cases and investment rating
        4. Add promising stocks to your watchlist for tracking

        ### What you'll get:
        - **AI-Powered Analysis** - Claude analyzes financials and news
        - **Investment Rating** - Score from 1-10 based on long-term potential
        - **Bull & Bear Cases** - Balanced view of pros and cons
        - **Entry Price Range** - Suggested buying range
        - **Risk Assessment** - Key risks to watch
        """)


if __name__ == "__main__":
    main()
