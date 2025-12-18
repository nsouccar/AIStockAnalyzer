"""
Technical Analysis module.
Calculates various technical indicators for stock analysis.
"""

import pandas as pd
import numpy as np
from ta.trend import MACD, ADXIndicator, SMAIndicator, EMAIndicator
from ta.momentum import RSIIndicator, StochasticOscillator
from ta.volatility import BollingerBands, AverageTrueRange
from ta.volume import OnBalanceVolumeIndicator, VolumeWeightedAveragePrice
from typing import Dict, List, Tuple, Optional


def calculate_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate all technical indicators and add them to the dataframe.

    Args:
        df: DataFrame with OHLCV data (Open, High, Low, Close, Volume)

    Returns:
        DataFrame with all indicators added
    """
    df = df.copy()

    # Ensure we have the required columns
    if df.empty or 'Close' not in df.columns:
        return df

    close = df['Close']
    high = df['High']
    low = df['Low']
    volume = df['Volume']

    # ==================== TREND INDICATORS ====================

    # Moving Averages
    df['SMA_20'] = SMAIndicator(close, window=20).sma_indicator()
    df['SMA_50'] = SMAIndicator(close, window=50).sma_indicator()
    df['SMA_200'] = SMAIndicator(close, window=200).sma_indicator()
    df['EMA_12'] = EMAIndicator(close, window=12).ema_indicator()
    df['EMA_26'] = EMAIndicator(close, window=26).ema_indicator()

    # MACD
    macd = MACD(close)
    df['MACD'] = macd.macd()
    df['MACD_Signal'] = macd.macd_signal()
    df['MACD_Histogram'] = macd.macd_diff()

    # ADX (Average Directional Index)
    adx = ADXIndicator(high, low, close)
    df['ADX'] = adx.adx()
    df['ADX_Pos'] = adx.adx_pos()
    df['ADX_Neg'] = adx.adx_neg()

    # ==================== MOMENTUM INDICATORS ====================

    # RSI
    df['RSI'] = RSIIndicator(close, window=14).rsi()

    # Stochastic Oscillator
    stoch = StochasticOscillator(high, low, close)
    df['Stoch_K'] = stoch.stoch()
    df['Stoch_D'] = stoch.stoch_signal()

    # ==================== VOLATILITY INDICATORS ====================

    # Bollinger Bands
    bb = BollingerBands(close)
    df['BB_Upper'] = bb.bollinger_hband()
    df['BB_Middle'] = bb.bollinger_mavg()
    df['BB_Lower'] = bb.bollinger_lband()
    df['BB_Width'] = bb.bollinger_wband()
    df['BB_Pct'] = bb.bollinger_pband()

    # ATR (Average True Range)
    df['ATR'] = AverageTrueRange(high, low, close).average_true_range()

    # ==================== VOLUME INDICATORS ====================

    # OBV (On-Balance Volume)
    df['OBV'] = OnBalanceVolumeIndicator(close, volume).on_balance_volume()

    # VWAP (Volume Weighted Average Price)
    try:
        df['VWAP'] = VolumeWeightedAveragePrice(high, low, close, volume).volume_weighted_average_price()
    except:
        df['VWAP'] = np.nan

    return df


def calculate_support_resistance(df: pd.DataFrame, window: int = 20) -> Dict[str, List[float]]:
    """
    Calculate support and resistance levels using pivot points and local min/max.

    Returns dict with 'support' and 'resistance' lists.
    """
    if df.empty or len(df) < window:
        return {'support': [], 'resistance': []}

    close = df['Close'].values
    high = df['High'].values
    low = df['Low'].values

    supports = []
    resistances = []

    # Find local minima and maxima
    for i in range(window, len(df) - window):
        # Local minimum (support)
        if low[i] == min(low[i-window:i+window+1]):
            supports.append(low[i])

        # Local maximum (resistance)
        if high[i] == max(high[i-window:i+window+1]):
            resistances.append(high[i])

    # Cluster nearby levels
    supports = cluster_levels(supports)
    resistances = cluster_levels(resistances)

    # Get top 3 most relevant levels
    current_price = close[-1]

    supports = sorted([s for s in supports if s < current_price], reverse=True)[:3]
    resistances = sorted([r for r in resistances if r > current_price])[:3]

    return {
        'support': supports,
        'resistance': resistances
    }


def cluster_levels(levels: List[float], threshold: float = 0.02) -> List[float]:
    """Cluster nearby price levels together."""
    if not levels:
        return []

    levels = sorted(levels)
    clustered = []
    current_cluster = [levels[0]]

    for level in levels[1:]:
        if (level - current_cluster[-1]) / current_cluster[-1] < threshold:
            current_cluster.append(level)
        else:
            clustered.append(np.mean(current_cluster))
            current_cluster = [level]

    clustered.append(np.mean(current_cluster))
    return clustered


def calculate_fibonacci_levels(df: pd.DataFrame, lookback: int = 100) -> Dict[str, float]:
    """
    Calculate Fibonacci retracement levels based on recent high/low.
    """
    if df.empty or len(df) < lookback:
        return {}

    recent = df.tail(lookback)
    high = recent['High'].max()
    low = recent['Low'].min()
    diff = high - low

    # Fibonacci ratios
    levels = {
        'high': high,
        'fib_0.236': high - 0.236 * diff,
        'fib_0.382': high - 0.382 * diff,
        'fib_0.5': high - 0.5 * diff,
        'fib_0.618': high - 0.618 * diff,
        'fib_0.786': high - 0.786 * diff,
        'low': low
    }

    return levels


def get_signal_summary(df: pd.DataFrame) -> Dict[str, str]:
    """
    Generate trading signals based on technical indicators.
    Returns a summary of bullish/bearish signals.
    """
    if df.empty or len(df) < 2:
        return {}

    latest = df.iloc[-1]
    prev = df.iloc[-2]
    signals = {}

    # RSI Signal
    rsi = latest.get('RSI')
    if pd.notna(rsi):
        if rsi < 30:
            signals['RSI'] = ('Oversold', 'bullish')
        elif rsi > 70:
            signals['RSI'] = ('Overbought', 'bearish')
        else:
            signals['RSI'] = ('Neutral', 'neutral')

    # MACD Signal
    macd = latest.get('MACD')
    macd_signal = latest.get('MACD_Signal')
    prev_macd = prev.get('MACD')
    prev_signal = prev.get('MACD_Signal')

    if pd.notna(macd) and pd.notna(macd_signal):
        if macd > macd_signal and prev_macd <= prev_signal:
            signals['MACD'] = ('Bullish Crossover', 'bullish')
        elif macd < macd_signal and prev_macd >= prev_signal:
            signals['MACD'] = ('Bearish Crossover', 'bearish')
        elif macd > macd_signal:
            signals['MACD'] = ('Bullish', 'bullish')
        else:
            signals['MACD'] = ('Bearish', 'bearish')

    # Moving Average Signal
    close = latest['Close']
    sma_50 = latest.get('SMA_50')
    sma_200 = latest.get('SMA_200')

    if pd.notna(sma_50) and pd.notna(sma_200):
        if sma_50 > sma_200:
            signals['MA_Trend'] = ('Golden Cross (Bullish)', 'bullish')
        else:
            signals['MA_Trend'] = ('Death Cross (Bearish)', 'bearish')

    if pd.notna(sma_50):
        if close > sma_50:
            signals['Price_vs_SMA50'] = ('Above SMA50', 'bullish')
        else:
            signals['Price_vs_SMA50'] = ('Below SMA50', 'bearish')

    # Bollinger Bands Signal
    bb_upper = latest.get('BB_Upper')
    bb_lower = latest.get('BB_Lower')

    if pd.notna(bb_upper) and pd.notna(bb_lower):
        if close >= bb_upper:
            signals['Bollinger'] = ('At Upper Band', 'bearish')
        elif close <= bb_lower:
            signals['Bollinger'] = ('At Lower Band', 'bullish')
        else:
            signals['Bollinger'] = ('Within Bands', 'neutral')

    # Stochastic Signal
    stoch_k = latest.get('Stoch_K')
    stoch_d = latest.get('Stoch_D')

    if pd.notna(stoch_k):
        if stoch_k < 20:
            signals['Stochastic'] = ('Oversold', 'bullish')
        elif stoch_k > 80:
            signals['Stochastic'] = ('Overbought', 'bearish')
        else:
            signals['Stochastic'] = ('Neutral', 'neutral')

    # ADX Trend Strength
    adx = latest.get('ADX')
    adx_pos = latest.get('ADX_Pos')
    adx_neg = latest.get('ADX_Neg')

    if pd.notna(adx):
        if adx > 25:
            if adx_pos > adx_neg:
                signals['ADX'] = (f'Strong Uptrend (ADX: {adx:.1f})', 'bullish')
            else:
                signals['ADX'] = (f'Strong Downtrend (ADX: {adx:.1f})', 'bearish')
        else:
            signals['ADX'] = (f'Weak Trend (ADX: {adx:.1f})', 'neutral')

    # OBV Trend
    obv = df['OBV'].tail(20)
    if len(obv) >= 20 and pd.notna(obv.iloc[-1]):
        obv_trend = obv.iloc[-1] - obv.iloc[0]
        if obv_trend > 0:
            signals['OBV'] = ('Accumulation', 'bullish')
        else:
            signals['OBV'] = ('Distribution', 'bearish')

    return signals


def get_overall_signal(signals: Dict[str, Tuple[str, str]]) -> Tuple[str, str, float]:
    """
    Calculate overall signal based on individual indicators.

    Returns: (signal_text, signal_type, confidence_score)
    """
    if not signals:
        return ('Insufficient Data', 'neutral', 0.0)

    bullish = sum(1 for _, (_, s) in signals.items() if s == 'bullish')
    bearish = sum(1 for _, (_, s) in signals.items() if s == 'bearish')
    total = len(signals)

    score = (bullish - bearish) / total
    confidence = abs(score)

    if score > 0.3:
        return ('Bullish', 'bullish', confidence)
    elif score < -0.3:
        return ('Bearish', 'bearish', confidence)
    else:
        return ('Neutral', 'neutral', confidence)


def format_indicator_value(value, precision: int = 2) -> str:
    """Format indicator value for display."""
    if pd.isna(value):
        return 'N/A'
    if isinstance(value, float):
        return f'{value:.{precision}f}'
    return str(value)


if __name__ == "__main__":
    # Test the module
    import yfinance as yf

    ticker = yf.Ticker("AAPL")
    df = ticker.history(period="1y")

    df = calculate_all_indicators(df)
    signals = get_signal_summary(df)

    print("Latest Indicators:")
    print(f"RSI: {format_indicator_value(df['RSI'].iloc[-1])}")
    print(f"MACD: {format_indicator_value(df['MACD'].iloc[-1])}")
    print(f"ADX: {format_indicator_value(df['ADX'].iloc[-1])}")

    print("\nSignals:")
    for name, (desc, signal_type) in signals.items():
        print(f"{name}: {desc} ({signal_type})")

    overall, signal_type, confidence = get_overall_signal(signals)
    print(f"\nOverall: {overall} (Confidence: {confidence:.0%})")
