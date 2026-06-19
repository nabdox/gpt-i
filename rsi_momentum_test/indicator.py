import numpy as np
import pandas as pd


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss
    return 100 - 100 / (1 + rs)


def momentum_zscore(close: pd.Series, period: int = 14, zwindow: int = 100) -> pd.Series:
    mom = close.diff(period)
    return (mom - mom.rolling(zwindow).mean()) / mom.rolling(zwindow).std()


def compute_score(
    df: pd.DataFrame,
    rsi_period: int = 14,
    mom_period: int = 14,
    mom_zwindow: int = 100,
    rsi_weight: float = 0.5,
    mom_weight: float = 0.5,
) -> pd.Series:
    """Placeholder RSI+momentum score: replace the body with your own indicator.

    Contract to keep: takes an OHLCV DataFrame (must have a "close" column) and
    returns a real-valued pd.Series aligned to df.index, positive = bullish
    pressure, negative = bearish pressure. Everything downstream (data.py,
    significance.py, cli.py) only depends on this signature.
    """
    r_centered = (rsi(df["close"], rsi_period) - 50) / 50
    m = momentum_zscore(df["close"], mom_period, mom_zwindow)
    return rsi_weight * r_centered + mom_weight * m
