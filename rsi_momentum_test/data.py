import pandas as pd


def fetch_intraday_yfinance(symbol: str, interval: str = "15m", period: str = "60d") -> pd.DataFrame:
    """Free, no-API-key intraday OHLCV via yfinance.

    Notes: yfinance limits 1m bars to the last ~7 days, and 2m/5m/15m/30m/60m/90m
    bars to ~60 days. Works for forex (e.g. "EURUSD=X"), crypto ("BTC-USD") and
    equities ("AAPL"). For deeper intraday history, export from MetaTrader5 and
    use load_csv() instead.
    """
    try:
        import yfinance as yf
    except ImportError as exc:
        raise ImportError("yfinance is required for --symbol downloads: pip install yfinance") from exc

    raw = yf.download(symbol, interval=interval, period=period, progress=False, auto_adjust=False)
    if raw.empty:
        raise ValueError(f"yfinance returned no data for symbol={symbol!r} interval={interval!r} period={period!r}")
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    raw = raw.rename(columns=str.lower)
    raw.index.name = "datetime"
    return raw[["open", "high", "low", "close", "volume"]].dropna()


def load_csv(path: str, datetime_col: str = "time") -> pd.DataFrame:
    """Load OHLCV data from a CSV, e.g. exported from MetaTrader5."""
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    if datetime_col not in df.columns:
        raise ValueError(f"column {datetime_col!r} not found, available columns: {list(df.columns)}")
    df[datetime_col] = pd.to_datetime(df[datetime_col])
    return df.set_index(datetime_col).sort_index()
