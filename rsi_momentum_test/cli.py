import argparse

import pandas as pd

from . import data as data_mod
from . import indicator
from . import significance as sig


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Find which values of an RSI+momentum score are significantly buy/sell vs non-significant."
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--symbol", help="Ticker for yfinance download, e.g. EURUSD=X, BTC-USD, AAPL")
    src.add_argument("--csv", help="Path to a local OHLCV CSV (e.g. exported from MetaTrader5)")
    parser.add_argument("--interval", default="15m", help="Bar interval for yfinance (default: 15m)")
    parser.add_argument("--period", default="60d", help="History length for yfinance (default: 60d)")
    parser.add_argument("--horizon", type=int, default=5, help="Forward bars used to measure the return (default: 5)")
    parser.add_argument("--bins", type=int, default=10, help="Number of score bins (default: 10)")
    parser.add_argument("--bin-method", choices=["quantile", "fixed"], default="quantile")
    parser.add_argument("--alpha", type=float, default=0.05, help="Significance level (default: 0.05)")
    args = parser.parse_args()

    if args.symbol:
        df = data_mod.fetch_intraday_yfinance(args.symbol, args.interval, args.period)
    else:
        df = data_mod.load_csv(args.csv)

    score = indicator.compute_score(df)
    dataset = sig.build_dataset(df, score, args.horizon)
    stats_df = sig.bin_stats(dataset, args.bins, args.bin_method)
    thresholds = sig.find_thresholds(stats_df, args.alpha)
    robustness = sig.split_sample_robustness(dataset, args.bins, args.bin_method, args.alpha)

    pd.set_option("display.width", 120)
    print(stats_df.to_string(index=False))
    print()
    print(f"Buy threshold  (score >= x is significantly bullish):  {thresholds['buy_threshold']}")
    print(f"Sell threshold (score <= x is significantly bearish):  {thresholds['sell_threshold']}")
    print(f"Non-significant / neutral zone:                        {thresholds['neutral_zone']}")
    print()
    print("Robustness check (chronological first half vs second half):")
    print(f"  First half  -> buy={robustness['first_half']['buy_threshold']} sell={robustness['first_half']['sell_threshold']}")
    print(f"  Second half -> buy={robustness['second_half']['buy_threshold']} sell={robustness['second_half']['sell_threshold']}")


if __name__ == "__main__":
    main()
