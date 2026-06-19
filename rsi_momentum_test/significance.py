from typing import Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats


def forward_log_return(close: pd.Series, horizon: int) -> pd.Series:
    return np.log(close.shift(-horizon) / close)


def build_dataset(df: pd.DataFrame, score: pd.Series, horizon: int = 5) -> pd.DataFrame:
    fwd = forward_log_return(df["close"], horizon)
    return pd.DataFrame({"score": score, "fwd_return": fwd}).dropna()


def _bootstrap_ci(x: np.ndarray, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(x)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = x[idx].mean(axis=1)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def _bh_correct(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR correction (needed because we run one test per bin)."""
    n = len(pvals)
    order = np.argsort(pvals)
    ranked = pvals[order] * n / (np.arange(n) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adj = np.empty(n)
    adj[order] = np.clip(ranked, 0, 1)
    return adj


def bin_stats(data: pd.DataFrame, n_bins: int = 10, method: str = "quantile", min_n: int = 10) -> pd.DataFrame:
    if method == "quantile":
        bin_id = pd.qcut(data["score"], n_bins, duplicates="drop")
    else:
        bin_id = pd.cut(data["score"], n_bins)
    data = data.assign(bin=bin_id)

    rows = []
    for b in data["bin"].cat.categories:
        mask = data["bin"] == b
        x = data.loc[mask, "fwd_return"].to_numpy()
        rest = data.loc[~mask, "fwd_return"].to_numpy()
        if len(x) < min_n:
            continue
        _, p_t = stats.ttest_1samp(x, 0.0)
        _, p_u = stats.mannwhitneyu(x, rest, alternative="two-sided")
        lo, hi = _bootstrap_ci(x)
        rows.append(
            {
                "score_lo": b.left,
                "score_hi": b.right,
                "n": len(x),
                "mean_return": x.mean(),
                "t_p_value": p_t,
                "mannwhitney_p_value": p_u,
                "ci_low": lo,
                "ci_high": hi,
            }
        )
    out = pd.DataFrame(rows).sort_values("score_lo").reset_index(drop=True)
    if not out.empty:
        out["p_adj"] = _bh_correct(out["t_p_value"].to_numpy())
    return out


def find_thresholds(stats_df: pd.DataFrame, alpha: float = 0.05) -> dict:
    """Walk outward from the tails: smallest score where the effect is both
    significant (BH-adjusted t-test) AND confirmed by the non-parametric test.
    """
    if stats_df.empty:
        return {"buy_threshold": None, "sell_threshold": None, "neutral_zone": None}

    robust_sig = stats_df[(stats_df["p_adj"] < alpha) & (stats_df["mannwhitney_p_value"] < alpha)]
    buy = robust_sig[robust_sig["mean_return"] > 0]
    sell = robust_sig[robust_sig["mean_return"] < 0]
    buy_threshold = float(buy["score_lo"].min()) if not buy.empty else None
    sell_threshold = float(sell["score_hi"].max()) if not sell.empty else None
    neutral_zone: Optional[Tuple[float, float]] = None
    if buy_threshold is not None and sell_threshold is not None and sell_threshold < buy_threshold:
        neutral_zone = (sell_threshold, buy_threshold)
    return {"buy_threshold": buy_threshold, "sell_threshold": sell_threshold, "neutral_zone": neutral_zone}


def split_sample_robustness(data: pd.DataFrame, n_bins: int = 10, method: str = "quantile", alpha: float = 0.05) -> dict:
    """Re-run the test on the chronological first/second half to check that the
    thresholds aren't an artifact of one period (overfitting check)."""
    mid = len(data) // 2
    first, second = data.iloc[:mid], data.iloc[mid:]
    return {
        "first_half": find_thresholds(bin_stats(first, n_bins, method), alpha),
        "second_half": find_thresholds(bin_stats(second, n_bins, method), alpha),
    }
