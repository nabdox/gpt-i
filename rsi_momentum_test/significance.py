from typing import Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats


def forward_log_return(close: pd.Series, horizon: int) -> pd.Series:
    return np.log(close.shift(-horizon) / close)


def build_dataset(df: pd.DataFrame, score: pd.Series, horizon: int = 5) -> pd.DataFrame:
    fwd = forward_log_return(df["close"], horizon)
    return pd.DataFrame({"score": score, "fwd_return": fwd}).dropna()


def estimate_block_size(x: pd.Series, threshold: float = 0.2, max_lag: int = 300, min_block: int = 5) -> int:
    """Decorrelation length of x: first lag where |autocorr| drops below threshold.

    A rolling-window indicator (RSI/momentum) and overlapping forward returns are
    both serially correlated, so consecutive bars in a bin are not independent
    observations. Plugging that directly into a t-test understates the variance
    and produces false "significant" thresholds on pure noise. The block size
    found here is used to bootstrap in contiguous chunks instead of single bars,
    so the resampled distribution reflects the real, smaller effective sample size.
    """
    for lag in range(1, max_lag + 1):
        if abs(x.autocorr(lag)) < threshold:
            return max(lag, min_block)
    return max_lag


def _block_bootstrap_mean_test(
    x: np.ndarray, block_size: int, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0
) -> Tuple[float, float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(x)
    block_size = max(1, min(block_size, n))
    n_blocks = int(np.ceil(n / block_size))
    max_start = n - block_size
    means = np.empty(n_boot)
    for i in range(n_boot):
        starts = rng.integers(0, max_start + 1, size=n_blocks)
        sample = np.concatenate([x[s : s + block_size] for s in starts])[:n]
        means[i] = sample.mean()
    se = float(means.std(ddof=1))
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    z = x.mean() / se if se > 0 else 0.0
    p_value = float(2 * (1 - stats.norm.cdf(abs(z))))
    return se, float(lo), float(hi), p_value


def _bh_correct(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR correction (needed because we run one test per bin)."""
    n = len(pvals)
    order = np.argsort(pvals)
    ranked = pvals[order] * n / (np.arange(n) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adj = np.empty(n)
    adj[order] = np.clip(ranked, 0, 1)
    return adj


def bin_stats(
    data: pd.DataFrame,
    n_bins: int = 10,
    method: str = "quantile",
    min_n: int = 10,
    block_size: Optional[int] = None,
) -> pd.DataFrame:
    if block_size is None:
        block_size = estimate_block_size(data["score"])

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
        se, lo, hi, p_block = _block_bootstrap_mean_test(x, block_size)
        _, p_u = stats.mannwhitneyu(x, rest, alternative="two-sided")
        rows.append(
            {
                "score_lo": b.left,
                "score_hi": b.right,
                "n": len(x),
                "mean_return": x.mean(),
                "block_boot_p_value": p_block,
                "mannwhitney_p_value": p_u,
                "ci_low": lo,
                "ci_high": hi,
                "block_size": block_size,
            }
        )
    out = pd.DataFrame(rows).sort_values("score_lo").reset_index(drop=True)
    if not out.empty:
        out["p_adj"] = _bh_correct(out["block_boot_p_value"].to_numpy())
    return out


def find_thresholds(stats_df: pd.DataFrame, alpha: float = 0.05) -> dict:
    """Walk outward from the tails: smallest score where the effect is both
    significant (BH-adjusted block-bootstrap test) AND confirmed by the
    non-parametric test.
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
