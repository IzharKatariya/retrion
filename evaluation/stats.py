from typing import Dict, List, Optional
import numpy as np

def bootstrap_ci(
    values: List[float],
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Compute the mean and percentile bootstrap confidence interval for a metric.
    Handles empty or single-sample lists cleanly without raising.
    """
    clean = [float(v) for v in values if v is not None and not np.isnan(v)]
    n = len(clean)
    if n == 0:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "margin": 0.0, "n": 0}

    arr = np.asarray(clean, dtype=np.float64)
    mean_val = float(np.mean(arr))

    if n == 1:
        val = round(mean_val, 4)
        return {"mean": val, "ci_low": val, "ci_high": val, "margin": 0.0, "n": 1}

    rng = np.random.default_rng(seed)
    samples = rng.choice(arr, size=(n_resamples, n), replace=True)
    means = np.mean(samples, axis=1)

    alpha = 1.0 - confidence
    low = float(np.percentile(means, 100.0 * (alpha / 2.0)))
    high = float(np.percentile(means, 100.0 * (1.0 - alpha / 2.0)))

    return {
        "mean": round(mean_val, 4),
        "ci_low": round(low, 4),
        "ci_high": round(high, 4),
        "margin": round((high - low) / 2.0, 4),
        "n": n,
    }

def paired_bootstrap_delta(
    baseline: List[float],
    candidate: List[float],
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
) -> Optional[Dict[str, object]]:
    """
    Paired bootstrap test on (candidate - baseline) across identical queries.
    Marks `significant=True` when the 95% CI of the delta does not cross 0.
    """
    if len(baseline) != len(candidate) or len(baseline) < 2:
        return None

    diffs = np.asarray(candidate, dtype=np.float64) - np.asarray(baseline, dtype=np.float64)
    rng = np.random.default_rng(seed)
    samples = rng.choice(diffs, size=(n_resamples, len(diffs)), replace=True)
    means = np.mean(samples, axis=1)

    alpha = 1.0 - confidence
    low = float(np.percentile(means, 100.0 * (alpha / 2.0)))
    high = float(np.percentile(means, 100.0 * (1.0 - alpha / 2.0)))
    mean_diff = float(np.mean(diffs))

    return {
        "delta": round(mean_diff, 4),
        "ci_low": round(low, 4),
        "ci_high": round(high, 4),
        "significant": bool(low > 0.0 or high < 0.0),
    }
