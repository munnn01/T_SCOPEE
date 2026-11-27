"""
Bjontegaard Delta Rate (BD-Rate %) and Delta Metric (BD-Metric) Computation.

Implements both standard video/image coding integration methods:
  1. JCTVC-E137 / MPEG-VCM Piecewise Cubic Hermite Interpolating Polynomial (`PCHIP`)
  2. VCEG-M33 Cubic Polynomial (`poly3`, automatically falling back to degree `n-1` when `n < 4`)

Convention:
  - Negative BD-Rate (%) indicates bitrate savings at equivalent vision task performance
    (e.g., `-20.2%` means 20.2% lower bpp than anchor for the same mAP / Top-1 / mIoU / AP).
  - Positive BD-Metric indicates higher task accuracy at equivalent bitrate.
"""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np
from scipy.interpolate import PchipInterpolator


def _prepare_curve(
    rates: Sequence[float],
    metrics: Sequence[float],
    sort_by: str,
    min_points: int = 3,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Validates, sorts, and deduplicates `(rate, metric)` RD operating points.

    Args:
        rates: Positive bitrate values (e.g., bpp).
        metrics: Quality/vision metric values (e.g., mAP, Top-1 %, mIoU, PSNR).
        sort_by: `"metric"` for BD-Rate or `"rate"` for BD-Metric.
        min_points: Minimum number of unique points required (default `3`, matching 3–8 pt curves).

    Returns:
        `(x_sorted, y_sorted)` where for `sort_by=="metric"`, `x=metric`, `y=log10(rate)`,
        and for `sort_by=="rate"`, `x=log10(rate)`, `y=metric`.
    """
    r = np.asarray(rates, dtype=np.float64)
    m = np.asarray(metrics, dtype=np.float64)
    if r.ndim != 1 or m.ndim != 1:
        raise ValueError("rates and metrics must be 1D sequences")
    if len(r) != len(m):
        raise ValueError(f"rates ({len(r)}) and metrics ({len(m)}) lengths must match")
    if len(r) < min_points:
        raise ValueError(f"BD calculation requires at least {min_points} points, got {len(r)}")
    if not (np.isfinite(r).all() and np.isfinite(m).all()):
        raise ValueError("rates and metrics must contain only finite values")
    if np.any(r <= 0.0):
        raise ValueError("rates must be strictly positive")

    log_r = np.log10(r)
    if sort_by == "metric":
        x_raw, y_raw = m, log_r
    elif sort_by == "rate":
        x_raw, y_raw = log_r, m
    else:
        raise ValueError(f"Unsupported sort_by='{sort_by}'")

    order = np.argsort(x_raw, kind="mergesort")
    x_s = x_raw[order]
    y_s = y_raw[order]

    # Collapse exact duplicate x-coordinates by averaging their y values so PCHIP stays well-defined
    uniq_x, inv_idx = np.unique(x_s, return_inverse=True)
    if len(uniq_x) < len(x_s):
        y_avg = np.zeros_like(uniq_x, dtype=np.float64)
        counts = np.zeros_like(uniq_x, dtype=np.float64)
        np.add.at(y_avg, inv_idx, y_s)
        np.add.at(counts, inv_idx, 1.0)
        x_s = uniq_x
        y_s = y_avg / counts

    if len(x_s) < min_points:
        raise ValueError(
            f"BD calculation requires at least {min_points} distinct {sort_by} values, got {len(x_s)}"
        )
    return x_s, y_s


def bd_rate_pchip(
    rate_anchor: Sequence[float],
    metric_anchor: Sequence[float],
    rate_test: Sequence[float],
    metric_test: Sequence[float],
    min_points: int = 3,
) -> float:
    """
    JCTVC-E137 / MPEG-VCM BD-Rate (%) using shape-preserving monotonic `PchipInterpolator`
    integrated analytically over the overlapping metric interval in the log10-rate domain.
    """
    m1, lr1 = _prepare_curve(rate_anchor, metric_anchor, sort_by="metric", min_points=min_points)
    m2, lr2 = _prepare_curve(rate_test, metric_test, sort_by="metric", min_points=min_points)

    lo = float(max(m1[0], m2[0]))
    hi = float(min(m1[-1], m2[-1]))
    if hi <= lo or not (np.isfinite(lo) and np.isfinite(hi)):
        return float("nan")

    p1 = PchipInterpolator(m1, lr1)
    p2 = PchipInterpolator(m2, lr2)
    int1 = float(p1.integrate(lo, hi))
    int2 = float(p2.integrate(lo, hi))
    avg_diff = (int2 - int1) / (hi - lo)
    return float((np.power(10.0, avg_diff) - 1.0) * 100.0)


def bd_rate_poly3(
    rate_anchor: Sequence[float],
    metric_anchor: Sequence[float],
    rate_test: Sequence[float],
    metric_test: Sequence[float],
    min_points: int = 3,
) -> float:
    """
    VCEG-M33 cubic polynomial BD-Rate (%) fitted in log10-rate vs metric space and integrated
    analytically over the overlapping metric interval. Falls back to degree `min(3, len - 1)`
    when a curve has 3 points.
    """
    m1, lr1 = _prepare_curve(rate_anchor, metric_anchor, sort_by="metric", min_points=min_points)
    m2, lr2 = _prepare_curve(rate_test, metric_test, sort_by="metric", min_points=min_points)

    lo = float(max(m1[0], m2[0]))
    hi = float(min(m1[-1], m2[-1]))
    if hi <= lo or not (np.isfinite(lo) and np.isfinite(hi)):
        return float("nan")

    p1 = np.polyfit(m1, lr1, deg=min(3, len(m1) - 1))
    p2 = np.polyfit(m2, lr2, deg=min(3, len(m2) - 1))
    p_int1 = np.polyint(p1)
    p_int2 = np.polyint(p2)
    int1 = float(np.polyval(p_int1, hi) - np.polyval(p_int1, lo))
    int2 = float(np.polyval(p_int2, hi) - np.polyval(p_int2, lo))
    avg_diff = (int2 - int1) / (hi - lo)
    return float((np.power(10.0, avg_diff) - 1.0) * 100.0)


def bd_metric_pchip(
    rate_anchor: Sequence[float],
    metric_anchor: Sequence[float],
    rate_test: Sequence[float],
    metric_test: Sequence[float],
    min_points: int = 3,
) -> float:
    """
    JCTVC-E137 BD-Metric (average metric gain at equal bitrate) using `PchipInterpolator`
    integrated analytically over the overlapping log10-rate interval.
    """
    lr1, m1 = _prepare_curve(rate_anchor, metric_anchor, sort_by="rate", min_points=min_points)
    lr2, m2 = _prepare_curve(rate_test, metric_test, sort_by="rate", min_points=min_points)

    lo = float(max(lr1[0], lr2[0]))
    hi = float(min(lr1[-1], lr2[-1]))
    if hi <= lo or not (np.isfinite(lo) and np.isfinite(hi)):
        return float("nan")

    p1 = PchipInterpolator(lr1, m1)
    p2 = PchipInterpolator(lr2, m2)
    int1 = float(p1.integrate(lo, hi))
    int2 = float(p2.integrate(lo, hi))
    return float((int2 - int1) / (hi - lo))


def bd_metric_poly3(
    rate_anchor: Sequence[float],
    metric_anchor: Sequence[float],
    rate_test: Sequence[float],
    metric_test: Sequence[float],
    min_points: int = 3,
) -> float:
    """
    VCEG-M33 cubic polynomial BD-Metric integrated analytically over the overlapping log10-rate range.
    """
    lr1, m1 = _prepare_curve(rate_anchor, metric_anchor, sort_by="rate", min_points=min_points)
    lr2, m2 = _prepare_curve(rate_test, metric_test, sort_by="rate", min_points=min_points)

    lo = float(max(lr1[0], lr2[0]))
    hi = float(min(lr1[-1], lr2[-1]))
    if hi <= lo or not (np.isfinite(lo) and np.isfinite(hi)):
        return float("nan")

    p1 = np.polyfit(lr1, m1, deg=min(3, len(lr1) - 1))
    p2 = np.polyfit(lr2, m2, deg=min(3, len(lr2) - 1))
    p_int1 = np.polyint(p1)
    p_int2 = np.polyint(p2)
    int1 = float(np.polyval(p_int1, hi) - np.polyval(p_int1, lo))
    int2 = float(np.polyval(p_int2, hi) - np.polyval(p_int2, lo))
    return float((int2 - int1) / (hi - lo))


def compute_rd_summary(
    rate_anchor: Sequence[float],
    metric_anchor: Sequence[float],
    rate_test: Sequence[float],
    metric_test: Sequence[float],
    min_points: int = 3,
) -> Dict[str, float]:
    """Computes both PCHIP and cubic poly3 BD-Rate (%) and BD-Metric in one call."""
    return {
        "bd_rate_pchip_pct": bd_rate_pchip(
            rate_anchor, metric_anchor, rate_test, metric_test, min_points=min_points
        ),
        "bd_rate_poly3_pct": bd_rate_poly3(
            rate_anchor, metric_anchor, rate_test, metric_test, min_points=min_points
        ),
        "bd_metric_pchip": bd_metric_pchip(
            rate_anchor, metric_anchor, rate_test, metric_test, min_points=min_points
        ),
        "bd_metric_poly3": bd_metric_poly3(
            rate_anchor, metric_anchor, rate_test, metric_test, min_points=min_points
        ),
    }
