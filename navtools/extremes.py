"""Extreme-value analysis of mooring tension (or any response) time series.

Two standard offshore approaches are implemented:

1. Block maxima (seed maxima):  run N simulations (seeds) of a fixed storm duration, take the maximum of
   each, fit a Gumbel distribution, and report the most probable maximum (MPM = Gumbel mode) and
   higher fractiles (e.g. P90) for design.
2. Peaks over threshold (POT):  take independent peaks above a threshold, fit a generalised Pareto
   distribution (GPD), and extrapolate to return levels (e.g. the maximum expected in a 3-hour storm).

Everything here is statistics on numbers you give it. Check the fit visually (probability plots) and
test sensitivity to the threshold / number of seeds before trusting extrapolated values.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats
from scipy.signal import find_peaks


# ------------------------------------------------------------------ synthetic data (for demos/tests)
def synthetic_tension(duration_s=10800.0, dt=0.5, mean=2.0e6, lf_std=1.5e5, wf_std=1.0e5, lf_period=120.0,
                      wf_period=10.0, nonlinear=0.10, seed=0):
    """Narrow-banded low-frequency plus wave-frequency Gaussian process with a mild quadratic term
    (makes peaks non-Gaussian, like real tension). Returns (t, tension). Purely illustrative."""
    rng = np.random.default_rng(seed)
    t = np.arange(0, duration_s, dt)

    def band(std, period, n=80, bw=0.25):
        f = rng.uniform(1 / period * (1 - bw), 1 / period * (1 + bw), n)
        a = rng.rayleigh(1.0, n)
        ph = rng.uniform(0, 2 * np.pi, n)
        x = (a[:, None] * np.cos(2 * np.pi * f[:, None] * t[None, :] + ph[:, None])).sum(0)
        return std * x / x.std()

    lf, wf = band(lf_std, lf_period), band(wf_std, wf_period)
    x = lf + wf
    return t, mean + x + nonlinear * x**2 / (lf_std + wf_std)


def peaks(x, min_separation=1):
    """Indices of local maxima."""
    idx, _ = find_peaks(x, distance=min_separation)
    return idx


def declustered_peaks(t, x, threshold, min_gap_s=60.0):
    """Peaks above `threshold`, keeping only the largest peak within each cluster (peaks closer
    than `min_gap_s` are treated as dependent). Returns peak values."""
    idx = peaks(x)
    idx = idx[x[idx] > threshold]
    if len(idx) == 0:
        return np.array([])
    keep, cluster = [], [idx[0]]
    for i in idx[1:]:
        if t[i] - t[cluster[-1]] < min_gap_s:
            cluster.append(i)
        else:
            keep.append(cluster[np.argmax(x[cluster])])
            cluster = [i]
    keep.append(cluster[np.argmax(x[cluster])])
    return x[np.array(keep)]


# ------------------------------------------------------------------ block maxima + Gumbel
@dataclass
class GumbelFit:
    loc: float
    scale: float
    n: int
    method: str

    def mpm(self):
        """Most probable maximum = mode of the Gumbel distribution."""
        return self.loc

    def fractile(self, p):
        """Value not exceeded with probability p (e.g. 0.9 for P90)."""
        return float(stats.gumbel_r.ppf(p, self.loc, self.scale))

    def cdf(self, x):
        return stats.gumbel_r.cdf(x, self.loc, self.scale)


def fit_gumbel(maxima, method="mle") -> GumbelFit:
    """method: 'mle' (maximum likelihood), 'mom' (method of moments) or 'lmom' (L-moments, robust for few seeds)."""
    m = np.asarray(maxima, float)
    if len(m) < 5:
        raise ValueError("need at least 5 maxima for a meaningful Gumbel fit (20+ recommended)")
    if method == "mle":
        loc, scale = stats.gumbel_r.fit(m)
    elif method == "mom":
        scale = m.std(ddof=1) * np.sqrt(6) / np.pi
        loc = m.mean() - np.euler_gamma * scale
    elif method == "lmom":
        s = np.sort(m)
        n = len(s)
        b0 = s.mean()
        b1 = np.sum((np.arange(n)) / (n - 1) * s) / n
        l2 = 2 * b1 - b0
        scale = l2 / np.log(2)
        loc = b0 - np.euler_gamma * scale
    else:
        raise ValueError(method)
    return GumbelFit(float(loc), float(scale), len(m), method)


def seed_maxima(series_list):
    """Maximum of each simulation. series_list: iterable of 1-D arrays."""
    return np.array([np.max(s) for s in series_list])


def gumbel_probability_plot_data(maxima):
    """x = sorted maxima, y = Gumbel reduced variate -ln(-ln(p)) using Weibull plotting positions.
    A straight line means the Gumbel model fits."""
    m = np.sort(np.asarray(maxima, float))
    p = np.arange(1, len(m) + 1) / (len(m) + 1)
    return m, -np.log(-np.log(p))


# ------------------------------------------------------------------ peaks over threshold + GPD
@dataclass
class GPDFit:
    threshold: float
    shape: float  # xi
    scale: float
    n_exceed: int
    exceed_rate_per_hour: float

    def return_level(self, hours):
        """Level exceeded on average once every `hours` hours."""
        m = self.exceed_rate_per_hour * hours  # expected number of exceedances in the period
        if m <= 1:
            return float(self.threshold)
        if abs(self.shape) < 1e-6:
            return float(self.threshold + self.scale * np.log(m))
        return float(self.threshold + self.scale / self.shape * (m**self.shape - 1))

    def mpm(self, storm_hours=3.0):
        """Most probable maximum in a storm of the given length: the level exceeded about once per storm."""
        return self.return_level(storm_hours)


def fit_gpd(peak_values, threshold, record_hours) -> GPDFit:
    """Fit a generalised Pareto distribution to declustered peaks above `threshold`."""
    ex = np.asarray(peak_values, float)
    ex = ex[ex > threshold] - threshold
    if len(ex) < 30:
        raise ValueError(f"only {len(ex)} exceedances; lower the threshold or use more data (30+ recommended)")
    shape, _, scale = stats.genpareto.fit(ex, floc=0.0)
    return GPDFit(float(threshold), float(shape), float(scale), len(ex), len(ex) / record_hours)


def threshold_stability(t, x, quantiles=(0.90, 0.93, 0.95, 0.97), record_hours=None, storm_hours=3.0, min_gap_s=60.0):
    """Refit the GPD at several thresholds and report the shape and the storm-maximum estimate. If the
    estimates drift a lot, the POT answer is threshold-dependent and should not be trusted blindly."""
    record_hours = record_hours or (t[-1] - t[0]) / 3600.0
    rows = []
    for q in quantiles:
        thr = float(np.quantile(x, q))
        pk = declustered_peaks(t, x, thr, min_gap_s)
        try:
            f = fit_gpd(pk, thr, record_hours)
            rows.append((q, thr, f.n_exceed, f.shape, f.mpm(storm_hours)))
        except ValueError:
            rows.append((q, thr, len(pk), np.nan, np.nan))
    return rows
