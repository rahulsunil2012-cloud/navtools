import numpy as np
import pytest
from scipy import stats

from navtools import extremes as ex


def test_gumbel_fit_recovers_parameters():
    m = stats.gumbel_r.rvs(3.0e6, 1.5e5, size=600, random_state=np.random.default_rng(0))
    for method in ("mle", "mom", "lmom"):
        f = ex.fit_gumbel(m, method)
        assert f.loc == pytest.approx(3.0e6, rel=0.01)
        assert f.scale == pytest.approx(1.5e5, rel=0.08)
        assert f.mpm() == f.loc
        assert f.fractile(0.9) == pytest.approx(stats.gumbel_r.ppf(0.9, 3.0e6, 1.5e5), rel=0.01)


def test_gumbel_needs_enough_data():
    with pytest.raises(ValueError):
        ex.fit_gumbel([1, 2, 3])


def test_probability_plot_is_linear_for_gumbel_data():
    m = stats.gumbel_r.rvs(10, 2, size=400, random_state=np.random.default_rng(1))
    x, y = ex.gumbel_probability_plot_data(m)
    assert np.corrcoef(x, y)[0, 1] > 0.995


def test_gpd_recovers_shape_and_return_level():
    rng = np.random.default_rng(2)
    thr, xi, sc = 1.0, 0.1, 0.5
    pk = thr + stats.genpareto.rvs(xi, scale=sc, size=1500, random_state=rng)
    g = ex.fit_gpd(pk, thr, record_hours=300.0)  # 5 exceedances per hour
    assert g.shape == pytest.approx(xi, abs=0.07)
    true_rl = thr + sc / xi * ((5 * 3) ** xi - 1)
    assert g.return_level(3.0) == pytest.approx(true_rl, rel=0.03)
    assert g.return_level(0.1) == thr  # fewer than one exceedance expected


def test_gpd_requires_enough_exceedances():
    with pytest.raises(ValueError):
        ex.fit_gpd(np.linspace(2, 3, 10), 1.0, 1.0)


def test_declustering_keeps_largest_in_cluster():
    t = np.arange(0, 400.0)
    x = np.zeros_like(t)
    x[[10, 30]] = [5.0, 7.0]  # same cluster (20 s apart) -> keep 7
    x[[9, 11, 29, 31]] = 1.0
    x[[200]] = 6.0  # separate cluster
    x[[199, 201]] = 1.0
    pk = ex.declustered_peaks(t, x, threshold=2.0, min_gap_s=60.0)
    assert sorted(pk) == [6.0, 7.0]


def test_synthetic_series_is_reproducible_and_centred():
    t1, a = ex.synthetic_tension(duration_s=3600, seed=5)
    _, b = ex.synthetic_tension(duration_s=3600, seed=5)
    _, c = ex.synthetic_tension(duration_s=3600, seed=6)
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    assert a.mean() == pytest.approx(2.0e6, rel=0.05)


def test_seed_maxima_and_pot_roughly_agree():
    ser = [ex.synthetic_tension(seed=s)[1] for s in range(25)]
    gum = ex.fit_gumbel(ex.seed_maxima(ser))
    t, x = ex.synthetic_tension(duration_s=24 * 3600, dt=1.0, seed=123)
    thr = float(np.quantile(x, 0.95))
    pk = ex.declustered_peaks(t, x, thr)
    pot = ex.fit_gpd(pk, thr, record_hours=24.0)
    assert pot.mpm(3.0) == pytest.approx(gum.mpm(), rel=0.05)
