import numpy as np
import pytest

from navtools import hydrostatics as hs
from navtools import mesh

L, B, D, T = 100.0, 20.0, 10.0, 5.0


@pytest.fixture(scope="module")
def barge():
    return mesh.box_barge(L, B, D)


def test_box_barge_upright_exact(barge):
    h = hs.at_draft(*barge, T)
    assert np.isclose(h.volume, L * B * T)
    assert np.isclose(h.kb, T / 2)
    assert np.isclose(h.bm_t, B**2 / (12 * T))
    assert np.isclose(h.bm_l, L**2 / (12 * T))
    assert np.isclose(h.awp, L * B)
    assert np.isclose(h.wetted_area, L * B + 2 * (L + B) * T)
    assert abs(h.lcb) < 1e-9 and abs(h.tcb) < 1e-9
    assert np.isclose(h.displacement_t, L * B * T * 1.025)
    assert np.isclose(h.cb, 1.0)


def test_box_barge_gz_matches_wall_sided_formula(barge):
    h = hs.at_draft(*barge, T)
    kg = 5.0
    sc = hs.stability_curve(*barge, h.volume, kg, heels_deg=[0, 5, 10, 15, 20, 25])
    gm = h.gm_t(kg)
    for deg, gz in zip(sc.heel_deg, sc.gz):
        ph = np.radians(deg)
        wall_sided = np.sin(ph) * (gm + 0.5 * h.bm_t * np.tan(ph) ** 2)
        assert gz == pytest.approx(wall_sided, abs=1e-6)  # valid until deck edge immerses (~26.6 deg here)


def test_gz_is_odd_in_heel(barge):
    h = hs.at_draft(*barge, T)
    sc = hs.stability_curve(*barge, h.volume, 5.0, heels_deg=[-15, 15])
    assert sc.gz[0] == pytest.approx(-sc.gz[1], abs=1e-9)


def test_negative_gm_gives_negative_gz(barge):
    h = hs.at_draft(*barge, T)
    kg = h.km_t + 1.0  # G above M: unstable
    sc = hs.stability_curve(*barge, h.volume, kg, heels_deg=[0, 3])
    assert sc.gm0 < 0 and sc.gz[1] < 0


def test_wigley_hydrostatics_match_analytic():
    Lw, Bw, Tw = 100.0, 10.0, 6.0
    v, f = mesh.parametric_hull(Lw, Bw, Tw, 9.0, nx=80, nz_wet=40)
    h = hs.at_draft(v, f, Tw)
    assert h.volume == pytest.approx(4 / 9 * Lw * Bw * Tw, rel=2e-3)
    assert h.kb == pytest.approx(5 * Tw / 8, rel=2e-3)
    assert h.bm_t == pytest.approx(3 * Bw**2 / (35 * Tw), rel=3e-3)
    assert h.awp == pytest.approx(2 * Lw * Bw / 3, rel=2e-3)
    assert abs(h.lcb) < 0.05  # symmetric fore-aft


def test_draft_for_displacement_round_trip(barge):
    mass = L * B * 4.0 * 1.025
    assert hs.draft_for_displacement(*barge, mass) == pytest.approx(4.0, rel=1e-6)


def test_immersion_errors(barge):
    with pytest.raises(ValueError):
        hs.at_draft(*barge, 0.0)


def test_criteria_report_has_expected_keys(barge):
    h = hs.at_draft(*barge, T)
    sc = hs.stability_curve(*barge, h.volume, 4.0)
    rep = sc.imo_style_check()
    assert len(rep) == 6 and all(isinstance(v[1], (bool, np.bool_)) for v in rep.values())
