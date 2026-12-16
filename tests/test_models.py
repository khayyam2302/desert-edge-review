"""Tests for the numbers quoted in the manuscript. Run: python -m pytest -q"""
import math

import numpy as np
import pytest

from desert_edge import models as m


def test_eq1_eq2_reductions():
    p = 1e-2
    assert p / m.p_kofn_independent(p) == pytest.approx(33.6, abs=0.1)
    assert p / m.p_kofn_beta(p, 0.05) == pytest.approx(13.0, abs=0.1)
    assert p / m.p_kofn_beta(p, 0.2) == pytest.approx(4.6, abs=0.1)


def test_subset_model_reduces_to_eq2():
    for p in (1e-3, 1e-2, 1e-1):
        for b in (0.0, 0.05, 0.2):
            sm = m.SubsetModel({"a": p, "b": p, "c": p}, {("a", "b", "c"): b} if b else {})
            assert sm.fused(m.k_of(2)) == pytest.approx(m.p_kofn_beta(p, b), rel=1e-12)


def test_subset_marginals_exact():
    sm = m.SubsetModel({"g": 0.01, "m": 0.02, "t": 0.005}, {("g", "m"): 0.3, ("g", "m", "t"): 0.1})
    for name, p in sm.marginals.items():
        assert sm.fused(lambda a, n=name: n in a) == pytest.approx(p, rel=1e-12)


def test_subset_model_monte_carlo():
    rng = np.random.default_rng(7)
    sm = m.SubsetModel({"g": 0.02, "m": 0.02, "t": 0.02}, {("g", "m"): 0.2})
    rates = sm.shock_rates()
    n = 2_000_000
    hit = {k: rng.random(n) < r for k, r in rates.items()}
    al = {s: np.zeros(n, bool) for s in "gmt"}
    for subset, h in hit.items():
        for s in subset:
            al[s] |= h
    est = np.mean((al["g"].astype(int) + al["m"] + al["t"]) >= 2)
    exact = sm.fused(m.k_of(2))
    se = math.sqrt(exact * (1 - exact) / n)
    assert abs(est - exact) < 4 * se


@pytest.mark.parametrize("beta", [0.05, 0.2])
def test_beta_estimator(beta):
    rng = np.random.default_rng(3)
    p, n = 1e-2, 5_000_000
    pc = beta * p
    q = (1 - beta) * p / (1 - beta * p)
    common = rng.random(n) < pc
    ind = rng.random((n, 3)) < q
    alarms = ind | common[:, None]
    n1 = alarms.sum(0).mean()
    nk = np.all(alarms, axis=1).sum()
    assert m.beta_estimate(n1, nk) == pytest.approx(beta, rel=0.05)


def test_budget_numbers():
    pipe, per, hwy = m.cases()
    assert m.das_rate() == pytest.approx(100e6)
    assert pipe.raw_Bpd == pytest.approx(8.64e12)
    assert (pipe.messages, per.messages, hwy.messages) == (44, 34, 26)
    assert (pipe.uplink_Bpd, per.uplink_Bpd, hwy.uplink_Bpd) == (2048, 1408, 1172)
    assert hwy.reduction == pytest.approx(2.2e5, rel=0.02)
    assert per.reduction == pytest.approx(1.54e6, rel=0.01)
    assert pipe.reduction == pytest.approx(4.2e9, rel=0.01)
    assert min(c.reduction for c in m.cases()) / 100 > 2e3


def test_downlink_update():
    assert m.model_update_messages(20_000) == 75


def test_energy_and_credits():
    assert m.ModemEnergy().joules_per_message == pytest.approx(12.8)
    assert m.ModemEnergy(t_session_s=25).joules_per_message == pytest.approx(28.0)
    assert m.ModemEnergy().standby_Wh_per_day() == pytest.approx(4.08)
    assert m.credits(64) == 2 and m.credits(32) == 1 and m.credits(340) == 7
    assert [m.credits_per_day(c) for c in m.cases()] == [64, 44, 33]


def test_redundancy():
    u = m.unavailability(50_000, 72)
    assert u * 8760 == pytest.approx(12.6, abs=0.1)
    assert m.redundant_unavailability(u, 0.1) * 8760 * 60 == pytest.approx(76.5, abs=0.5)
    assert m.chain_disconnected_fraction(11, 0.01, False) == pytest.approx(0.058, abs=1e-3)
    assert m.chain_disconnected_fraction(11, 0.01, True) == pytest.approx(0.0114, abs=1e-3)
    assert m.chain_disconnected_fraction(5, 0.0, True) == 0.0


def test_sensitivity_base_matches_text():
    rows = m.sensitivity()
    first = rows[0][3]
    assert round(first[0]) == 164 and round(first[1]) == 140 and round(first[2]) == 51
    for name, vals, out, res in rows:
        assert len(vals) == len(res) == 3


def test_pass3_extensions():
    from desert_edge.models import (events_for_precision, days_for_beta, identifiable,
                                    unequal_example, regime_mixture, retry_stats,
                                    enclosure_profile, seasonal_affordability)
    assert events_for_precision(0.3) == 43
    assert abs(days_for_beta(0.05, 20, 0.3) - 43) < 1e-9
    assert identifiable(0.05, 20 / 86400) > 50
    assert abs(unequal_example(0.2)["vs_best"] - 3.9) < 0.05
    r = regime_mixture()
    assert 1.0 < r["ratio"] < 1.1 and r["storm_share"] > 0.5
    assert abs(retry_stats(0.6)["J_per_msg"] - 16.0) < 1e-9
    assert enclosure_profile("summer", 20.0, 45.0)["charge_blocked_frac"] > 0.85
    s = seasonal_affordability()
    assert s["summer_unshaded_liion"] < 0 < s["winter_unshaded_liion"] < s["summer_shaded_lfp"]
