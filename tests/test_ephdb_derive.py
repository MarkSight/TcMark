"""Convention for λ, ω_log and ω₂ from an α²F spectrum (trapezoidal rule, meV, divide by k_B for K). Checked by hand."""
import math

import numpy as np
import pytest

from ephdb.derive import KB_MEV_PER_K, moments_from_spectrum


def test_moments_hand_calc_three_point_spectrum():
    # grid ω=[1,2,4] meV, α²F=[0.1,0.2,0.1]
    # λ = 2∫α²F/ω dω: integrand [0.1,0.1,0.025], trapezoid (0.1+0.1)/2·1 + (0.1+0.025)/2·2 = 0.225, λ=0.45
    # ∫α²F lnω/ω dω: integrand [0, 0.1·ln2, 0.025·ln4], trapezoid = (0.1·ln2)/2 + (0.1·ln2+0.025·ln4)/2·2
    #   = 0.05·ln2 + 0.1·ln2 + 0.05·ln2 = 0.2·ln2; ω_log = exp(2/λ·0.2·ln2) = 2^(0.4/0.45)
    # ∫α²F ω dω: integrand [0.1,0.4,0.4], trapezoid 0.25+0.8=1.05; ω₂ = sqrt(2·1.05/0.45) meV
    m = moments_from_spectrum([1.0, 2.0, 4.0], [0.1, 0.2, 0.1])
    assert m.lam == pytest.approx(0.45, rel=1e-12)
    assert m.wlog_meV == pytest.approx(2.0 ** (0.4 / 0.45), rel=1e-12)
    assert m.w2_meV == pytest.approx(math.sqrt(2 * 1.05 / 0.45), rel=1e-12)
    assert m.wlog_K == pytest.approx(2.0 ** (0.4 / 0.45) / 0.08617333262, rel=1e-12)
    assert m.w2_K == pytest.approx(math.sqrt(2 * 1.05 / 0.45) / 0.08617333262, rel=1e-12)


def test_delta_peak_gives_peak_frequency():
    # narrow triangular peak: ω_log and ω₂ should be near the peak at 10 meV (symmetric narrow peak, deviation < 0.5%)
    w = np.linspace(9.5, 10.5, 2001)
    a = np.maximum(0.0, 1.0 - np.abs(w - 10.0) / 0.5)
    m = moments_from_spectrum(w, a)
    assert m.wlog_meV == pytest.approx(10.0, rel=5e-3)
    assert m.w2_meV == pytest.approx(10.0, rel=5e-3)
    # λ = 2∫α²F/ω dω ≈ 2·(area 0.5)/10 = 0.1
    assert m.lam == pytest.approx(0.1, rel=5e-3)


def test_zero_frequency_grid_point_is_dropped():
    # the ω=0 point is excluded (α²F/ω diverges); same result as dropping it
    a = moments_from_spectrum([0.0, 1.0, 2.0, 4.0], [0.0, 0.1, 0.2, 0.1])
    b = moments_from_spectrum([1.0, 2.0, 4.0], [0.1, 0.2, 0.1])
    assert (a.lam, a.wlog_K, a.w2_K) == (b.lam, b.wlog_K, b.w2_K)


def test_negative_spectrum_values_are_not_clipped_silently():
    # negative α²F is a data defect and is exposed as is (λ gets smaller); callers handle it through label_ok
    m = moments_from_spectrum([1.0, 2.0, 4.0], [0.1, -0.2, 0.1])
    assert m.lam < 0.45


def test_nonpositive_lambda_returns_nan_moments():
    m = moments_from_spectrum([1.0, 2.0, 4.0], [0.0, 0.0, 0.0])
    assert m.lam == 0.0
    assert math.isnan(m.wlog_K) and math.isnan(m.w2_K)


def test_kb_constant():
    assert KB_MEV_PER_K == 0.08617333262
