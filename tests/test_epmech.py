import numpy as np
import pandas as pd
import pytest

from epmech import eliashberg as E
from epmech import moments as M


def spec(w0=20.0, lam=1.0, s=1.0, n=400, wmax=60.0):
    w = np.linspace(0.15, wmax, n)
    a = np.exp(-0.5 * ((w - w0) / s) ** 2)
    return w, a * lam / M.moments(w, a)["lam"]


def test_moment_identity():
    w, a = spec()
    m = M.moments(w, a)
    assert m["W"] == pytest.approx(m["lam"] * m["w2"] ** 2) and m["wlog"] < m["w2"]


def test_strong_coupling_limit():
    w, a = spec(lam=200.0)
    m = M.moments(w, a)
    assert E.Solver(w, a, 0.0).tc() == pytest.approx(M.ceiling(m["W"]), rel=0.02)


def test_agrees_with_allen_dynes_at_moderate_coupling_and_is_converged(monkeypatch):
    for lam in (0.6, 1.0, 1.8):
        w, a = spec(lam=lam)
        m = M.moments(w, a)
        t = E.Solver(w, a, 0.10).tc()
        assert t == pytest.approx(float(M.allen_dynes(m["lam"], m["wlog"], m["w2"], 0.10)), rel=0.12)
        monkeypatch.setattr(E, "CUT", 16.0)
        assert E.Solver(w, a, 0.10).tc() == pytest.approx(t, rel=0.01)
        monkeypatch.setattr(E, "CUT", 8.0)


def test_functional_derivative_matches_finite_difference():
    w, a = spec(lam=1.0, s=6.0)
    s = E.Solver(w, a, 0.10)
    T = s.tc()
    R = s.derivative(T)
    assert (R[a > 1e-3 * a.max()] > 0).all()
    for c in (10.0, 20.0, 30.0):
        d = 1e-4 * np.exp(-0.5 * ((w - c) / 1.5) ** 2)
        s2 = E.Solver(w, a + d, 0.10)
        s2.wph = s.wph
        s1 = E.Solver(w, a - d, 0.10)
        s1.wph = s.wph
        assert (s2.tc(tol=1e-10) - s1.tc(tol=1e-10)) / 2 == pytest.approx(np.trapezoid(R * d, w), rel=0.03)


def test_isotope_coefficients():
    w, a = spec(lam=1.0)
    T = E.Solver(w, a, 0.0).tc()
    R = E.Solver(w, a, 0.0).derivative(T)
    assert E.isotope(w, a, R, T)[0] == pytest.approx(0.5, abs=0.01)  # equals 1/2 without Coulomb interaction
    s = E.Solver(w, a, 0.10)
    T = s.tc()
    tot = E.isotope(w, a, s.derivative(T), T)[0]
    assert 0.3 < tot < 0.5
    assert E.isotope(w, np.array([0.3 * a, 0.7 * a]), s.derivative(T), T).sum() == pytest.approx(tot)


def test_partition_sums_to_the_total():
    w, a = spec(s=8.0)
    wp = np.linspace(0, 60, 300)
    Fk = np.array([np.exp(-0.5 * ((wp - 12) / 5) ** 2), np.exp(-0.5 * ((wp - 30) / 5) ** 2)])
    p = M.partition(w, a, wp, Fk)
    assert np.allclose(p.sum(0), a) and (p >= 0).all()


def test_operator_equals_the_dense_matrix():
    w, a = spec(lam=1.0, s=6.0)
    s = E.Solver(w, a, 0.10)
    N, mu = 60, 0.13
    lam = s._kernel(10.0, N) @ (s.a * s.q)
    L, D = s._op(lam, N, mu)
    i = np.arange(N)
    dense = lam[np.abs(i[:, None] - i)] + lam[i[:, None] + i + 1] - 2 * mu
    assert np.allclose(np.array([L(x) for x in np.eye(N)]).T, dense)
    assert np.allclose(D, [2 * m + 1 + lam[0] + 2 * lam[1:m + 1].sum() for m in i])


def test_on_site_force_constant_of_an_einstein_crystal():
    from epmech.atomic import EV_A2, force_constants
    w = np.linspace(0.6, 40, 4000)
    F = np.exp(-0.5 * ((w - 20) / 0.1) ** 2)
    Phi, J = force_constants(w, F[None], np.array([90.0]))
    assert Phi[0] == pytest.approx(90 * 400 * EV_A2, rel=1e-3) and Phi[0] * J[0] == pytest.approx(1, rel=1e-3)


def test_canonical_hopping_is_rotationally_consistent_and_gives_the_bond_integrals():
    from epmech.dband import CANON, hop
    assert np.allclose(np.sort(np.linalg.eigvalsh(hop(np.array([0, 0, 1.0])))), np.sort([CANON[0], CANON[1], CANON[1], CANON[2], CANON[2]]))
    n = np.array([1.0, 2.0, -0.5])
    assert np.allclose(np.sort(np.linalg.eigvalsh(hop(n / np.linalg.norm(n)))), np.sort([CANON[0], CANON[1], CANON[1], CANON[2], CANON[2]]))


def test_displacement_matrix_elements_match_an_explicit_pair_sum():
    from epmech import dband as b
    Rs, _ = b.neighbours("fcc")
    B = np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]]) / np.sqrt(2)
    x = (np.arange(4) + 0.5) / 4 - 0.5
    k = np.stack(np.meshgrid(x, x, x, indexing="ij"), -1).reshape(-1, 3) @ (2 * np.pi * np.linalg.inv(B).T)
    ph = np.exp(1j * k @ np.array(Rs).T)
    G = np.einsum("kr,rxab->kxab", ph, np.array([b.deriv(R, 2.7)[0] for R in Rs]))
    d = G[None] - G[:, None]
    pair = (abs(d) ** 2).sum() / len(k) ** 2  # the sum over all bands equals the sum over matrix elements
    o = b.solve("fcc", nk=4, q=2.7)
    dE = (o["E"][1] - o["E"][0]) * o["Wd"]
    assert o["X"].sum() * dE**2 == pytest.approx(pair, rel=0.02)


def _write_blocks(p, head, q, D):
    n = len(D) // 3
    t = head + ["     Dynamical  Matrix in cartesian axes", "", "     q = ( %.9f %.9f %.9f )" % q, ""]
    for a in range(n):
        for b in range(n):
            t.append(f"    {a + 1}    {b + 1}")
            t += [" ".join(f"{D[3 * a + i, 3 * b + j].real:.12f} {D[3 * a + i, 3 * b + j].imag:.12f}" for j in range(3)) for i in range(3)]
    p.write_text("\n".join(t + [""]))


def test_exact_atomic_sum_rule_from_the_cartesian_coupling_matrix(tmp_path):
    """W=Σ_κ η_κ/M_κ holds exactly by completeness of the eigenvectors; when electrons couple to one kind of atom only, the exact decomposition assigns all coupling to it and the approximate one does not."""
    from epmech import partcheck as P
    g = np.random.default_rng(1)
    B = g.normal(size=(6, 6)) + 1j * g.normal(size=(6, 6))
    D = (B @ B.conj().T + 3 * np.eye(6)) * 0.02
    a = g.normal(size=(3, 3)) + 1j * g.normal(size=(3, 3))
    G = np.zeros((6, 6), complex)
    G[:3, :3] = a @ a.conj().T  # couples to the first kind of atom only
    (tmp_path / "elph_dir").mkdir()
    (tmp_path / "ph.dyn0").write_text(" 1 1 1\n 1\n 0.1 0.2 0.3\n")
    head = ["Dynamical matrix file", "x", "  2    2   0   5.0", "           1  'Zr '    83000.0", "           2  'Sn '    108000.0", "    1    1  0.0 0.0 0.0", "    2    2  0.5 0.5 0.5"]
    _write_blocks(tmp_path / "ph.dyn1", head, (0.1, 0.2, 0.3), D)
    _write_blocks(tmp_path / "elph_dir/a2Fq2r.54.1", ["0 0 0", "1"], (0.1, 0.2, 0.3), G)
    r = P.check(tmp_path)
    assert r["sum_rule"] == pytest.approx(1, abs=1e-3) and r["missing_q"] == 0
    (tmp_path / "elph_dir/a2Fq2r.54.1").rename(tmp_path / "a2Fq2r.54.1")  # the flat directory of a data package gives the same result
    assert P.check(tmp_path) == r
    assert r["W_exact"] == [1.0, 0.0] and r["W_approx"][1] > 0.05


def test_convergence_options_select_wave_vectors_and_broadening(tmp_path):
    """Convergence options: --q counts only the selected q points, --isig reads the matrices of that broadening; each of the two q points couples to one kind of atom."""
    from epmech import partcheck as P
    D = np.diag(np.repeat([83000.0, 108000.0], 3) * np.array([1e-6, 2e-6, 3e-6, 4e-6, 5e-6, 6e-6])).astype(complex)
    (tmp_path / "elph_dir").mkdir()
    (tmp_path / "ph.dyn0").write_text(" 1 1 2\n 2\n 0.1 0.2 0.3\n 0.4 0.2 0.3\n")
    head = ["Dynamical matrix file", "x", "  2    2   0   5.0", "           1  'Zr '    83000.0", "           2  'Sn '    108000.0", "    1    1  0.0 0.0 0.0", "    2    2  0.5 0.5 0.5"]
    for i, q in ((1, (0.1, 0.2, 0.3)), (2, (0.4, 0.2, 0.3))):
        _write_blocks(tmp_path / f"ph.dyn{i}", head, q, D)
        for s, f in ((4, 1.0), (5, 3.0)):
            G = np.zeros((6, 6), complex)
            G[3 * i - 3, 3 * i - 3] = f
            _write_blocks(tmp_path / f"elph_dir/a2Fq2r.{50 + s}.{i}", ["0 0 0", "1"], q, G)
    a, b, c = P.check(tmp_path, qs=[1]), P.check(tmp_path, qs=[2]), P.check(tmp_path)
    assert a["W_exact"] == [1.0, 0.0] and b["W_exact"] == [0.0, 1.0] and (a["nq"], c["nq"]) == (1, 2)
    assert c["W_sum"] == pytest.approx(a["W_sum"] + b["W_sum"]) and P.check(tmp_path, isig=5)["W_sum"] == pytest.approx(3 * c["W_sum"])


def test_exact_and_estimated_shares_use_the_same_modes_when_branches_are_imaginary(tmp_path):
    """With imaginary branches both the exact and the estimated values count real-frequency modes only; when each branch involves one kind of atom the two must agree exactly, and the sum-rule gap is reported as it is."""
    from epmech import partcheck as P
    M = np.repeat([83000.0, 108000.0], 3)
    D = np.diag(M * np.array([1e-6, 2e-6, 3e-6, 4e-6, 5e-6, -4e-6])).astype(complex)  # each branch moves one kind of atom only; the last branch is imaginary
    G = np.diag([1.0, 1, 1, 1, 1, 5]).astype(complex)
    (tmp_path / "elph_dir").mkdir()
    (tmp_path / "ph.dyn0").write_text(" 1 1 1\n 1\n 0.1 0.2 0.3\n")
    head = ["Dynamical matrix file", "x", "  2    2   0   5.0", "           1  'Zr '    83000.0", "           2  'Sn '    108000.0", "    1    1  0.0 0.0 0.0", "    2    2  0.5 0.5 0.5"]
    _write_blocks(tmp_path / "ph.dyn1", head, (0.1, 0.2, 0.3), D)
    _write_blocks(tmp_path / "elph_dir/a2Fq2r.54.1", ["0 0 0", "1"], (0.1, 0.2, 0.3), G)
    r = P.check(tmp_path, broad=0.3)
    assert r["imaginary"] == 1 and r["sum_rule"] < 0.7
    assert r["eta_exact"] == [0.6, 0.4] and r["eta_approx"] == pytest.approx([0.6, 0.4], abs=5e-3)
    assert r["eta_total_ratio"] == pytest.approx(1, abs=5e-3)


def test_inversion_of_the_sum_rule_recovers_elemental_values():
    from epmech.robust import invert
    g = np.random.default_rng(0)
    x = g.dirichlet(np.ones(5), 400)
    M, eta = np.array([10.0, 50, 90, 180, 200]), np.array([2.0, 5, 1, 7, 3])
    y = np.log((x / M) @ eta)
    assert invert(x / M, y, a=1e-3) == pytest.approx(eta, rel=1e-3)


def test_overlap_is_zero_for_separated_and_one_for_mixed_spectra():
    from epmech.moments import overlap
    w = np.linspace(1, 10, 901)
    sep = np.array([np.where(w < 5, w, 0), np.where(w >= 5, w, 0)])
    o, lo, hi = overlap(w, sep, np.array([False, True]))
    assert o == 0 and lo == hi == pytest.approx(5 / 9, abs=2e-3)
    assert overlap(w, np.array([w, w]), np.array([False, True])) == pytest.approx((1, 0, 1))


def test_breakpoint_uses_one_intercept_per_family():
    """When family means correlate with λ, demeaning only the dependent variable is biased; one intercept per family must recover the breakpoint and both slopes exactly."""
    from epmech.robust import breakpoint_fit
    g = np.random.default_rng(0)
    f = np.repeat([0, 1, 2], 400)
    x = g.uniform(-2.3, 1, 1200) + 0.4 * f
    y = 1.5 * f + 0.9 * x - 0.7 * np.maximum(x - np.log(0.8), 0)
    b, s1, s2 = breakpoint_fit(x, y, f, np.log(np.arange(0.3, 1.725, 0.05)))
    assert np.exp(b) == pytest.approx(0.8) and (s1, s2) == pytest.approx((0.9, 0.2))


def test_share_bounds_contain_the_estimate():
    from epmech.sensitivity import bounds
    g = np.random.default_rng(0)
    for _ in range(50):
        est, lo, hi = bounds(g.random(200), g.random(200))
        assert lo <= est <= hi
    assert bounds(np.ones(4), np.array([0, 0, 1.0, 1])) == (0.5, 0.5, 0.5)  # the three coincide when the frequencies are separated


def test_debye_replacement_keeps_the_upper_spectrum_and_a_quadratic_onset():
    from epmech.sensitivity import debye
    w = np.linspace(0.5, 10, 96)
    F = 1 + np.sin(w)
    G = debye(w, F, 3.0)
    assert np.array_equal(G[w >= 3], F[w >= 3])
    assert G[w < 3] / w[w < 3] ** 2 == pytest.approx(np.interp(3, w, F) / 9)


def test_stratified_exponents_are_recovered_and_strata_with_one_compound_do_not_count():
    import pandas as pd
    from epmech.sensitivity import fixed
    g = np.random.default_rng(0)
    s = np.repeat(np.arange(30), 20)
    S = np.exp(0.3 * g.normal(size=600) + 0.1 * s)  # stratum means correlate with S, so the exponents are biased without controlling for strata
    v = pd.DataFrame({"S": S, "eta": S**2 * np.exp(-0.3 * s), "Phi": S, "lam": S**0.7 * np.exp(-0.3 * s), "lu": S * np.exp(-0.3 * s), "sys": s.astype(str)})
    v.loc[600] = [5.0, 1.0, 1.0, 1.0, 1.0, "x"]
    o = fixed(v, pd.Series([*s.astype(str), "single"]), B=20)
    assert [o[k][0] for k in ("eta", "Phi", "lam", "comp")] == pytest.approx([2, 1, 0.7, 0.65])
    assert o["n_eff"] == 600 and o["strata"] == 31


# ---- controls for confounding factors ----

def test_shells_separate_stacking():
    """Coordination classes: bcc, fcc, hcp and CsCl-type compounds; fcc and hcp are told apart by the inversion symmetry of the neighbors."""
    from pymatgen.core import Lattice, Structure
    from epmech.atomic import shells
    a = 3.0
    st = {"bcc": Structure(Lattice.cubic(a), ["Nb"] * 2, [[0, 0, 0], [0.5] * 3]), "b2": Structure(Lattice.cubic(a), ["Ti", "Fe"], [[0, 0, 0], [0.5] * 3]),
          "fcc": Structure(Lattice.cubic(4.0), ["Pt"] * 4, [[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]]),
          "hcp": Structure(Lattice.hexagonal(2.9, 2.9 * np.sqrt(8 / 3)), ["Ti"] * 2, [[1 / 3, 2 / 3, 0.25], [2 / 3, 1 / 3, 0.75]])}
    r = {k: shells(v) for k, v in st.items()}
    assert r["bcc"][:2] == ("bcc", None) and r["b2"][:2] == ("bcc", None)
    assert r["fcc"][:2] == ("cp", "fcc") and r["hcp"][:2] == ("cp", "hcp")
    assert abs(r["fcc"][3] - 4 / np.sqrt(2)) < 1e-6 and abs(r["bcc"][3] - a * np.sqrt(3) / 2) < 1e-6


def test_exponents_recover_scale_when_band_shape_confounds():
    """Synthetic data: the true exponent is 1 and the group difference lowers both S and η; without control the exponent is inflated, and it is recovered by including or restricting the group difference."""
    import pandas as pd
    from epmech.controls import exponents
    g = np.random.default_rng(0)
    n = 1200
    vg = g.choice([0.0, 1.0, 6.0], n)
    lS = -0.05 * vg + g.normal(0, 0.05, n)
    f = np.exp(-0.08 * vg + g.normal(0, 0.05, n))
    S = np.exp(lS)
    v = pd.DataFrame({"S": S, "eta": S * f, "Phi": S * 3, "Pg": S * 3, "lam": f / 3, "MW": S * f, "vg": vg, "stratum": "a", "sys": [str(i) for i in range(n)]})
    raw, ctl, near = exponents(v, B=40), exponents(v, Z=["vg"], B=40), exponents(v[v.vg <= 1].reset_index(drop=True), Z=["vg"], B=40)
    assert raw["eta"][0] > 1.8 and raw["lam"][0] > 0.8
    assert abs(ctl["eta"][0] - 1) < 0.15 and abs(ctl["lam"][0]) < 0.15 and abs(near["lam"][0]) < 0.25


def test_bands_reduce_to_element():
    """For an element at its own volume, the bond scale converted to the actual bond length equals the elemental value; under compression it grows as d^-(q+2)."""
    import pandas as pd
    from epmech.controls import FCC_NN, bands
    dw = pd.DataFrame({"Wd": [8.0], "d": [2.9], "q": [4.0]}, index=["Nb"])
    dw["S"] = dw.Wd / dw.d**2
    v = (2.9 / FCC_NN) ** 3
    assert abs(bands({"Nb": 1.0}, dw, FCC_NN * v ** (1 / 3)) - dw.S["Nb"]) < 1e-9
    assert abs(bands({"Nb": 1.0}, dw, 2.9 * 0.95) / dw.S["Nb"] - 0.95**-6) < 1e-9


def test_breakpoint_skips_undetermined_slope():
    """No singular solution when there are no data above the breakpoint."""
    from epmech.robust import breakpoint_fit
    x = np.linspace(-1, 0, 50)
    r = breakpoint_fit(x, 0.8 * x, np.zeros(50, int), np.array([-0.5, 0.0, 0.5]))
    assert abs(r[1] - 0.8) < 1e-6


def test_birch_volume():
    """The equilibrium volume is recovered from third-order Birch–Murnaghan data."""
    from epmech.dwidth import birch
    V0, B0, Bp = 15.0, 1.2, 4.3
    V = V0 * np.linspace(0.9, 1.14, 6)
    x = (V0 / V) ** (2 / 3)
    E = 9 * V0 * B0 / 16 * ((x - 1) ** 3 * Bp + (x - 1) ** 2 * (6 - 4 * x))
    assert abs(birch(V, E) - V0) < 1e-4


def test_tight_binding_instability_at_fast_decay():
    """For q=4.2 and p=10.5 bcc has a wide range of filling with Φ<0; stability returns at p=14."""
    from epmech.controls import tb
    z = np.linspace(1, 9, 161)
    a, b = tb(("bcc", 4.2, 10.5)), tb(("bcc", 4.2, 14.0))
    assert 0.35 < (a["Phi"] < 0).mean() < 0.6 and np.interp(7, z, a["Phi"]) < 0
    assert (b["Phi"] > 0).all()


def test_equilibrium_volume_shifts_scan(tmp_path, monkeypatch):
    """A minimum outside the first scan must shift the scan; if it is never found an error is raised."""
    from epmech import dwidth as W
    seen = []

    def fake(v0):
        def call(d, exe, f, text):
            seen.append(f)
            v = float(text)
            return f"!    total energy              =   {0.02 * (v / v0 - 1) ** 2 - 100:.10f} Ry\n"
        return call

    monkeypatch.setattr(W, "pw", lambda el, v, pseudo, k: repr(float(v)))
    monkeypatch.setattr(W, "call", fake(9.83))
    assert W.eos(("Fe", 12.0, tmp_path, None)) == pytest.approx(9.83, rel=2e-3)
    assert any(f.startswith("a") for f in seen)
    monkeypatch.setattr(W, "call", fake(1.0))
    with pytest.raises(ValueError):
        W.eos(("Fe", 12.0, tmp_path, None))


def test_acoustic_residuals_at_gamma_are_not_counted_as_instabilities(tmp_path):
    """Negative residuals of the three acoustic modes at Γ are counted in acoustic_low; only negative frequencies at other q are imaginary modes."""
    from epmech import partcheck as P
    M = np.repeat([83000.0, 108000.0], 3)
    (tmp_path / "ph.dyn0").write_text(" 1 1 2\n 2\n 0.0 0.0 0.0\n 0.4 0.2 0.3\n")
    head = ["Dynamical matrix file", "x", "  2    2   0   5.0", "           1  'Zr '    83000.0", "           2  'Sn '    108000.0", "    1    1  0.0 0.0 0.0", "    2    2  0.5 0.5 0.5"]
    G = np.eye(6).astype(complex)
    for i, q, x in ((1, (0.0, 0.0, 0.0), [-4e-8] * 3 + [4e-6, 5e-6, 6e-6]), (2, (0.4, 0.2, 0.3), [-4e-6, 2e-6, 3e-6, 4e-6, 5e-6, 6e-6])):
        _write_blocks(tmp_path / f"ph.dyn{i}", head, q, np.diag(M * np.array(x)).astype(complex))
        _write_blocks(tmp_path / f"a2Fq2r.54.{i}", ["0 0 0", "1"], q, G)
    r = P.check(tmp_path)
    assert (r["acoustic_low"], r["imaginary"], r["modes"]) == (3, 1, 12)


def test_effective_pseudopotential_inverts_the_allen_dynes_formula():
    """Substituting μ*_AD back into the formula returns the temperature; strong coupling with low Tc gives a positive value, weak coupling with high Tc a negative one (the Pb case is removed by the same sign criterion)."""
    from epmech.controls import mu_ad
    from epmech.moments import K_PER_MEV
    T = float(M.allen_dynes(0.8, 20.0, 1.0, 0.15, corrections=False))
    assert mu_ad(0.8, 20.0 * K_PER_MEV, T) == pytest.approx(0.15, abs=1e-6)
    assert mu_ad(0.986, 5.796 * K_PER_MEV, 7.196) == pytest.approx(-0.0125, abs=1e-3)


def test_unsolved_entries_are_solved_and_values_below_the_limit_are_flagged():
    """Entries not solved in the main run are solved in the comparison with experiment; below 0.01 K returns 0 and existing solutions are kept."""
    from epmech.analyze import _tc_low
    a, b = spec(lam=0.35), spec(lam=0.05)
    assert 0.01 < _tc_low((*a, np.nan)) < 0.5 and _tc_low((*b, np.nan)) == 0 and _tc_low((*b, 1.25)) == 1.25


def test_pair_slopes_are_resampled_by_host():
    """Pairs of one host are resampled together: if all pairs share one host the interval collapses to a point."""
    import pandas as pd
    from epmech.controls import pairs_table
    g = np.random.default_rng(0)
    p = pd.DataFrame(g.normal(size=(40, 5)), columns=["dS", "deta", "dPhi", "dPg", "dlam"])
    one, many = pairs_table(p.assign(host="a", i=range(40)), 50)["lam"], pairs_table(p.assign(host=[str(k) for k in range(40)], i=0), 50)["lam"]
    assert one[1] == pytest.approx(one[2]) and many[2] - many[1] > 0.1


def test_same_composition_slope_ignores_differences_between_compositions():
    import pandas as pd

    from epmech.candidates import same_composition

    rng = np.random.default_rng(1)
    f = np.repeat([f"X{i}" for i in range(60)], 3)
    x = rng.normal(size=180)
    z = pd.DataFrame({"formula": f, "x": x, "y": -0.6 * x + np.repeat(rng.normal(scale=20, size=60), 3)})
    o, _, _ = same_composition(pd.concat([z, pd.DataFrame({"formula": ["Y"], "x": [9.0], "y": [9.0]})]), "x", "y", 200)
    assert o["n"] == 180 and o["comp"] == 60 and o["slope"] == pytest.approx([-0.6] * 3) and o["r"] == pytest.approx(-1.0)


def test_candidate_helpers_reject_text_and_bound_the_hit_rate():
    import pandas as pd

    from epmech.candidates import quint, reduced

    assert reduced("Nb6Sn2") == "Nb3Sn" and reduced("Nb0.9Rh1.1") is None and reduced("SRO-327") is None
    q = quint(pd.Series(np.arange(100.0)), pd.Series(np.arange(100) >= 80))
    assert [k[1] for k in q] == [0, 0, 0, 0, 1] and all(k[2] <= k[1] + 1e-6 and k[3] >= k[1] - 1e-6 for k in q)


def test_ordered_binary_band_reduces_to_the_single_atom_lattice_and_loses_its_second_peak():
    """With equal d levels the two-atom lattice reduces to monatomic bcc; with shifted levels the scattering at the second peak is reduced more than at the first."""
    from epmech import dband

    a, b, c = dband.solve("bcc", nk=20), dband.binary(0, nk=20), dband.binary(0.4, nk=20)
    at = lambda o, k, z: np.interp(z, o["zd"], o[k])  # noqa: E731
    for z in (2.5, 4, 5.5, 7):
        assert abs(at(a, "N", z) / at(b, "N", z) - 1) < 0.1 and abs(at(a, "eta", z) / at(b, "eta", z) - 1) < 0.1
    first, second = (at(c, "eta", z) / at(b, "eta", z) for z in (2.5, 5.5))
    assert second < 0.65 < first
    for o in (b, c):  # density of states of Fig. 1: its energy integral equals the filling, 10 for the full band
        assert np.allclose(2 * np.cumsum(o["N"]) * (o["E"][1] - o["E"][0]), o["zd"], atol=1e-6) and abs(o["zd"][-1] - 10) < 0.01


def test_matthias_bins_separate_chemical_distance_from_the_lattice_type():
    """At 6.5 electrons bcc phases are mostly made of distant metals: pooled, the median is low and bcc seems to lack a second peak; separated by group difference, neighboring groups remain strongly coupled."""
    from epmech.checks import matthias

    n = 40
    z = pd.DataFrame({"lat": "bcc", "group_difference": [1] * 10 + [5] * 30, "electrons": 6.4, "system": [f"s{i}" for i in range(n)], "x": [8.0] * 10 + [4.0] * 30,
                      "y": [11.0] * 10 + [13.0] * 30, "lam": [0.8] * 10 + [0.3] * 30, "tc_010": [9.0] * 10 + [1.0] * 30, "mag3d": False})
    m = matthias(z).set_index("cls")
    assert z.lam.median() == 0.3 and m.lam["bcc_near"] == 0.8 and m.lam["bcc_far"] == 0.3
    assert (m.n["bcc_near"], m.n5["bcc_near"], m.n5["bcc_far"]) == (10, 10, 0) and m.ph["bcc_near"] < m.ph["bcc_far"]


def test_random_pairing_does_not_reproduce_a_built_in_break():
    """With η independent of stiffness the null interval covers the observed slope difference; after softening is added in the strong-coupling region the difference leaves the interval."""
    from epmech.checks import crossover

    r = np.random.default_rng(0)
    e, p = r.normal(1.2, 0.6, 3000), r.normal(2, 0.25, 3000)
    fam = r.choice(["a", "b"], 3000)
    v = crossover(pd.DataFrame({"eta": np.exp(e), "lam": np.exp(e - p), "chem_family": fam}), n=40)
    assert v["null"][3][1] - 0.1 < v["obs"][3] < v["null"][3][2] + 0.1
    soft = p - np.where(r.random(3000) < 0.12, r.uniform(0.5, 1.6, 3000), 0) * (e > 1.2)
    w = crossover(pd.DataFrame({"eta": np.exp(e), "lam": np.exp(e - soft), "chem_family": fam}), n=40)
    assert w["obs"][3] > w["null"][3][0]


def test_elemental_scale_of_a_compound_is_the_weighted_geometric_mean_of_the_constants():
    from epmech.candidates import limit_from_elements

    f = ["NbC", "Nb", "C", "Nb3C", "NbC2"] * 12
    c = pd.DataFrame({"formula": f, "source": "beenet_hf", "tc_max": [30.0, 20, 90, 25, 50] * 12})
    p, t = limit_from_elements(c, constants=True)
    assert abs(p[0] - (t["Nb"] * t["C"]) ** 0.5) < 1e-9 and abs(p[3] - t["Nb"] ** 0.75 * t["C"] ** 0.25) < 1e-9
