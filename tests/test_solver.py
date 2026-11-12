"""Quick automated checks of the simulation package. Run with:  pytest -q"""
import numpy as np
import pytest

from glacier_thermal import (SECONDS_PER_DAY, SECONDS_PER_YEAR, SurfaceForcing, build_grid,
                             explicit_dt_limit, make_layer, run_simulation, steady_state,
                             thomas_solve)
from glacier_thermal.analytical import periodic_halfspace, steady_layered, step_halfspace
from glacier_thermal.solver import banded_solve
from glacier_thermal import velocity_profile

DAY, YEAR = SECONDS_PER_DAY, SECONDS_PER_YEAR


def test_thomas_matches_dense_solve():
    rng = np.random.default_rng(0)
    n = 30
    a, c = rng.normal(size=n), rng.normal(size=n)
    b = 4 + rng.random(n)                       # diagonally dominant
    d = rng.normal(size=n)
    A = np.diag(b) + np.diag(a[1:], -1) + np.diag(c[:-1], 1)
    x_ref = np.linalg.solve(A, d)
    assert np.allclose(thomas_solve(a, b, c, d), x_ref)
    assert np.allclose(banded_solve(a, b, c, d), x_ref)


def test_explicit_limit_homogeneous():
    ice = make_layer("ice", 10.0)
    g = build_grid([ice], 0.5)
    assert np.isclose(explicit_dt_limit(g), g.dz**2 / (2 * ice.diffusivity))


@pytest.mark.parametrize("dz", [2.0, 0.7, 0.25])
def test_two_layer_steady_state_is_exact(dz):
    layers = [make_layer("firn", 17.3), make_layer("ice", 82.7)]
    g = build_grid(layers, dz)
    T = steady_state(g, T_top=-10.0, G=0.06)
    assert np.max(np.abs(T - steady_layered(g.z, layers, -10.0, 0.06))) < 1e-9


def test_transient_relaxes_to_steady_state():
    layers = [make_layer("snow", 2.0), make_layer("ice", 48.0)]
    f = SurfaceForcing(T_mean=-15.0)
    # Diffusive relaxation time ~ H^2/kappa: the slowest mode e-folds in ~50 yr here,
    # so we run long enough (1000 yr) for the transient to vanish.
    r = run_simulation(layers, f, G=0.08, dz=1.0, dt=0.5 * YEAR, t_end=1000 * YEAR,
                       initial="uniform", linear_solver="banded")
    assert np.max(np.abs(r.T[-1] - steady_layered(r.z, layers, -15.0, 0.08))) < 1e-6


def test_periodic_cn_second_order_in_space():
    ice = make_layer("ice", 40.0)
    kap = ice.diffusivity
    f = SurfaceForcing(T_mean=-10.0, amplitude=10.0)
    ic = lambda z: periodic_halfspace(z, 0.0, -10.0, 10.0, kap, YEAR)
    errs = []
    for dz in (1.0, 0.5):
        r = run_simulation([ice], f, G=0.0, dz=dz, dt=0.25 * DAY, t_end=YEAR,
                           initial=ic, linear_solver="banded")
        exact = periodic_halfspace(r.z, r.t[-1], -10.0, 10.0, kap, YEAR)
        errs.append(np.max(np.abs(r.T[-1] - exact)))
    assert 1.8 < np.log2(errs[0] / errs[1]) < 2.2


def test_step_ftcs_accuracy():
    ice = make_layer("ice", 60.0)
    kap = ice.diffusivity
    dz = 0.5
    r = run_simulation([ice], SurfaceForcing(T_mean=0.0), G=0.0, dz=dz,
                       dt=0.4 * dz**2 / kap, t_end=YEAR, scheme="FTCS",
                       initial="uniform", T_init=-10.0)
    exact = step_halfspace(r.z, r.t[-1], -10.0, 0.0, kap)
    assert np.max(np.abs(r.T[-1] - exact)) < 0.01


def test_ftcs_above_limit_blows_up_and_cn_does_not():
    ice = make_layer("ice", 20.0)
    dz = 0.5
    dt = 0.6 * dz**2 / ice.diffusivity          # alpha = 0.6 > 1/2
    f = SurfaceForcing(T_mean=-10.0, amplitude=10.0)
    r_ftcs = run_simulation([ice], f, G=0.0, dz=dz, dt=dt, t_end=YEAR, scheme="FTCS",
                            initial="uniform")
    r_cn = run_simulation([ice], f, G=0.0, dz=dz, dt=dt, t_end=YEAR, scheme="CN",
                          initial="uniform")
    assert r_ftcs.meta["blew_up"] and not r_ftcs.meta["explicit_stable"]
    assert not r_cn.meta["blew_up"] and np.all(np.abs(r_cn.T) < 25)


def test_geothermal_flux_sets_basal_gradient():
    ice = make_layer("ice", 200.0)
    g = build_grid([ice], 1.0)
    T = steady_state(g, -20.0, G=0.063)
    grad = (T[-1] - T[-2]) / g.dz
    assert np.isclose(grad, 0.063 / ice.k)


def test_bed_reaches_pmp_flag():
    # Thick ice, high geothermal flux, warm surface -> bed should be at/above T_pmp
    layers = [make_layer("ice", 600.0)]
    r = run_simulation(layers, SurfaceForcing(T_mean=-2.0), G=0.1, dz=5.0, dt=YEAR,
                       t_end=5 * YEAR, initial="steady")
    assert r.T_pmp_bed < 0 and np.isfinite(r.t_bed_reaches_pmp)
    assert r.temperate_mask()[-1]


# --------------------------------------------------------------------------------------
# Melting cap
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("scheme, dt_days", [("CN", 36.525), ("CN", 1.0), ("FTCS", 1.0)])
def test_melt_cap_basal_melt_rate(scheme, dt_days):
    """Warm-based 50 m ice column: with the cap, the bed sits at T_pmp and the steady
    basal melt rate equals (G - conducted flux) / (rho_w L), for any stable dt."""
    from glacier_thermal.materials import LATENT_HEAT_FUSION, RHO_WATER
    Y = SECONDS_PER_YEAR
    G, H, k_ice, T_s = 0.1, 50.0, 2.1, -1.0
    r = run_simulation([make_layer("ice", H)], SurfaceForcing(T_mean=T_s, amplitude=0.0),
                       G=G, dz=0.5, dt=dt_days * SECONDS_PER_DAY, t_end=400 * Y, scheme=scheme,
                       initial="steady", melt_cap=True, n_save=20, linear_solver="banded")
    assert np.all(r.T[:, 1:] <= r.T_pmp[1:] + 1e-9)            # never above T_pmp
    assert abs(r.T_bed[-1] - r.T_pmp_bed) < 1e-9                # bed held at T_pmp
    q_up = k_ice * (r.T_pmp_bed - T_s) / H                      # linear steady profile
    expected = (G - q_up) / (RHO_WATER * LATENT_HEAT_FUSION)   # m w.e. per second
    t_ago = r.t_all[-1] - 100 * Y
    j = np.searchsorted(r.t_all, t_ago)
    rate = (r.melt_basal[-1] - r.melt_basal[j]) / (r.t_all[-1] - r.t_all[j])
    assert rate == pytest.approx(expected, rel=2e-3)
    assert r.melt_total[-1] - r.melt_total[j] == pytest.approx(r.melt_basal[-1] - r.melt_basal[j],
                                                               rel=1e-6)


def test_melt_cap_inactive_for_cold_glacier():
    """A cold-based column never reaches T_pmp: the cap changes nothing."""
    layers = [make_layer("firn", 15.0), make_layer("ice", 135.0)]
    kw = dict(G=0.06, dz=1.0, dt=SECONDS_PER_DAY * 5, t_end=5 * SECONDS_PER_YEAR, n_save=10)
    f = SurfaceForcing(T_mean=-10.0, amplitude=8.0)
    a = run_simulation(layers, f, melt_cap=False, **kw)
    b = run_simulation(layers, f, melt_cap=True, **kw)
    np.testing.assert_allclose(a.T, b.T, atol=1e-12)
    assert b.melt_total[-1] == 0.0


# --------------------------------------------------------------------------------------
# Ice flow (advection)
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("advection, order", [("central", 2.0), ("upwind", 1.0)])
def test_advection_matches_robin_and_converges(advection, order):
    """Steady advection-diffusion vs Robin (1955): central O(dz^2), upwind O(dz)."""
    from glacier_thermal import velocity_profile
    from glacier_thermal.analytical import robin_steady
    H, T_s, G, a = 1000.0, -20.0, 0.06, 0.3 / YEAR
    kappa = make_layer("ice", 1.0).diffusivity
    dzs, errs = [20.0, 10.0, 5.0, 2.5], []
    for dz in dzs:
        g = build_grid([make_layer("ice", H)], dz)
        T = steady_state(g, T_s, "flux", G, w=velocity_profile(g, a), advection=advection)
        errs.append(np.max(np.abs(T - robin_steady(g.z, H, T_s, G, 2.1, kappa, a))))
    slope = np.polyfit(np.log(dzs), np.log(errs), 1)[0]
    assert slope == pytest.approx(order, abs=0.1)
    assert errs[-1] < (1e-4 if advection == "central" else 0.03)


def test_zero_accumulation_is_pure_conduction():
    layers = [make_layer("firn", 15.0), make_layer("ice", 135.0)]
    kw = dict(G=0.06, dz=1.0, dt=5 * DAY, t_end=2 * YEAR, n_save=10)
    f = SurfaceForcing(T_mean=-10.0, amplitude=8.0)
    a = run_simulation(layers, f, **kw)
    b = run_simulation(layers, f, accumulation=0.0, advection="upwind", **kw)
    np.testing.assert_array_equal(a.T, b.T)


def test_flow_cools_the_bed():
    """Downward ice flow carries cold ice toward the bed (Pe ~ 9 for 1000 m, 0.3 m/yr)."""
    layers = [make_layer("ice", 1000.0)]
    beds = [steady_state(build_grid(layers, 5.0), -20.0, "flux", 0.06,
                         w=velocity_profile(build_grid(layers, 5.0), a))[-1]
            for a in (0.0, 0.3 / YEAR)]
    assert beds[0] > 8.0 and beds[1] < -7.5
