"""Bridge between the browser interface (worker.js) and the glacier_thermal package.

UI-integration code only: no physics or numerics here. It turns the JSON parameters sent by
the web page into glacier_thermal objects, calls the simulation, and returns plain JSON
(lists of numbers) that the page can plot. All physics lives in glacier_thermal/.
"""
import json
import sys
import time

import numpy as np
import scipy

from glacier_thermal import (SECONDS_PER_DAY, SECONDS_PER_YEAR, Layer, SurfaceForcing,
                             build_grid, cell_peclet_number, explicit_dt_limit, peclet_number,
                             pressure_melting_point, run_simulation, steady_state,
                             velocity_profile)

DAY, YEAR = SECONDS_PER_DAY, SECONDS_PER_YEAR
MAX_SAVED_PROFILES = 300      # profiles sent to the page (animation frames)
MAX_SERIES_POINTS = 3000      # points per time series (bed temperature, melt)


def versions():
    return json.dumps({"python": sys.version.split()[0], "numpy": np.__version__,
                       "scipy": scipy.__version__})


# ----------------------------------------------------------------------------- inputs
def _layers(p):
    return [Layer(name=str(r["name"]), thickness=float(r["thickness"]), rho=float(r["rho"]),
                  k=float(r["k"]), c=float(r["c"]), kind=str(r["kind"]))
            for r in p["layers"]]


def _forcing(p):
    return SurfaceForcing(T_mean=float(p["T_mean"]), amplitude=float(p["amplitude"]),
                          trend=float(p["trend"]), step=float(p["step"]),
                          step_time=float(p["step_year"]) * YEAR)


def _flux(p):
    return p["bottom"] == "flux"


# ----------------------------------------------------------------------------- output
def _dumps(obj):
    """JSON with NaN / infinity written as null (JavaScript's JSON.parse rejects NaN)."""
    s = json.dumps(obj)
    for bad in ("-Infinity", "Infinity", "NaN"):
        s = s.replace(bad, "null")
    return s


def _r(a, nd=4):
    return np.round(np.asarray(a, dtype=float), nd).tolist()


def _num(x):
    x = float(x)
    return x if np.isfinite(x) else None


# ----------------------------------------------------------------------------- calls
def preview(params_json):
    """Cheap live readouts while the user edits: stability limit, Peclet numbers,
    steady-state bed temperature for the current inputs."""
    p = json.loads(params_json)
    try:
        layers = _layers(p)
        grid = build_grid(layers, float(p["dz"]))
        bottom = "flux" if _flux(p) else "temperature"
        a = float(p["accumulation"]) / YEAR
        w = velocity_profile(grid, a)
        out = dict(ok=True, N=grid.N, H=grid.H, z_bed=grid.z_bed,
                   dt_limit_days=explicit_dt_limit(grid, bottom, w, p["advection"]) / DAY,
                   peclet=_num(peclet_number(grid, a)), cell_peclet=cell_peclet_number(grid, w),
                   T_pmp_bed=float(pressure_melting_point(layers, grid.z_bed)[0]))
        if _flux(p):
            T_ss = steady_state(grid, float(p["T_mean"]), "flux", float(p["G"]), w=w,
                                advection=p["advection"])
            out["T_bed_steady"] = float(np.interp(grid.z_bed, grid.z, T_ss))
        return _dumps(out)
    except Exception as err:          # invalid table entry etc.
        return _dumps(dict(ok=False, error=str(err)))


def run(params_json):
    """Run the simulation and return everything the plots need."""
    p = json.loads(params_json)
    flux = _flux(p)
    layers = _layers(p)
    t0 = time.perf_counter()
    r = run_simulation(
        layers, _forcing(p), G=float(p["G"]) if flux else 0.0,
        dz=float(p["dz"]), dt=float(p["dt_days"]) * DAY, t_end=float(p["years"]) * YEAR,
        scheme=p["scheme"], initial=p["initial"], T_init=float(p["T_init"]),
        bottom="flux" if flux else "temperature",
        T_bottom=None if flux else float(p["T_bottom"]),
        n_save=MAX_SAVED_PROFILES, linear_solver="banded", melt_cap=bool(p["melt_cap"]),
        accumulation=float(p["accumulation"]) / YEAR, advection=p["advection"])
    elapsed = time.perf_counter() - t0

    n = r.t_all.size                    # thin the every-step series for plotting
    idx = np.unique(np.linspace(0, n - 1, min(n, MAX_SERIES_POINTS)).astype(int))
    g = r.grid
    m = r.meta
    out = dict(
        z=_r(r.z, 3), t_yr=_r(r.t / YEAR, 5), T=_r(r.T, 3), T_pmp=_r(r.T_pmp, 4),
        is_ice=r.is_ice.tolist(),
        env_min=_r(np.where(np.isfinite(r.envelope_min), r.envelope_min, np.nan), 3),
        env_max=_r(np.where(np.isfinite(r.envelope_max), r.envelope_max, np.nan), 3),
        t_all_yr=_r(r.t_all[idx] / YEAR, 5), T_bed=_r(r.T_bed[idx], 4),
        melt_basal_mm=_r(r.melt_basal[idx] * 1000, 4),
        melt_total_mm=_r(r.melt_total[idx] * 1000, 4),
        z_bed=r.z_bed, T_pmp_bed=r.T_pmp_bed,
        t_bed_reaches_pmp_yr=_num(r.t_bed_reaches_pmp / YEAR),
        layers=[dict(name=L.name, kind=L.kind, top=float(top), bottom=float(bot))
                for L, top, bot in zip(g.layers, g.interfaces[:-1], g.interfaces[1:])],
        meta=dict(scheme=m["scheme"], dt_days=m["dt"] / DAY, dz=m["dz"], N=m["N"],
                  n_steps=m["n_steps"], blew_up=m["blew_up"], melt_cap=m["melt_cap"],
                  accumulation_m_yr=float(p["accumulation"]), peclet=_num(m["peclet"]),
                  advection=m["advection"], dt_limit_days=m["dt_limit_explicit"] / DAY,
                  years=m["years"], elapsed_s=elapsed),
    )
    return _dumps(out)
