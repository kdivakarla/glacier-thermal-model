"""Finite-difference solver for the 1D layered heat equation

    rho(z) c(z) [dT/dt + w dT/dz] = d/dz [ k(z) dT/dz ]          (z positive downward)

w is the downward ice velocity (flow.py); w = 0 gives pure conduction.

Spatial discretization (conservative / finite-volume form, see grid.py):

    (rho c)_i dT_i/dt = [ k_{i+1/2} (T_{i+1} - T_i) - k_{i-1/2} (T_i - T_{i-1}) ] / dz^2

Ice flow adds an advection term at the interior nodes, either

    - w_i (T_{i+1} - T_{i-1}) / (2 dz)      central, O(dz^2), wiggles if w dz / kappa > 2
    - w_i (T_i - T_{i-1}) / dz              upwind (w > 0), O(dz), never wiggles

Both only touch T_{i-1}, T_i, T_{i+1}, so we still write every node as  dT/dt = A T + s,
where A is TRIDIAGONAL (stored as three diagonals lo, di, up) and s holds the
geothermal-flux source.

Time discretization (theta-method, from GPGN 436 Module 05):

    (T^{n+1} - T^n) / dt = theta (A T^{n+1} + s) + (1 - theta) (A T^n + s)

    theta = 0    -> FTCS (explicit, forward Euler), O(dt),   stable only if dt <= dz^2 / (2 kappa)
    theta = 1/2  -> Crank-Nicolson (implicit),       O(dt^2), unconditionally stable

Rearranged, each step solves the tridiagonal system

    (I - theta dt A) T^{n+1} = T^n + (1 - theta) dt A T^n + dt s

with the Thomas algorithm (adapted from the course TDMAsolver).

Boundary conditions:
* Top, Dirichlet: T_0 = T_air(t). Row 0 of A is zero, so row 0 of the system
  reads 1 * T_0^{n+1} = rhs_0, and we simply set rhs_0 = T_air(t^{n+1}).
* Bottom, Neumann (geothermal flux G, heat flowing UP into the column):
  energy balance on the half-cell [H - dz/2, H]:
      (rho c)_{N-1} (dz/2) dT_{N-1}/dt = G - k_{N-3/2} (T_{N-1} - T_{N-2}) / dz
  (heat in from below)   (heat out through the face above).
  This is equivalent to a ghost node with k dT/dz = G and is second-order accurate.
* Bottom, Dirichlet (optional): T_{N-1} = T_bottom, handled like the top.

Melting cap (optional, melt_cap=True), see theta_step_capped:
  Ice cannot be warmer than its pressure-melting point T_pmp. Nodes that would exceed
  T_pmp are held there as extra Dirichlet rows (T_i^{n+1} = T_pmp,i) inside the same
  tridiagonal solve. Row i of the ORIGINAL system is then out of balance by
      r_i = rhs_i - [(I - theta dt A) T^{n+1}]_i      [K]
  which is the heat that went into melting instead of warming:
      melt_i = (rho c)_i w_i r_i / (rho_water L)     [m water equivalent],  w_i = cell width.
  For FTCS this reduces to "reset T_i to T_pmp and melt the excess".
  The surface boundary value is also capped at T_pmp(0) = 0 deg C: a melting surface
  cannot be warmer than 0 deg C (surface melt itself needs a surface energy balance).
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import solve_banded

from .forcing import SECONDS_PER_DAY, SECONDS_PER_YEAR
from .grid import Grid, build_grid, pressure_melting_point
from .flow import cell_peclet_number, peclet_number, velocity_profile
from .materials import LATENT_HEAT_FUSION, RHO_WATER

# Only the two schemes taught in GPGN 436 are exposed.
SCHEMES = {"FTCS": 0.0, "CN": 0.5}


# --------------------------------------------------------------------------------------
# Linear algebra
# --------------------------------------------------------------------------------------
def thomas_solve(a, b, c, d):
    """Solve a tridiagonal system with the Thomas algorithm.

    Row i reads:  a[i] x[i-1] + b[i] x[i] + c[i] x[i+1] = d[i]
    (a[0] and c[-1] are unused). Adapted from the GPGN 436 course TDMAsolver
    (J. Shragge, Module 05). Inputs are copied, not overwritten.
    """
    n = len(d)
    # Python lists are much faster than NumPy for element-by-element loops.
    b, d = list(map(float, b)), list(map(float, d))
    a, c = list(map(float, a)), list(map(float, c))

    # Forward sweep: eliminate the sub-diagonal a[i]
    for i in range(1, n):
        m = a[i] / b[i - 1]
        b[i] -= m * c[i - 1]
        d[i] -= m * d[i - 1]

    # Back substitution
    x = [0.0] * n
    x[-1] = d[-1] / b[-1]
    for i in range(n - 2, -1, -1):
        x[i] = (d[i] - c[i] * x[i + 1]) / b[i]
    return np.array(x)


def banded_solve(a, b, c, d):
    """Same system as thomas_solve, using SciPy's compiled banded solver (faster)."""
    ab = np.vstack([np.r_[0.0, c[:-1]], b, np.r_[a[1:], 0.0]])
    return solve_banded((1, 1), ab, d)


LINEAR_SOLVERS = {"thomas": thomas_solve, "banded": banded_solve}


# --------------------------------------------------------------------------------------
# Spatial operator  dT/dt = A T + s
# --------------------------------------------------------------------------------------
def assemble_operator(grid: Grid, bottom="flux", G=0.0, w=None, advection="central"):
    """Return the diagonals (lo, di, up) of A and the source vector s.

    Row i of A T is  lo[i] T[i-1] + di[i] T[i] + up[i] T[i+1].
    w          downward ice velocity at each node [m s^-1] (None = no flow)
    advection  "central" or "upwind" differencing of w dT/dz
    """
    N, dz, kf, rhoc = grid.N, grid.dz, grid.k_face, grid.rhoc
    lo, di, up, s = (np.zeros(N) for _ in range(4))

    # Interior nodes i = 1..N-2:
    # dT_i/dt = [k_{i-1/2} T_{i-1} - (k_{i-1/2} + k_{i+1/2}) T_i + k_{i+1/2} T_{i+1}] / ((rho c)_i dz^2)
    i = np.arange(1, N - 1)
    k_minus, k_plus = kf[i - 1], kf[i]          # k_{i-1/2}, k_{i+1/2}
    coef = 1.0 / (rhoc[i] * dz**2)
    lo[i] = coef * k_minus
    di[i] = -coef * (k_minus + k_plus)
    up[i] = coef * k_plus

    # Advection (ice flow) at interior nodes:  dT_i/dt += - w_i dT/dz
    if w is not None and np.any(w):
        wi = np.asarray(w, dtype=float)[i]
        if advection == "central":       # - w_i (T_{i+1} - T_{i-1}) / (2 dz)
            lo[i] += wi / (2 * dz)
            up[i] -= wi / (2 * dz)
        elif advection == "upwind":      # take the difference on the side the ice comes FROM
            down, upw = np.maximum(wi, 0.0), np.minimum(wi, 0.0)
            lo[i] += down / dz           # w > 0: - w_i (T_i - T_{i-1}) / dz
            di[i] -= down / dz
            di[i] += upw / dz            # w < 0: - w_i (T_{i+1} - T_i) / dz
            up[i] -= upw / dz
        else:
            raise ValueError("advection must be 'central' or 'upwind'")

    # Row 0 stays all zeros: the top node is Dirichlet (set in the time step).

    if bottom == "flux":
        # Half-cell balance: (rho c) (dz/2) dT/dt = G - k_{N-3/2} (T_{N-1} - T_{N-2}) / dz
        # => dT_{N-1}/dt = 2 k (T_{N-2} - T_{N-1}) / ((rho c) dz^2) + 2 G / ((rho c) dz)
        # (w = 0 at the bed, so there is no advection term in this row.)
        coef = 2.0 / (rhoc[-1] * dz**2)
        lo[-1] = coef * kf[-1]
        di[-1] = -coef * kf[-1]
        s[-1] = 2.0 * G / (rhoc[-1] * dz)
    elif bottom != "temperature":   # "temperature": row N-1 stays zero (Dirichlet)
        raise ValueError("bottom must be 'flux' or 'temperature'")
    return lo, di, up, s


def apply_operator(lo, di, up, T):
    """Matrix-vector product A T for the tridiagonal A."""
    AT = di * T
    AT[1:] += lo[1:] * T[:-1]
    AT[:-1] += up[:-1] * T[1:]
    return AT


def explicit_dt_limit(grid: Grid, bottom="flux", w=None, advection="central"):
    """Largest stable FTCS time step [s].

    FTCS stays stable (and non-oscillatory) when 1 + dt * di_i >= 0 for every row,
    i.e. dt <= 1 / max|di_i|. For a homogeneous medium this is dt <= dz^2 / (2 kappa),
    the von Neumann limit alpha = kappa dt / dz^2 <= 1/2 from class. Upwind advection
    makes di more negative (adds the CFL-type limit w dt / dz); for glacier speeds
    (cm/yr) diffusion still sets the limit.
    """
    _, di, _, _ = assemble_operator(grid, bottom, w=w, advection=advection)
    return 1.0 / np.max(-di)


# --------------------------------------------------------------------------------------
# Time stepping
# --------------------------------------------------------------------------------------
def theta_step(T, lo, di, up, s, dt, theta, T_top, T_bottom=None, solve=thomas_solve):
    """Advance one time step with the theta-method; returns T^{n+1}.

    (I - theta dt A) T^{n+1} = T^n + (1 - theta) dt A T^n + dt s
    """
    # Right-hand side: everything known at time level n
    rhs = T + (1.0 - theta) * dt * apply_operator(lo, di, up, T) + dt * s

    # Dirichlet rows (A row is zero there, so the row reads T^{n+1} = rhs)
    rhs[0] = T_top
    if T_bottom is not None:
        rhs[-1] = T_bottom

    if theta == 0.0:
        return rhs      # FTCS: the left-hand matrix is the identity -> explicit update

    # Left-hand tridiagonal matrix (I - theta dt A)
    a = -theta * dt * lo
    b = 1.0 - theta * dt * di
    c = -theta * dt * up
    return solve(a, b, c, rhs)


def theta_step_capped(T, lo, di, up, s, dt, theta, T_top, T_bottom, solve, can_melt, T_pmp,
                      fixed):
    """Theta-method step with the melting cap.

    can_melt  (N,) bool, nodes allowed to sit at T_pmp (ice/firn/snow at or above the bed)
    fixed     (N,) bool, nodes held at T_pmp last step (a good first guess); updated in place
    Returns (T^{n+1}, r) where r[i] >= 0 is the melting excess [K] at each held node.

    Active-set loop: hold the current set at T_pmp, solve, then add nodes that still
    overshoot T_pmp and release held nodes whose balance says they would cool (r < 0).
    It usually settles in one or two solves.
    """
    rhs = T + (1.0 - theta) * dt * apply_operator(lo, di, up, T) + dt * s
    rhs[0] = T_top
    if T_bottom is not None:
        rhs[-1] = T_bottom
    a = -theta * dt * lo          # left-hand matrix (I - theta dt A); identity for FTCS
    b = 1.0 - theta * dt * di
    c = -theta * dt * up
    fixed &= can_melt
    for _ in range(T.size):
        a2, b2, c2, d2 = a.copy(), b.copy(), c.copy(), rhs.copy()
        a2[fixed], b2[fixed], c2[fixed], d2[fixed] = 0.0, 1.0, 0.0, T_pmp[fixed]
        T_new = d2 if theta == 0.0 else solve(a2, b2, c2, d2)
        T_new = np.asarray(T_new, dtype=float)
        # residual of the original (uncapped) equations
        r = rhs - b * T_new
        r[1:] -= a[1:] * T_new[:-1]
        r[:-1] -= c[:-1] * T_new[1:]
        add = can_melt & ~fixed & (T_new > T_pmp + 1e-12)
        drop = fixed & (r < 0.0)
        if not add.any() and not drop.any():
            break
        fixed |= add
        fixed &= ~drop
    return T_new, np.where(fixed, np.maximum(r, 0.0), 0.0)


def steady_state(grid: Grid, T_top, bottom="flux", G=0.0, T_bottom=None, w=None,
                 advection="central"):
    """Solve the steady problem 0 = A T + s with T_0 = T_top (and optionally T_{N-1} = T_bottom)."""
    lo, di, up, s = assemble_operator(grid, bottom, G, w, advection)
    a, b, c, d = lo.copy(), di.copy(), up.copy(), -s
    b[0], d[0] = 1.0, T_top                     # Dirichlet top
    if bottom == "temperature":
        b[-1], d[-1] = 1.0, T_bottom            # Dirichlet bottom
    return thomas_solve(a, b, c, d)


# --------------------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------------------
@dataclass
class SimulationResult:
    """Plain container for simulation output (SI units: m, s, deg C)."""
    z: np.ndarray            # (N,) depths
    t: np.ndarray            # (M,) saved times
    T: np.ndarray            # (M, N) saved temperature profiles, T[time, depth]
    grid: Grid
    t_all: np.ndarray        # (n_steps+1,) every time step
    T_bed: np.ndarray        # (n_steps+1,) temperature at the bed, every step
    z_bed: float
    T_pmp: np.ndarray        # (N,) pressure-melting point at each node
    T_pmp_bed: float
    t_bed_reaches_pmp: float  # first time T_bed >= T_pmp_bed [s], NaN if never
    envelope_min: np.ndarray  # (N,) min T over the final envelope window ("trumpet")
    envelope_max: np.ndarray  # (N,) max T over the final envelope window
    is_ice: np.ndarray       # (N,) True where the node lies in an ice layer
    meta: dict = field(default_factory=dict)
    # Melting cap output (zeros when melt_cap=False), metres of water equivalent
    melt_basal: np.ndarray = None    # (n_steps+1,) cumulative melt at the bed node
    melt_total: np.ndarray = None    # (n_steps+1,) cumulative melt in the whole column
    melt_profile: np.ndarray = None  # (N,) cumulative melt at each node

    def temperate_mask(self, i=-1):
        """Ice nodes at or above the pressure-melting point in saved profile i."""
        return self.is_ice & (self.T[i] >= self.T_pmp - 1e-9)


def _initial_profile(grid, forcing, initial, T_init, bottom, G, T_bottom, w, advection):
    z = grid.z
    if callable(initial):
        return np.asarray(initial(z), dtype=float)
    if not isinstance(initial, str):
        return np.asarray(initial, dtype=float).copy()
    if initial == "steady":
        return steady_state(grid, forcing.T_mean, bottom, G, T_bottom, w, advection)
    if initial == "uniform":
        T0 = forcing.T_mean if T_init is None else T_init
        return np.full(z.size, float(T0))
    if initial == "linear":   # from T_air(0) at the surface to T_init at the bottom
        return forcing(0.0) + (T_init - forcing(0.0)) * z / z[-1]
    raise ValueError("initial must be 'steady', 'uniform', 'linear', an array, or a callable")


def run_simulation(layers, forcing, G=0.06, dz=0.5, dt=SECONDS_PER_DAY, t_end=SECONDS_PER_YEAR,
                   scheme="CN", initial="steady", T_init=None, bottom="flux", T_bottom=None,
                   n_save=500, envelope_window=SECONDS_PER_YEAR, linear_solver="thomas",
                   k_face_method="harmonic", blowup_limit=1e6, melt_cap=False,
                   accumulation=0.0, advection="central"):
    """Run the transient layered heat-conduction model.

    layers   list of Layer, surface first
    forcing  callable T_air(t) [deg C], e.g. SurfaceForcing
    G        geothermal heat flux [W m^-2] (used when bottom="flux")
    dz, dt   grid spacing [m] and time step [s];  t_end  run length [s]
    scheme   "FTCS" or "CN"
    initial  "steady" | "uniform" | "linear" | array | callable(z)
    melt_cap if True, hold ice at or below T_pmp and turn the excess heat into melt
    accumulation  ice-equivalent accumulation rate a [m s^-1]; sets the downward ice
             velocity w(z) = a (1 - z/z_bed) (0 = no flow, pure conduction)
    advection "central" or "upwind" differencing of the flow term
    """
    theta = SCHEMES[scheme]
    solve = LINEAR_SOLVERS[linear_solver]
    grid = build_grid(layers, dz, k_face_method)
    z = grid.z
    w = velocity_profile(grid, accumulation)
    lo, di, up, s = assemble_operator(grid, bottom, G, w, advection)
    dt_limit = explicit_dt_limit(grid, bottom, w, advection)

    T = _initial_profile(grid, forcing, initial, T_init, bottom, G, T_bottom, w, advection)
    T[0] = forcing(0.0)

    # Melting cap setup: nodes at or above the bed (rock below the bed is never capped;
    # the surface node is the air-temperature boundary condition).
    T_pmp = pressure_melting_point(layers, z)
    cap = (z <= grid.z_bed + 1e-9) & melt_cap
    cap[0] = False
    if bottom == "temperature":
        cap[-1] = False                    # a fixed bottom temperature is the user's choice
    fixed = np.zeros(z.size, dtype=bool)
    width = np.full(z.size, grid.dz)       # control-volume widths
    width[0] = width[-1] = grid.dz / 2
    melt_per_K = grid.rhoc * width / (RHO_WATER * LATENT_HEAT_FUSION)   # m w.e. per K excess
    i_bed = int(np.nonzero(z <= grid.z_bed + 1e-9)[0][-1])   # deepest node at/above the bed
    if melt_cap:   # an initial state above T_pmp starts at T_pmp (no melt counted)
        T[cap] = np.minimum(T[cap], T_pmp[cap])
        T[0] = min(T[0], T_pmp[0])

    def surface_T(t):
        """Top boundary value. With the cap, a melting surface stays at 0 deg C even when
        the air is warmer (surface melt itself needs a surface energy balance, not modelled)."""
        return min(forcing(t), T_pmp[0]) if melt_cap else forcing(t)
    melt_profile = np.zeros(z.size)

    # Use a whole number of steps that lands exactly on t_end; dt is only ever
    # reduced (never increased), so a stable FTCS choice stays stable.
    n_steps = max(1, int(np.ceil(t_end / dt - 1e-9)))
    dt = t_end / n_steps
    save_every = max(1, n_steps // n_save)
    t_all = np.arange(n_steps + 1) * dt
    T_bed = np.full(n_steps + 1, np.nan)
    T_bed[0] = np.interp(grid.z_bed, z, T)
    melt_basal = np.zeros(n_steps + 1)
    melt_total = np.zeros(n_steps + 1)
    saved_t, saved_T = [0.0], [T.copy()]
    env_start = t_all[-1] - envelope_window
    env_min = T.copy() if env_start <= 0 else np.full(z.size, np.inf)
    env_max = T.copy() if env_start <= 0 else np.full(z.size, -np.inf)
    blew_up = False

    for n in range(1, n_steps + 1):
        t = t_all[n]
        if melt_cap:
            T, excess = theta_step_capped(T, lo, di, up, s, dt, theta, surface_T(t), T_bottom,
                                          solve, cap, T_pmp, fixed)
            melt_profile += excess * melt_per_K
        else:
            T = theta_step(T, lo, di, up, s, dt, theta, forcing(t), T_bottom, solve)
        melt_basal[n] = melt_profile[i_bed]
        melt_total[n] = melt_profile.sum()
        T_bed[n] = np.interp(grid.z_bed, z, T)
        if t >= env_start:
            np.minimum(env_min, T, out=env_min)
            np.maximum(env_max, T, out=env_max)
        if n % save_every == 0 or n == n_steps:
            saved_t.append(t)
            saved_T.append(T.copy())
        if not np.all(np.abs(T) < blowup_limit):   # unstable FTCS: stop before overflow
            blew_up = True
            saved_t.append(t)
            saved_T.append(T.copy())
            break

    T_pmp_bed = float(pressure_melting_point(layers, grid.z_bed)[0])
    reached = np.nonzero(T_bed >= T_pmp_bed - 1e-6)[0]   # tolerance: capped bed sits at T_pmp
    layer_idx = np.clip(np.searchsorted(grid.interfaces, z, side="right") - 1, 0, len(layers) - 1)
    is_ice = np.array([layers[j].kind == "ice" for j in layer_idx])

    return SimulationResult(
        z=z, t=np.array(saved_t), T=np.array(saved_T), grid=grid,
        t_all=t_all, T_bed=T_bed, z_bed=grid.z_bed,
        T_pmp=T_pmp, T_pmp_bed=T_pmp_bed,
        t_bed_reaches_pmp=float(t_all[reached[0]]) if reached.size else float("nan"),
        envelope_min=env_min, envelope_max=env_max, is_ice=is_ice,
        meta=dict(scheme=scheme, theta=theta, dt=dt, dz=grid.dz, N=grid.N, G=G,
                  bottom=bottom, dt_limit_explicit=dt_limit,
                  explicit_stable=(theta > 0) or dt <= dt_limit * (1 + 1e-12),
                  blew_up=blew_up, n_steps=n_steps, years=t_end / SECONDS_PER_YEAR,
                  melt_cap=melt_cap, accumulation=accumulation, advection=advection,
                  peclet=peclet_number(grid, accumulation),
                  cell_peclet=cell_peclet_number(grid, w)),
        melt_basal=melt_basal, melt_total=melt_total, melt_profile=melt_profile,
    )
