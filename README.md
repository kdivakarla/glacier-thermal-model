# Glacier Thermal Model

GPGN 436/536 final project. An interactive browser app (Python running client-side via Pyodide) that simulates **transient heat conduction
through a layered glacier column** (snow, firn, ice, debris, bedrock) driven by surface air temperature
and geothermal heat flux, with optional downward ice flow. It answers five questions:

1. How deep does the annual temperature cycle penetrate, and why is the ~10–15 m temperature close to the mean annual air temperature?
2. How much does a low-conductivity snow/firn blanket insulate the ice beneath it?
3. How long does a surface warming step or trend take to reach the bed?
4. Given the geothermal flux and the thickness, is the bed frozen or at the **pressure-melting point**?
   A temperate (wet) bed allows basal sliding and meltwater; a frozen bed does not.
5. How much does ice flow (snow accumulation burying older ice) cool the bed?

## Governing equation

A 1D parabolic PDE with depth-dependent properties, z positive downward:

$$\rho(z)\,c(z)\left[\frac{\partial T}{\partial t} + w\,\frac{\partial T}{\partial z}\right] = \frac{\partial}{\partial z}\left[k(z)\,\frac{\partial T}{\partial z}\right]$$

The equation is **parabolic** (first order in time, second order in space), with or without the flow term.
Its steady state (∂T/∂t = 0) is a boundary-value problem, the elliptic counterpart.

| Symbol | Meaning | Units |
|---|---|---|
| T | temperature | °C |
| ρ, c, k | density, specific heat, thermal conductivity | kg m⁻³, J kg⁻¹ K⁻¹, W m⁻¹ K⁻¹ |
| κ = k/(ρc) | thermal diffusivity | m² s⁻¹ |
| w | downward ice velocity (0 = no flow) | m s⁻¹ |

* **Top (z = 0), Dirichlet:** $T(0,t) = T_\text{mean} + A\sin(2\pi t/P) + r\,t + \Delta T\,H(t-t_0)$:
  a seasonal cycle, a warming trend r (°C/yr), and an optional step change.
* **Bottom (z = H), Neumann:** geothermal flux, $k\,\partial T/\partial z = G$ (W m⁻²). A fixed-temperature
  (Dirichlet) bottom is also available.
* **Initial condition:** the steady-state profile for $T_\text{mean}$ and G (spin-up), a uniform temperature,
  or a linear profile from the surface to a chosen bottom temperature. In steady state the bed temperature
  is fixed by the inputs, $T_\text{bed} = T_\text{mean} + G\sum_j h_j/k_j$, so the linear option is how you start
  with a cold bed and keep the geothermal flux. The flux then warms the bed toward that steady value
  over a time of about $H^2/\kappa$.
* **Pressure-melting point:** $T_\text{pmp}(z) = -\beta P(z)$, with overburden pressure $P = g\int_0^z\rho\,dz'$ and
  β = 7.42×10⁻⁸ K Pa⁻¹.
* **Ice flow (advection, `glacier_thermal/flow.py`):** snow accumulating at rate a (m of ice per year) buries
  older ice, which moves down with $w(z) = a\,(1 - z/z_\text{bed})$ (Robin, 1955): a at the surface, 0 at a frozen
  bed, 0 in bedrock. The **Péclet number** $Pe = aH/\kappa$ compares heat carried by flow with heat spread by
  conduction. For Pe ≫ 1 cold surface ice is carried down and the bed stays cold: 1000 m of ice at −20 °C with
  G = 0.06 W m⁻² has a melting bed with no flow but a −7.9 °C bed with a = 0.3 m/yr (Pe ≈ 9).
* **Melting cap** (`melt_cap=True`; on by default in the app): ice cannot warm above $T_\text{pmp}$.
  Nodes that would exceed it are held at $T_\text{pmp}$, and the heat they would have gained melts ice instead,
  reported as metres of water equivalent (w.e.): $\text{melt} = (\rho c)\,w\,\Delta T_\text{excess}/(\rho_w L)$,
  with cell width w and latent heat L = 3.34×10⁵ J kg⁻¹. The surface value is capped at 0 °C too: when the air is
  warmer, the surface sits at 0 °C. A warm-based glacier's bed then stays at
  $T_\text{pmp}$, and the steady basal melt rate is $(G - k\,\partial T/\partial z)/(\rho_w L)$.

## Numerical method (`glacier_thermal/solver.py`)

* **Space:** conservative finite differences (finite volumes) on a uniform grid of N nodes.
  $$(\rho c)_i\frac{dT_i}{dt} = \frac{k_{i+1/2}(T_{i+1}-T_i) - k_{i-1/2}(T_i - T_{i-1})}{\Delta z^2}$$
  The face conductivity $k_{i+1/2}$ is the **harmonic mean** (series thermal resistances) of the material
  between the two nodes, so heat flux stays continuous across layer interfaces. Interfaces can fall
  anywhere; they don't need to sit on nodes. $(\rho c)_i$ is the volume average over the node's control volume.
* **Time:** the θ-method, using the two schemes taught in GPGN 436 Module 05:
  $$\left(I - \theta\Delta t\,A\right)T^{n+1} = T^n + (1-\theta)\,\Delta t\,A\,T^n + \Delta t\,s$$
  * θ = 0: **FTCS** (explicit, O(Δt, Δz²)). Stable only for Δt ≤ Δz²/(2κ); the app shows this limit live
    and lets you watch FTCS blow up beyond it.
  * θ = ½: **Crank–Nicolson** (implicit, O(Δt², Δz²)), unconditionally stable. This is the default.
* **Advection term:** $-w_i\,(T_{i+1}-T_{i-1})/2\Delta z$ (central, O(Δz²), the default) or
  $-w_i\,(T_i - T_{i-1})/\Delta z$ (upwind, O(Δz), no wiggles). Both only touch $T_{i-1}, T_i, T_{i+1}$, so the
  matrix stays tridiagonal and the θ-method and Thomas solver are unchanged. Central differences wiggle when the
  grid Péclet number $w\Delta z/\kappa > 2$; for glacier speeds (cm/yr) it is below 0.1, and the app shows it.
* **Linear solve:** the left-hand matrix is tridiagonal and is solved with the **Thomas algorithm**
  (`thomas_solve`, adapted from the course `TDMAsolver`). The app uses SciPy's `solve_banded` on the same
  matrix for speed; the two agree to ~10⁻¹³ (tested).
* **Boundary conditions:** the top Dirichlet row of A is zero, so that equation reads $T_0^{n+1} = T_\text{air}(t^{n+1})$.
  The bottom flux uses a half-cell energy balance,
  $(\rho c)\tfrac{\Delta z}{2}\tfrac{dT_{N-1}}{dt} = G - k_{N-3/2}\tfrac{T_{N-1}-T_{N-2}}{\Delta z}$.
  This is equivalent to a ghost node and is second-order accurate.
* **Melting cap:** `theta_step_capped` holds nodes at $T_\text{pmp}$ as extra Dirichlet rows inside the same
  tridiagonal solve. The leftover imbalance of each held row is the heat that melted ice. It repeats the solve
  until no node overshoots and no held node would cool (usually one or two solves). For FTCS this is
  "reset to $T_\text{pmp}$ and melt the excess". Because the cap is implicit, the basal melt rate is correct
  even for large CN time steps (tested against the analytical rate to 0.2%).
* **Steady state:** `steady_state` solves $A T + s = 0$ with the same operator and the same Thomas solver.

## Verification

[`verification.ipynb`](verification.ipynb) imports the same `glacier_thermal` package as the app and
compares it with five analytical solutions. Each test includes plots, L∞/L2 errors and refinement studies:

| Test | Analytical solution | Result |
|---|---|---|
| Periodic surface forcing, homogeneous ice | $T_\text{mean} + A e^{-z/d}\sin(\omega t - z/d)$ | O(Δz²), CN O(Δt²), FTCS O(Δt) |
| Step change at the surface | $T_0 + (T_s - T_0)\,\text{erfc}(z/2\sqrt{\kappa t})$ | O(Δz²), O(Δt²); CN oscillations at large α discussed |
| Two-layer (firn/ice) steady state with geothermal flux | piecewise linear, slope G/kⱼ | exact to round-off with the harmonic mean; an arithmetic mean gives O(Δz) error |
| Ice flow, steady advection–diffusion (Pe ≈ 1–29) | Robin (1955) erf profile | central O(Δz²), upwind O(Δz); CN transient relaxes to it |
| Melting cap, warm-based column | basal melt rate $[G - k(T_\text{pmp}-T_s)/H]/(\rho_w L)$ | exact to ~10⁻¹¹ for CN (Δt 1–36 days) and FTCS |

## Live app (GitHub Pages)

**Website:** https://kdivakarla.github.io/glacier-thermal-model/  
**Repository:** https://github.com/kdivakarla/glacier-thermal-model

The app runs entirely in your browser: the unchanged `glacier_thermal` Python package is loaded into
[Pyodide](https://pyodide.org) (Python compiled to WebAssembly) inside a **Web Worker**, so the page stays
responsive while a simulation runs. There is no backend server and nothing to install. The first visit
downloads Python, NumPy and SciPy (about 10 s); later visits use the browser cache.

### How the browser app is built

```
web/index.html, style.css, app.js   interface: inputs, scenarios, Plotly charts (UI code only)
web/worker.js                       Web Worker: loads Pyodide + numpy/scipy, then glacier_thermal/
web/bridge.py                       Python glue: JSON parameters -> run_simulation -> JSON results
web/browser-dependencies.json       pinned Pyodide version and packages (read by worker.js)
glacier_thermal/                    simulation package, copied into the site unchanged
scripts/build_site.sh               assembles the static site in _site/
.github/workflows/deploy.yml        on every push to main: run tests + example, build, deploy to Pages
```

### Browser dependencies

| Component | Version | Source |
|---|---|---|
| Pyodide (Python 3.13 in WebAssembly) | 0.28.3 | `cdn.jsdelivr.net/pyodide/v0.28.3/full/` |
| NumPy (Pyodide package) | 2.2.5 | bundled with Pyodide 0.28.3 |
| SciPy (Pyodide package) | 1.14.1 | bundled with Pyodide 0.28.3 |
| Plotly.js (charts) | 2.35.2 | `cdn.jsdelivr.net/npm/plotly.js-dist-min@2.35.2` |

The versions are pinned in `web/browser-dependencies.json` (Pyodide) and `web/index.html` (Plotly).

### Deploying it yourself

1. Push the repository to GitHub (public repository).
2. In the repository: **Settings → Pages → Source: GitHub Actions**.
3. Every push to `main` runs `.github/workflows/deploy.yml`: it installs `requirements.txt`, runs the
   tests and the working example, builds the site with `scripts/build_site.sh`, and publishes it.

### Run the browser app locally

```bash
bash scripts/build_site.sh
python3 -m http.server 8000 --directory _site     # then open http://localhost:8000
```

(A local web server is needed because browsers do not allow Web Workers from `file://` pages.)

## Installation (standalone simulation, tests and notebook)

Requires Python 3.10 or newer (tested with 3.12).

```bash
git clone https://github.com/kdivakarla/glacier-thermal-model.git
cd glacier-thermal-model
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook verification.ipynb   # optional: re-run the verification
```

## Basic usage (web app)

1. **Example scenario:** pick one of the preset scenarios (each answers a science question) or edit the inputs.
2. **Layers:** edit the table (surface first): name, kind, thickness, ρ, k and c. Add rows from the default
   material list or remove them with ✕. A `rock` layer marks the glacier bed (its top surface);
   without one, the bed is the bottom of the domain.
3. **Surface air temperature:** mean, seasonal amplitude, warming trend, and an optional step change.
4. **Bottom boundary:** geothermal flux G (typically 0.04–0.10 W m⁻²) or a fixed temperature. With a flux
   bottom, the app shows the steady-state bed temperature for the current settings and whether it is above
   the pressure-melting point. The **melting cap** checkbox (on by default) keeps ice at or below
   $T_\text{pmp}$ and computes melt; turn it off to see the uncapped heat equation.
5. **Ice flow:** accumulation rate in m of ice per year (0 = off) and central/upwind differencing. The app shows
   the Péclet number and warns if the grid Péclet number exceeds 2 with central differences.
6. **Numerics:** Δz, Δt, run length, scheme (Crank–Nicolson or FTCS) and the initial condition (steady state,
   uniform, or linear from the surface to a chosen bottom temperature, which lets you start with a cold bed).
   The FTCS stability limit updates live.
7. Press **Run simulation** (a 30-year run takes about 1 s; **Stop** cancels a long run). The outputs are:
   * the temperature profile at any saved time (slider, or **▶ Play** to animate), with layers shaded and
     $T_\text{pmp}$ overlaid; the temperature axis is fixed for the whole run;
   * a depth–time temperature map;
   * the "trumpet curve": min/max temperature over the final year;
   * bed temperature against time, with the time it first reaches $T_\text{pmp}$ (if it does), and
     cumulative basal melt below it when the bed melts. The status line gives total basal melt, the
     melt rate over the final year, and any melt inside the column.

## Working example (headless, no UI)

```bash
python examples/run_example.py
```

A 1 m snow / 14 m firn / 135 m ice column, mean air temperature −8 °C, ±12 °C seasonal cycle,
+0.1 °C/yr trend, G = 0.06 W m⁻², 30 years, CN with Δz = 0.5 m and Δt = 1 day. Expected output:

```
grid: N = 301 nodes, dz = 0.500 m, FTCS dt limit = 1.32 day
T at 15 m after 30 yr (last-year mean): -5.82 °C
annual range at 15 m over the final year: 0.04 °C
bed (150 m): T = -2.85 °C, T_pmp = -0.10 °C -> frozen bed
```

Interpretation: the 24 °C peak-to-peak seasonal swing shrinks to 0.04 °C by 15 m. At that depth the ice
records the multi-year mean air temperature, lagging the warming trend. The bed stays frozen.

The simulation API needs no UI:

```python
from glacier_thermal import make_layer, SurfaceForcing, run_simulation, SECONDS_PER_YEAR
layers = [make_layer("firn", 15), make_layer("ice", 135)]
r = run_simulation(layers, SurfaceForcing(T_mean=-8, amplitude=12), G=0.06,
                   dz=0.5, dt=86400, t_end=10 * SECONDS_PER_YEAR, scheme="CN")
r.z, r.t, r.T          # depths (m), saved times (s), temperatures T[time, depth] (°C)
```

## Tests

```bash
pytest -q
```

## Repository layout

```
glacier_thermal/      simulation package (no UI imports)
  materials.py        Layer dataclass, default property table, constants
  grid.py             grid, harmonic-mean face conductivity, pressure-melting point
  flow.py             ice-flow velocity profile, Péclet numbers
  forcing.py          surface air-temperature forcing (sinusoid + trend + step; CSV time series)
  solver.py           operator assembly, FTCS / Crank–Nicolson stepping, Thomas solver, steady state
  analytical.py       analytical solutions used for verification
web/                  browser interface + Web Worker + Python bridge (see "How the browser app is built")
scripts/build_site.sh assembles the GitHub Pages site
.github/workflows/    GitHub Actions: test, build and deploy to Pages
verification.ipynb    executed verification notebook
examples/             headless working example
tests/                pytest checks
```

## Limitations

1D vertical heat transport only. Ice flow uses the simple Robin velocity profile (linear in depth, ice-equivalent
accumulation, no faster flow in less dense firn, no horizontal flow). No strain heating, and properties do not
depend on temperature. The melting cap counts meltwater but does not drain, store or refreeze it, and the ice
column does not thin as it melts. Surface melt is not modelled (it needs a surface energy balance);
with the cap on, the surface simply stays at 0 °C while the air is warmer. See the discussion at the end of the
verification notebook.

## References

* Cuffey, K. M. & Paterson, W. S. B. (2010). *The Physics of Glaciers*, 4th ed. Elsevier. (Ch. 9, ice temperature)
* Carslaw, H. S. & Jaeger, J. C. (1959). *Conduction of Heat in Solids*, 2nd ed. Oxford. (periodic and erfc solutions)
* Robin, G. de Q. (1955). Ice movement and temperature distribution in glaciers and ice sheets.
  *Journal of Glaciology*, 2(18), 523–532. (steady advection–diffusion solution)
* Turcotte, D. L. & Schubert, G. (2014). *Geodynamics*, 3rd ed. Cambridge. (Ch. 4, heat transfer)
* GPGN 436/536 course notebooks, Module 05 *Parabolic PDEs* (J. Shragge & G. Jin, Colorado School of Mines):
  FTCS, Crank–Nicolson, von Neumann stability, `TDMAsolver`.

See [AI_USE.md](AI_USE.md) for the AI-use statement.
