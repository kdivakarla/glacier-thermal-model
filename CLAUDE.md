# CLAUDE.md — Glacier Thermal Model (GPGN 436/536 Final Project)

This file is the project brief for Claude Code. Read it fully before writing any code, and
re-read the **Rules** section before every major change.

**Deadline:** Sunday, Nov 29, 2026, 11:59 p.m. MT (repo link **and** GitHub Pages link submitted on Canvas).
**Final presentation:** Thu Dec 3, 2026, 1:12–1:22 p.m. (4 min demo, 4 min code + notebook, 2 min questions,
answered without AI).

## Current status (2026-11-29)

- **Submitted state is live:** repo https://github.com/kdivakarla/glacier-thermal-model (public),
  site https://kdivakarla.github.io/glacier-thermal-model/ (deployed by `.github/workflows/deploy.yml`;
  last deploy passed on commit fb1dc9c).
- Done: solver (FTCS + CN, Thomas), layers, melting cap, ice flow; 19 pytest tests; `verification.ipynb`
  executed with 5 analytical tests; browser app (Pyodide 0.28.3 in a Web Worker, Plotly); README;
  AI_USE.md (responsibility paragraph written by the student).
- Pushing needs the student's GitHub login: commit locally, then ask them to run `git push`.
- Any solver change after submission: re-run `pytest`, re-execute the notebook, rebuild/redeploy, and keep
  the README numbers in sync.
- Presentation aids (Claude Docs): 4-minute script https://claude.ai/artifact/Sof3RsGdeVCAdqhr3NE2ks,
  full walkthrough + likely questions https://claude.ai/artifact/5fMiZCuYa4TSfwcYy8U9g4.

---

## 1. Project in one paragraph

An interactive browser app (Python via Pyodide, hosted on GitHub Pages) that simulates **transient heat conduction through a
glacier ice column** (1D, vertical) in response to **surface air-temperature forcing**
(seasonal cycle + optional long-term warming trend) and **geothermal heat flux** at the bed.
The user defines a **stack of layers** (e.g., snow, firn, ice, debris, bedrock), each with its
own thickness, density, thermal conductivity, and heat capacity. The app shows how temperature
signals penetrate and are damped with depth, how layering changes that, and whether/when
the glacier bed reaches the **pressure-melting point** (cold vs. temperate/warm-based ice —
which controls basal sliding and meltwater).

**Science questions the app should help a user answer:**
1. How deep does the annual temperature cycle penetrate? (Why is ~10–15 m temperature ≈ mean
   annual air temperature?)
2. How does a low-conductivity snow/firn blanket insulate the ice beneath it?
3. How long does a step or trend in surface warming take to reach the bed of a glacier
   of a given thickness?
4. Given geothermal flux and thickness, is the bed frozen or at the melting point?

---

## 2. Governing equation (parabolic PDE)

Flux-conservative 1D heat equation with depth-dependent properties, z positive downward
from the surface (z = 0) to the bottom of the domain (z = H):

    ρ(z) c(z) ∂T/∂t = ∂/∂z [ k(z) ∂T/∂z ]        (+ optional terms, see §6)

| Symbol | Meaning | Units |
|---|---|---|
| T | temperature | °C (internally K or °C, be consistent) |
| t | time | s internally; display in days/years |
| z | depth below surface | m |
| ρ | density | kg m⁻³ |
| c | specific heat capacity | J kg⁻¹ K⁻¹ |
| k | thermal conductivity | W m⁻¹ K⁻¹ |
| κ = k/(ρc) | thermal diffusivity | m² s⁻¹ |

**Important:** use the conservative form `∂/∂z(k ∂T/∂z)`, NOT `k ∂²T/∂z²`, so heat flux is
continuous across layer interfaces. Evaluate k at cell faces using the **harmonic mean** of
neighboring nodes/cells.

### Boundary conditions
- **Top (z = 0), Dirichlet:** T(0, t) = T_air(t), with
  `T_air(t) = T_mean + A·sin(2πt/P + φ) + r·t`
  (P = 1 year default; r = warming trend in °C/yr; optionally a step change at t₀).
  Optional later: let the user upload a CSV time series of air temperature.
- **Bottom (z = H), Neumann:** geothermal flux `−k ∂T/∂z = −G` → `k ∂T/∂z |_(z=H) = G`
  (heat flowing upward into the domain; G ≈ 0.04–0.10 W m⁻²). Also offer a Dirichlet
  option (fixed bottom temperature) — needed for some verification cases.

### Initial condition
- Options: uniform temperature; linear profile; or the **steady-state profile** for the
  chosen T_mean and G (computed by the solver itself — handy for "spin-up").

### Pressure-melting point
- `T_pmp(z) = −β ρ_i g z`, with β ≈ 7.4×10⁻⁸ K Pa⁻¹ (≈ 0.0742 K/MPa; 9.8×10⁻⁸ for
  air-saturated ice). Plot T_pmp alongside the profile. MVP: just flag where T ≥ T_pmp.
  Stretch: cap T at T_pmp in ice layers and report the excess energy as melt
  (latent heat L = 3.34×10⁵ J kg⁻¹). Document clearly which one is implemented.

---

## 3. Default material properties (user-editable)

| Layer | ρ (kg m⁻³) | k (W m⁻¹ K⁻¹) | c (J kg⁻¹ K⁻¹) | Notes |
|---|---|---|---|---|
| Fresh snow | 300 | 0.2–0.3 | 2090 | strong insulator |
| Firn | 550 | 0.6–1.0 | 2090 | k rises with density |
| Glacier ice | 917 | 2.1 | 2097 | κ ≈ 1.1×10⁻⁶ m² s⁻¹ |
| Debris cover | 2000 | 1.0–1.8 | 800 | debris-covered glaciers |
| Bedrock (granite) | 2700 | 2.5–3.0 | 800 | optional, below the bed |

Sanity number for verification/interpretation: annual skin depth in ice
`d = sqrt(2κ/ω) ≈ 3.3 m` (ω = 2π/1 yr), so the annual wave is ~e⁻⁵ by ~15 m.

---

## 4. Numerical method

> **DECIDED (2026-11-04):** expose only the two schemes taught in Module 05: FTCS (θ = 0) and
> Crank–Nicolson (θ = ½, default), via one θ-method code path. No backward Euler.

- **Spatial discretization:** finite differences / finite volumes on a uniform grid of N
  nodes, conservative form with harmonic-mean face conductivities. Layer interfaces
  should fall on grid nodes or faces — document which.
- **Time stepping:** implement a **θ-method** (θ = 0 explicit FTCS, θ = 0.5 Crank–Nicolson,
  θ = 1 backward Euler) so one solver covers all three and the UI can demonstrate
  stability.
  - Explicit stability limit: `Δt ≤ min(Δz²/(2κ))`. Compute and report it; warn in the UI
    when the explicit scheme is chosen with Δt above the limit (and let the user watch it
    blow up — that's educational).
  - Implicit systems are tridiagonal: solve with `scipy.linalg.solve_banded` (or a
    hand-written Thomas algorithm, which shows the method more visibly).
- **Boundary implementation:** Dirichlet top replaces the first equation; Neumann bottom via
  a ghost node or a half-cell flux balance — document which and why.
- The course numerical method must be **visible in our code**. No wrapping of existing
  specialized heat/glacier simulators. NumPy/SciPy linear algebra is fine.

---

## 5. Verification (required — separate Jupyter notebook)

`verification.ipynb` must **import the same solver module the app uses** (no separate solver).
Save it **executed** with all plots/outputs so they render on GitHub.

For each test: describe the problem, state the analytical solution, match parameters/IC/BCs,
run, plot numerical vs. analytical, report a quantitative error (L2 and L∞), and do a
**refinement study** (error vs. Δz and vs. Δt on log-log axes with fitted slopes). Explain
agreement, discrepancies, and limitations.

1. **Periodic surface forcing in a homogeneous half-space** (core test — matches the app's
   main physics):
   `T(z,t) = T_mean + A·exp(−z/d)·sin(ωt − z/d)`, d = sqrt(2κ/ω).
   Use a domain deep enough (H ≫ d, e.g. 10d) with zero-flux bottom, and compare after
   transients die out (or start from the analytical solution at t = 0).
2. **Step change at the surface (erfc solution):**
   `T(z,t) = T₀ + (T_s − T₀)·erfc(z / (2 sqrt(κt)))` in a half-space. Good for Δt
   convergence; note the initial-time discontinuity reduces CN accuracy (discuss).
3. **Steady state, two-layer stack with geothermal flux:** piecewise-linear profile with
   slope G/kᵢ in each layer. This **verifies the layer-interface (harmonic mean) handling**
   — important because layers are the app's distinctive feature.

Expected convergence: O(Δz²) in space; O(Δt) for backward Euler / explicit, O(Δt²) for CN.
If the measured slopes differ, investigate before moving on.

---

## 6. Optional extensions (only after MVP + verification work)

- **Vertical advection** (accumulation-driven downward ice flow):
  `ρc(∂T/∂t + w ∂T/∂z) = ∂/∂z(k ∂T/∂z)`, w(z) = a·(1 − z/H) or similar. Verification:
  Robin (1955) steady-state solution. Turns the problem into advection–diffusion; mention
  Péclet number and upwinding.
- **Strain/frictional heating** as a source term at the bed.
- **CSV upload** of real air-temperature records (e.g., a weather station near a glacier).
- **2D cross-section** with user-drawn layers — much harder; do not start here.

---

## 7. Code organization (required by the assignment)

```
glacier-thermal-model/
├── glacier_thermal/            # SIMULATION package — no UI imports allowed here
│   ├── __init__.py
│   ├── materials.py            # layer dataclass + default property table (§3)
│   ├── grid.py                 # build z-grid, map layers → ρ, c, k arrays, face k (harmonic mean)
│   ├── forcing.py              # T_air(t): sinusoid + trend + step; optional CSV
│   ├── solver.py               # θ-method stepper, BCs, steady-state solver, stability check
│   └── analytical.py           # analytical solutions used in verification
├── web/                        # browser UI (HTML/CSS/JS), worker.js (Pyodide), bridge.py
├── scripts/build_site.sh       # assembles the GitHub Pages site in _site/
├── .github/workflows/deploy.yml # test + build + deploy to GitHub Pages
├── verification.ipynb          # executed, outputs saved
├── tests/test_solver.py        # quick pytest checks (energy, steady state, convergence)
├── examples/run_example.py     # headless working example + expected results
├── requirements.txt            # numpy, scipy, matplotlib, pytest, jupyter (standalone use)
├── README.md                   # problem, PDE, numerics, install, launch command, usage
└── AI_USE.md                   # which AI tools were used and how; references & external code
```

The solver must run with **zero UI dependencies**:
```python
from glacier_thermal import Layer, build_model, run_simulation
result = run_simulation(layers, forcing, G=0.06, dz=0.5, dt=86400, t_end=10*3.156e7, theta=0.5)
```
Return a plain result object (z, t, T[t, z], metadata). Use SI units internally; convert only
for display.

---

## 8. User interface (static web page, Pyodide in a Web Worker, GitHub Pages)

Interface polish carries little weight in grading — keep it clean and functional.

- **Layer editor:** an editable HTML table — add/remove rows, set
  name, thickness (m), ρ, k, c; a dropdown to fill rows from the default material table.
  (Freehand drawing of layers is a stretch goal; the table is the MVP.)
- **Forcing controls:** mean air temp (°C), seasonal amplitude (°C), warming trend (°C/yr),
  optional step change.
- **Bottom BC:** geothermal flux (W m⁻²) or fixed temperature.
- **Numerics:** Δz (m), Δt (days), run length (years), θ / scheme selector, with the explicit
  stability limit displayed live.
- **Run button** (simulation must not rerun on every slider tick for long runs).
- **Outputs (all axes labeled with units):**
  - Temperature profile T(z) at a time chosen with a slider, with T_pmp overlay and shaded layers.
  - Depth–time heat map (z vs t, colored by T).
  - "Trumpet curve": envelope of min/max T vs depth over the last year.
  - Bed temperature vs time, and time when bed reaches T_pmp (if it does).
- Local test: `bash scripts/build_site.sh && python3 -m http.server 8000 --directory _site`.
- The Panel app was removed on 2026-11-27 (the assignment now requires GitHub Pages, no server).

---

## 9. Rules for Claude Code

1. **Plan before coding.** Propose the implementation plan and confirm the numerical scheme
   with the user (§4) before writing the solver.
2. **Simulation and UI stay separate.** Nothing in `glacier_thermal/` imports UI code; it must stay Pyodide-compatible (numpy + scipy only).
3. **Explain as you go.** The student must explain every line of the solver without AI in the
   final presentation. Comment the solver with the discrete equations it implements
   (e.g., `# (ρc)_i (T_i^{n+1} − T_i^n)/Δt = θ·L(T^{n+1}) + (1−θ)·L(T^n)`), and keep
   functions short. After writing the solver, give the user a plain-language walkthrough.
4. **Build in order:** materials/grid → solver (homogeneous) → verification tests 1–2 →
   layered properties → test 3 → forcing extras → UI → README/AI_USE → extensions.
   Do not build the UI before the solver passes verification.
5. **Units everywhere:** SI internally; every plot label and widget shows units.
6. **Reproducibility:** pin versions in `requirements.txt`; test that a fresh clone +
   `pip install -r requirements.txt` + `pytest` + the site build works; re-execute and save
   `verification.ipynb` after any solver change.
7. Keep `AI_USE.md` updated with what the AI did (generation, debugging, docs) and cite
   references (e.g., Cuffey & Paterson, *The Physics of Glaciers*, 4th ed.; Carslaw & Jaeger,
   *Conduction of Heat in Solids*; any course code adapted).

---

## 10. Decisions (settled 2026-11-04)

- **Schemes:** FTCS + Crank–Nicolson only (θ-method code path); CN is the default. Thomas algorithm
  (adapted from the course TDMAsolver) for the tridiagonal solve; the app uses `solve_banded` for speed.
- **Pressure-melting point:** cap + melt implemented (`melt_cap=True`, on by default in the app, off by
  default in `run_simulation` so the verified heat equation is unchanged). Implicit cap: melting nodes are
  held at T_pmp inside the tridiagonal solve; the row imbalance is the melt (m w.e.). Tested against the
  analytical steady basal melt rate.
- **Ice flow:** implemented (`flow.py`, `accumulation=` in `run_simulation`, m/s ice equivalent).
  w = a(1 − z/z_bed), 0 in rock; central (default) or upwind differencing; verified vs Robin (1955) in
  notebook Test 4. Melting cap verified in notebook Test 5.
- **Bedrock:** optional layer (`kind="rock"`); the bed is the top of the first rock layer, else z = H.
- **Grid:** layer interfaces may fall anywhere; face k = series-resistance (harmonic) average over
  [z_i, z_{i+1}], node ρc = control-volume average. Bottom flux BC = half-cell energy balance.
- **Run length:** the solver shortens dt slightly so a whole number of steps ends exactly at t_end.
- **Distinctness:** two classmates also use 1D diffusion (permafrost; Iceland subglacial melt / GLOFs). This
  project's distinct focus is the cold vs. temperate bed of layered glaciers and ice-flow advection.
- **Browser app (2026-11-27):** the Panel app was replaced by a static site (`web/`) because the assignment
  now requires GitHub Pages + Pyodide in a Web Worker + GitHub Actions, with no server. The browser uses
  `banded_solve` (same matrix as `thomas_solve`, tested to 1e-13) for speed.
