# AI-use statement

**Tool:** Claude Code (Anthropic, model Claude Opus 5.5), a command-line AI coding agent.

## How it was used

* **Planning:** I wrote the project brief ([CLAUDE.md](CLAUDE.md)): the problem, PDE, boundary conditions,
  required verification tests, and code organization. Claude Code checked the brief against the assignment
  PDF and against the course Module 05 notebook. It confirmed that FTCS, Crank–Nicolson and the Thomas
  algorithm were covered, and asked me to make the design decisions: which schemes to expose (CN + FTCS),
  flag-only melting for the MVP (later replaced by the melting cap), and bedrock as an optional layer.
* **Code generation:** Claude Code wrote the first versions of the `glacier_thermal` package (materials,
  grid, forcing, solver, analytical solutions), the user interface, the pytest suite, the example script, and the
  verification notebook. The solver is commented with the discrete equations it implements.
* **Debugging:** during verification the agent found and fixed a problem in the time loop: the step count
  was rounded, so runs could end slightly before `t_end`. The solver now adjusts Δt so the run ends exactly
  at `t_end`. It also redesigned the Crank–Nicolson Δt study for the step-change test so that the time
  error is separated from the space error.
* **Melting cap:** at my request the agent added the melting cap. A first version (reset to T_pmp
  after each step) spread the melt over nodes above the bed for large CN time steps. It was replaced by
  an implicit version that holds melting nodes at T_pmp inside the tridiagonal solve, and was tested against
  the analytical basal melt rate.
* **Ice flow (advection):** at my request the agent added the vertical-flow term (central and upwind
  differencing in the same tridiagonal operator), the Robin (1955) analytical solution, tests, and notebook
  Tests 4–5 (Robin profile with refinement study; melting-cap basal melt rate).
* **Browser app and deployment:** when the assignment changed to require GitHub Pages with Pyodide in a
  Web Worker, the agent replaced the original Panel (server-based) interface with a static web page
  (`web/`: HTML/CSS/JavaScript, Plotly charts, `worker.js`, and the `bridge.py` glue), the site build
  script, and the GitHub Actions deployment workflow. The `glacier_thermal` simulation package is used
  unchanged. The agent tested every preset scenario in Chrome against the Python results.
* **Documentation:** first drafts of the README, the notebook text, and this file.

## My responsibility

I reviewed the generated simulation code, checked the physics and the discretization against the course
material, and ran the verification. I can explain the solver, boundary conditions, and results without AI
assistance, as the course requires. *(Update this section as you review each module.)*

## External code and references

* `thomas_solve` in `glacier_thermal/solver.py` is adapted from the course `TDMAsolver`
  (J. Shragge, GPGN 436 Module 05, Colorado School of Mines).
* The θ-method, FTCS, Crank–Nicolson, and von Neumann stability follow the GPGN 436/536 Module 05 notes.
* Analytical solutions: Carslaw & Jaeger (1959), *Conduction of Heat in Solids*; Robin (1955), *J. Glaciol.* 2(18); Turcotte & Schubert (2014),
  *Geodynamics*.
* Glacier thermal properties and the pressure-melting point: Cuffey & Paterson (2010), *The Physics of Glaciers*, 4th ed.
* Libraries: NumPy, SciPy (`solve_banded`, `erf`, `erfc`), Matplotlib (notebook), Pyodide (Python in the
  browser), Plotly.js (browser charts).
