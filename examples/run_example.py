"""Headless working example: a 150 m cold glacier column under seasonal forcing
and a 0.1 °C/yr warming trend. Runs without the UI and prints key results.

    python examples/run_example.py            (from the repository root)

Expected output:
    grid: N = 301 nodes, dz = 0.500 m, FTCS dt limit = 1.32 day
    T at 15 m after 30 yr (last-year mean): -5.82 °C
    annual range at 15 m over the final year: 0.04 °C
    bed (150 m): T = -2.85 °C, T_pmp = -0.10 °C -> frozen bed

Interpretation: the 12 °C seasonal swing is damped to ~0.04 °C by 15 m (snow + firn skin depth
~2-3 m), so 15 m temperature tracks the multi-year MEAN air temperature, lagging the warming trend
(air mean is -5.0 °C at the end of the run). The 0.06 W/m^2 geothermal flux warms the bed to
-2.85 °C, still below the pressure-melting point, so the glacier is frozen to its bed.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from glacier_thermal import (SECONDS_PER_DAY, SECONDS_PER_YEAR, SurfaceForcing,  # noqa: E402
                             make_layer, run_simulation)

layers = [make_layer("snow", 1.0), make_layer("firn", 14.0), make_layer("ice", 135.0)]
forcing = SurfaceForcing(T_mean=-8.0, amplitude=12.0, trend=0.1)   # °C, °C, °C/yr

result = run_simulation(layers, forcing, G=0.06, dz=0.5, dt=SECONDS_PER_DAY,
                        t_end=30 * SECONDS_PER_YEAR, scheme="CN", initial="steady")

m = result.meta
print(f"grid: N = {m['N']} nodes, dz = {m['dz']:.3f} m, FTCS dt limit = "
      f"{m['dt_limit_explicit'] / SECONDS_PER_DAY:.2f} day")

last_year = result.t >= result.t[-1] - SECONDS_PER_YEAR
i15 = np.argmin(np.abs(result.z - 15.0))
print(f"T at 15 m after 30 yr (last-year mean): {result.T[last_year, i15].mean():.2f} °C")
print(f"annual range at 15 m over the final year: "
      f"{result.envelope_max[i15] - result.envelope_min[i15]:.2f} °C")

state = "temperate (at melting point)" if result.T_bed[-1] >= result.T_pmp_bed else "frozen bed"
print(f"bed ({result.z_bed:.0f} m): T = {result.T_bed[-1]:.2f} °C, "
      f"T_pmp = {result.T_pmp_bed:.2f} °C -> {state}")
