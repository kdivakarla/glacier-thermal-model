"""glacier_thermal: 1D layered heat-conduction model for glaciers (no UI dependencies)."""
from .materials import DEFAULT_MATERIALS, Layer, make_layer
from .grid import Grid, build_grid, pressure_melting_point
from .forcing import SECONDS_PER_DAY, SECONDS_PER_YEAR, SurfaceForcing, TabulatedForcing
from .flow import cell_peclet_number, peclet_number, velocity_profile
from .solver import (SCHEMES, SimulationResult, explicit_dt_limit, run_simulation,
                     steady_state, thomas_solve)

__all__ = [
    "DEFAULT_MATERIALS", "Layer", "make_layer",
    "Grid", "build_grid", "pressure_melting_point",
    "SECONDS_PER_DAY", "SECONDS_PER_YEAR", "SurfaceForcing", "TabulatedForcing",
    "SCHEMES", "SimulationResult", "explicit_dt_limit", "run_simulation",
    "steady_state", "thomas_solve",
    "velocity_profile", "peclet_number", "cell_peclet_number",
]
