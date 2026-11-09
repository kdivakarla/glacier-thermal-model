"""Material layers and default thermal properties.

All quantities are SI: thickness [m], density rho [kg m^-3],
thermal conductivity k [W m^-1 K^-1], specific heat c [J kg^-1 K^-1].
"""
from dataclasses import dataclass

# Physical constants
GRAVITY = 9.81            # m s^-2
CLAUSIUS_CLAPEYRON = 7.42e-8  # K Pa^-1, pure ice (use 9.8e-8 for air-saturated ice)
LATENT_HEAT_FUSION = 3.34e5   # J kg^-1, used by the melting cap
RHO_WATER = 1000.0            # kg m^-3, to express melt as metres of water

# Allowed layer kinds. "ice" layers are where the pressure-melting point matters;
# a "rock" layer marks the glacier bed (its top surface).
KINDS = ("snow", "firn", "ice", "debris", "rock")


@dataclass
class Layer:
    """One horizontal layer in the 1D column (listed from the surface downward)."""
    name: str
    thickness: float   # m
    rho: float         # kg m^-3
    k: float           # W m^-1 K^-1
    c: float           # J kg^-1 K^-1
    kind: str = "ice"

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {self.kind!r}")
        for attr in ("thickness", "rho", "k", "c"):
            if getattr(self, attr) <= 0:
                raise ValueError(f"Layer {self.name!r}: {attr} must be positive")

    @property
    def diffusivity(self):
        """Thermal diffusivity kappa = k / (rho c)  [m^2 s^-1]."""
        return self.k / (self.rho * self.c)


# Default property table (CLAUDE.md section 3). Mid-range values where a range is given.
DEFAULT_MATERIALS = {
    "snow":    dict(rho=300.0,  k=0.25, c=2090.0, kind="snow"),
    "firn":    dict(rho=550.0,  k=0.80, c=2090.0, kind="firn"),
    "ice":     dict(rho=917.0,  k=2.10, c=2097.0, kind="ice"),
    "debris":  dict(rho=2000.0, k=1.40, c=800.0,  kind="debris"),
    "bedrock": dict(rho=2700.0, k=2.80, c=800.0,  kind="rock"),
}


def make_layer(material, thickness, name=None):
    """Build a Layer from the default table, e.g. make_layer("firn", 15.0)."""
    props = DEFAULT_MATERIALS[material]
    return Layer(name=name or material, thickness=float(thickness), **props)
