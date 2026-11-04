"""Build the 1D depth grid and map the layer stack onto it.

Grid layout (z positive downward, uniform spacing dz):

    node:   0       1       2      ...     N-1
    z:      0      dz     2dz      ...      H
    face:       1/2     3/2    ...   N-3/2

* Temperature T_i lives on nodes.
* Conductivity lives on FACES (between nodes i and i+1): k_face[i] = k_{i+1/2}.
* Heat capacity rho*c lives on the CONTROL VOLUME of each node,
  [z_i - dz/2, z_i + dz/2] (half-cells at the top and bottom).

Layer interfaces may fall anywhere. Each property is the exact average over the
interval it represents:

* k_{i+1/2}: thermal resistances in series over [z_i, z_{i+1}]
      dz / k_{i+1/2} = sum_j  L_j / k_j        (L_j = length of layer j in the interval)
  This is the HARMONIC mean. If an interface sits midway between two nodes it reduces to
      k_{i+1/2} = 2 k_i k_{i+1} / (k_i + k_{i+1}).
  It makes the steady heat flux exactly continuous across interfaces.
* (rho c)_i: arithmetic (volume) average over the control volume, which conserves
  stored heat.
"""
from dataclasses import dataclass

import numpy as np

from .materials import CLAUSIUS_CLAPEYRON, GRAVITY


@dataclass
class Grid:
    z: np.ndarray        # (N,)   node depths [m]
    dz: float            #        node spacing [m]
    rho: np.ndarray      # (N,)   control-volume density [kg m^-3]
    rhoc: np.ndarray     # (N,)   control-volume volumetric heat capacity [J m^-3 K^-1]
    k_face: np.ndarray   # (N-1,) face conductivity k_{i+1/2} [W m^-1 K^-1]
    layers: list         #        the Layer stack used to build the grid
    interfaces: np.ndarray  # depths of layer boundaries, incl. 0 and H [m]
    z_bed: float         #        depth of the glacier bed [m] (top of rock, else H)

    @property
    def N(self):
        return self.z.size

    @property
    def H(self):
        return self.z[-1]


def layer_overlaps(layers, a, b):
    """Length [m] of each layer lying inside the depth interval [a, b]."""
    tops = np.concatenate([[0.0], np.cumsum([L.thickness for L in layers])[:-1]])
    bots = tops + np.array([L.thickness for L in layers])
    return np.clip(np.minimum(bots, b) - np.maximum(tops, a), 0.0, None)


def _face_conductivity(layers, a, b, method):
    lengths = layer_overlaps(layers, a, b)
    k = np.array([L.k for L in layers])
    if method == "harmonic":      # series resistances (physically correct)
        return (b - a) / np.sum(lengths / k)
    if method == "arithmetic":    # for comparison in verification only
        return np.sum(lengths * k) / (b - a)
    raise ValueError("method must be 'harmonic' or 'arithmetic'")


def _volume_average(layers, a, b, attr):
    lengths = layer_overlaps(layers, a, b)
    values = np.array([attr(L) for L in layers])
    return np.sum(lengths * values) / (b - a)


def build_grid(layers, dz, k_face_method="harmonic"):
    """Make a uniform grid over the layer stack.

    dz is a target spacing; it is adjusted slightly so that N - 1 cells exactly
    fill the total thickness H.
    """
    if len(layers) == 0:
        raise ValueError("need at least one layer")
    H = float(sum(L.thickness for L in layers))
    n_cells = max(2, int(round(H / dz)))
    z = np.linspace(0.0, H, n_cells + 1)
    dz = z[1] - z[0]

    # Faces between neighbouring nodes
    k_face = np.array([_face_conductivity(layers, z[i], z[i + 1], k_face_method)
                       for i in range(z.size - 1)])

    # Control volumes (half-cells at both ends)
    lo = np.clip(z - dz / 2, 0.0, H)
    hi = np.clip(z + dz / 2, 0.0, H)
    rho = np.array([_volume_average(layers, a, b, lambda L: L.rho) for a, b in zip(lo, hi)])
    rhoc = np.array([_volume_average(layers, a, b, lambda L: L.rho * L.c) for a, b in zip(lo, hi)])

    interfaces = np.concatenate([[0.0], np.cumsum([L.thickness for L in layers])])
    rock_tops = [interfaces[j] for j, L in enumerate(layers) if L.kind == "rock"]
    z_bed = min(rock_tops) if rock_tops else H

    return Grid(z=z, dz=dz, rho=rho, rhoc=rhoc, k_face=k_face, layers=list(layers),
                interfaces=interfaces, z_bed=z_bed)


def overburden_pressure(layers, z):
    """Lithostatic pressure P(z) = g * integral_0^z rho dz'  [Pa]."""
    rho = np.array([L.rho for L in layers])
    z = np.atleast_1d(z)
    return np.array([GRAVITY * np.sum(layer_overlaps(layers, 0.0, zi) * rho) for zi in z])


def pressure_melting_point(layers, z, beta=CLAUSIUS_CLAPEYRON):
    """Pressure-melting temperature T_pmp(z) = -beta * P(z)  [deg C]."""
    return -beta * overburden_pressure(layers, z)
