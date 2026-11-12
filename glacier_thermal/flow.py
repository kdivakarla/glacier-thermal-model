"""Vertical ice flow (advection) for the glacier column.

Snow accumulating at the surface buries older ice, so ice moves DOWN through the
column. We use the simplest profile (Robin, 1955): the downward velocity equals the
accumulation rate a at the surface, falls linearly with depth, and is zero at a
frozen bed; rock below the bed does not move:

    w(z) = a (1 - z / z_bed)   for z < z_bed,     w = 0 below        [m s^-1, + downward]

The Peclet number compares heat carried by flow with heat spread by conduction:

    Pe = a H / kappa          (Pe << 1: conduction wins;  Pe >> 1: flow wins)

The grid (cell) Peclet number  Pe_cell = |w| dz / kappa  decides whether central
differences are safe: they wiggle when Pe_cell > 2 (use upwind there).
"""
import numpy as np

from .grid import Grid


def velocity_profile(grid: Grid, accumulation):
    """Downward ice velocity w at each node [m s^-1] for an accumulation rate [m s^-1 of ice]."""
    z = grid.z
    w = accumulation * (1.0 - z / grid.z_bed)
    return np.where(z < grid.z_bed, w, 0.0)


def node_diffusivity(grid: Grid):
    """kappa at each node [m^2 s^-1], from the neighbouring face conductivities."""
    kf = grid.k_face
    k_node = np.empty(grid.N)
    k_node[1:-1] = 0.5 * (kf[:-1] + kf[1:])
    k_node[0], k_node[-1] = kf[0], kf[-1]
    return k_node / grid.rhoc


def peclet_number(grid: Grid, accumulation):
    """Column Peclet number Pe = a H_ice / kappa_ice, with kappa averaged over the moving ice."""
    moving = grid.z < grid.z_bed
    kappa = node_diffusivity(grid)[moving].mean() if moving.any() else np.nan
    return abs(accumulation) * grid.z_bed / kappa


def cell_peclet_number(grid: Grid, w):
    """Largest grid Peclet number |w| dz / kappa over the nodes."""
    return float(np.max(np.abs(w) * grid.dz / node_diffusivity(grid)))
