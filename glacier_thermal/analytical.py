"""Analytical solutions used to verify the solver (Carslaw & Jaeger, 1959; Turcotte & Schubert)."""
import numpy as np
from scipy.special import erf, erfc

from .grid import layer_overlaps


def skin_depth(kappa, period):
    """e-folding depth of a periodic surface signal, d = sqrt(2 kappa / omega) [m]."""
    return np.sqrt(2.0 * kappa / (2.0 * np.pi / period))


def periodic_halfspace(z, t, T_mean, amplitude, kappa, period, phase=0.0):
    """Homogeneous half-space with surface T = T_mean + A sin(omega t + phase):

    T(z, t) = T_mean + A exp(-z/d) sin(omega t + phase - z/d)
    """
    d = skin_depth(kappa, period)
    omega = 2.0 * np.pi / period
    return T_mean + amplitude * np.exp(-z / d) * np.sin(omega * t + phase - z / d)


def step_halfspace(z, t, T0, Ts, kappa):
    """Half-space at T0 whose surface is suddenly set to Ts at t = 0:

    T(z, t) = T0 + (Ts - T0) erfc( z / (2 sqrt(kappa t)) )
    """
    z = np.asarray(z, dtype=float)
    if t <= 0:
        return np.where(z == 0, Ts, T0).astype(float)
    return T0 + (Ts - T0) * erfc(z / (2.0 * np.sqrt(kappa * t)))


def steady_layered(z, layers, T_top, G):
    """Steady conduction through a layer stack with surface temperature T_top and basal
    upward heat flux G. The flux is G everywhere, so dT/dz = G / k_j in layer j:

    T(z) = T_top + G * integral_0^z dz' / k(z')     (piecewise linear)
    """
    k = np.array([L.k for L in layers])
    z = np.atleast_1d(z)
    return np.array([T_top + G * np.sum(layer_overlaps(layers, 0.0, zi) / k) for zi in z])


def robin_steady(z, H, T_s, G, k, kappa, accumulation):
    """Robin (1955): steady temperature in a uniform ice column of thickness H with
    downward velocity w(z) = a (1 - z/H), surface T = T_s and geothermal flux G at the bed.

    With zeta = H - z (height above the bed) and l = sqrt(2 kappa H / a):

        T(z) = T_s + (G/k) (sqrt(pi) l / 2) [ erf(H/l) - erf(zeta/l) ]

    For a -> 0 this becomes the straight line T_s + G z / k.
    """
    z = np.asarray(z, dtype=float)
    if accumulation == 0:
        return T_s + G * z / k
    l = np.sqrt(2.0 * kappa * H / accumulation)
    return T_s + (G / k) * (np.sqrt(np.pi) * l / 2.0) * (erf(H / l) - erf((H - z) / l))
