"""Surface air-temperature forcing T_air(t) used as the top (Dirichlet) boundary."""
from dataclasses import dataclass

import numpy as np

SECONDS_PER_DAY = 86400.0
SECONDS_PER_YEAR = 365.25 * SECONDS_PER_DAY


@dataclass
class SurfaceForcing:
    """T_air(t) = T_mean + A sin(2 pi t / P + phase) + r t + step * H(t - t_step)

    T_mean     [deg C]   mean annual air temperature
    amplitude  [deg C]   seasonal amplitude A
    period     [s]       period P (default 1 year)
    phase      [rad]     phase shift
    trend      [deg C / yr]  linear warming rate r
    step       [deg C]   size of a sudden step change
    step_time  [s]       time of the step (H is the Heaviside function)
    """
    T_mean: float = -10.0
    amplitude: float = 0.0
    period: float = SECONDS_PER_YEAR
    phase: float = 0.0
    trend: float = 0.0
    step: float = 0.0
    step_time: float = 0.0

    def __call__(self, t):
        t = np.asarray(t, dtype=float)
        T = (self.T_mean
             + self.amplitude * np.sin(2 * np.pi * t / self.period + self.phase)
             + self.trend * t / SECONDS_PER_YEAR
             + self.step * (t >= self.step_time))
        return T if T.ndim else float(T)


@dataclass
class TabulatedForcing:
    """Air temperature from a time series (e.g. a weather-station CSV), linearly interpolated.

    times [s], temps [deg C]. Held constant outside the record.
    """
    times: np.ndarray
    temps: np.ndarray

    @property
    def T_mean(self):
        return float(np.mean(self.temps))

    def __call__(self, t):
        T = np.interp(t, self.times, self.temps)
        return T if np.ndim(T) else float(T)

    @classmethod
    def from_csv(cls, path, time_unit="day"):
        """Read a 2-column CSV (time, temperature in deg C) with one header row."""
        data = np.loadtxt(path, delimiter=",", skiprows=1)
        scale = {"s": 1.0, "day": SECONDS_PER_DAY, "year": SECONDS_PER_YEAR}[time_unit]
        return cls(times=data[:, 0] * scale, temps=data[:, 1])
