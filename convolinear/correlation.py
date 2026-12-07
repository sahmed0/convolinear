"""Correlation class for cross-correlation results with an explicit lag axis."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, final

import numpy as np
import numpy.typing as npt

from ._util import frozen, require_finite

if TYPE_CHECKING:
    from matplotlib.axes import Axes


@final
class Correlation:
    """A cross-correlation result: correlation values against lag in seconds.

    Produced by :meth:`Signal.correlate`. The type exists so the lag axis is
    explicit: index 0 of a full cross-correlation is not lag 0 but lag
    ``-(len(other) - 1)`` samples, and a plain Signal would hide that behind a
    time axis starting at zero.

    Lag convention: for ``a.correlate(b)``, a **positive** lag means ``a`` is
    delayed relative to ``b`` (its features arrive later); a negative lag means
    it arrives earlier.

    The stored ``lags`` and ``values`` arrays are read-only.
    """

    def __init__(self, lags: npt.ArrayLike, values: npt.ArrayLike, sample_rate: float):
        """Create a Correlation from a lag axis and correlation values.

        Args:
            lags:        The 1-D lag of each value, in seconds. Positive means
                         the first signal is delayed relative to the second.
            values:      The cross-correlation values, same shape as ``lags``.
            sample_rate: Sample rate of the signals that were correlated, in
                         Hz. Kept so a lag can be converted back to samples
                         with ``round(lag * sample_rate)``.

        Raises:
            ValueError: if ``values`` is not 1-D, the two arrays differ in
                shape, are empty, or contain non-finite values (NaN or inf),
                or ``sample_rate`` is not finite and positive.
        """
        lag_arr = frozen(lags)
        vals = frozen(values)

        if vals.ndim != 1:
            raise ValueError(f"values must be 1-D, got shape {vals.shape}.")
        if lag_arr.shape != vals.shape:
            raise ValueError(
                f"lags and values must have the same shape, got {lag_arr.shape} and {vals.shape}."
            )
        if len(vals) == 0:
            raise ValueError("Correlation must contain at least one lag.")
        require_finite(lag_arr, "Correlation lags")
        require_finite(vals, "Correlation values")
        if not math.isfinite(sample_rate) or sample_rate <= 0:
            raise ValueError(f"sample_rate must be a finite positive number, got {sample_rate}.")

        self._lags = lag_arr
        self._values = vals
        self._sample_rate = float(sample_rate)
        self._peak_index = int(np.argmax(np.abs(vals)))

    def __len__(self) -> int:
        return len(self._lags)

    def __repr__(self) -> str:
        return (
            f"Correlation(lags={len(self._lags)}, "
            f"lag_range=({self._lags[0]:g}, {self._lags[-1]:g}) s, "
            f"peak_lag={self.peak_lag:g} s)"
        )

    @property
    def lags(self) -> npt.NDArray[np.float64]:
        """The lag of each value in seconds (read-only)."""
        return self._lags

    @property
    def values(self) -> npt.NDArray[np.float64]:
        """The cross-correlation value at each lag (read-only)."""
        return self._values

    @property
    def sample_rate(self) -> float:
        """Sample rate of the signals that were correlated, in Hz."""
        return self._sample_rate

    @property
    def peak_lag(self) -> float:
        """The lag in seconds of the largest *absolute* correlation.

        The absolute value is used so that a polarity-inverted copy (common
        with acoustic and radar echoes) still gives the right lag; a plain
        maximum would pick some unrelated positive bump instead. Ties go to
        the first index.
        """
        return float(self._lags[self._peak_index])

    @property
    def peak_value(self) -> float:
        """The correlation value at :attr:`peak_lag`, with its sign.

        This is the largest *absolute* correlation. A negative value means the
        best alignment is polarity-inverted.
        """
        return float(self._values[self._peak_index])

    def plot(
        self,
        title: str | None = None,
        xlabel: str | None = None,
        ylabel: str | None = None,
        ax: Axes | None = None,
    ) -> Axes:
        """Plot the correlation against lag. Returns the matplotlib axis."""
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots(figsize=(10, 3))
        ax.plot(self._lags, self._values, linewidth=0.8)
        ax.set_xlabel(xlabel or "Lag (s)")
        ax.set_ylabel(ylabel or "Correlation")
        ax.set_title(title or "Cross-correlation")
        ax.grid(True, alpha=0.3)
        return ax
