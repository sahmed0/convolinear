"""Spectrogram class for time-frequency signal representations."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, cast, final

import numpy as np
import numpy.typing as npt

from ._util import frozen, limit_to_max_freq, require_finite

if TYPE_CHECKING:
    from matplotlib.axes import Axes


@final
class Spectrogram:
    """A time-frequency representation of a signal.

    Produced by ``Signal.spectrogram()``. Holds a 2-D array of magnitudes
    indexed by frequency (rows) and time (columns), together with the
    frequency and time axes that label them.

    Magnitudes use the same convention as ``Signal.fft()``: a sinusoid of
    amplitude 1 reads a magnitude of roughly 1 in the frequency bin and time
    frames where it is present.
    """

    def __init__(
        self,
        frequencies: npt.ArrayLike,
        times: npt.ArrayLike,
        magnitudes: npt.ArrayLike,
    ):
        freqs = frozen(frequencies)
        frames = frozen(times)
        mags = frozen(magnitudes)

        if len(freqs) == 0 or len(frames) == 0:
            raise ValueError(
                "Spectrogram must have at least one frequency bin and one time frame; "
                f"got {len(freqs)} frequencies and {len(frames)} frames."
            )

        expected = (len(freqs), len(frames))
        if mags.shape != expected:
            raise ValueError(
                f"magnitudes must have shape (n_frequencies, n_times) = {expected}, "
                f"got {mags.shape}"
            )
        require_finite(freqs, "Spectrogram frequencies")
        require_finite(frames, "Spectrogram times")
        require_finite(mags, "Spectrogram magnitudes")

        self._frequencies = freqs
        self._times = frames
        self._magnitudes = mags

    @property
    def frequencies(self) -> npt.NDArray[np.float64]:
        """The frequency axis in Hz (read-only)."""
        return self._frequencies

    @property
    def times(self) -> npt.NDArray[np.float64]:
        """The time axis in seconds (read-only)."""
        return self._times

    @property
    def magnitudes(self) -> npt.NDArray[np.float64]:
        """The 2-D magnitude array indexed by frequency (rows) and time (columns), read-only."""
        return self._magnitudes

    def __len__(self) -> int:
        """Number of time frames."""
        return len(self.times)

    def __repr__(self) -> str:
        return (
            f"Spectrogram(frequencies={len(self.frequencies)}, "
            f"frames={len(self.times)}, "
            f"freq_range=({self.frequencies[0]:.1f}, {self.frequencies[-1]:.1f}) Hz, "
            f"duration={self.times[-1]:.3f} s)"
        )

    @property
    def shape(self) -> tuple[int, int]:
        """Shape of the magnitude array as ``(n_frequencies, n_times)``."""
        return cast("tuple[int, int]", self.magnitudes.shape)

    def peak_frequency_over_time(self) -> npt.NDArray[np.float64]:
        """The dominant frequency (Hz) in each time frame.

        Returns an array the same length as ``times`` giving, for every frame,
        the frequency with the largest magnitude. Useful for tracking how a
        tone or formant moves over time (e.g. a chirp or a glissando).
        """
        return np.asarray(self.frequencies[np.argmax(self.magnitudes, axis=0)], dtype=np.float64)

    def plot(
        self,
        title: str | None = None,
        xlabel: str | None = None,
        ylabel: str | None = None,
        max_freq: float | None = None,
        db_scale: bool = True,
        colorbar: bool = True,
        cmap: str = "magma",
        ax: Axes | None = None,
        *,
        dynamic_range: float | None = None,
    ) -> Axes:
        """Plot the spectrogram as a heatmap. Returns the matplotlib axis.

        Args:
            title:     Plot title.
            xlabel:    X-axis label (defaults to ``"Time (s)"``).
            ylabel:    Y-axis label (defaults to ``"Frequency (Hz)"``).
            max_freq:  If set, limit the frequency axis to this value in Hz.
            db_scale:  Show magnitude in decibels (default). When ``False``,
                       a linear magnitude scale is used.
            colorbar:  Draw a colour bar alongside the plot.
            cmap:      matplotlib colormap name.
            ax:        Existing matplotlib ``Axes`` to draw on.
            dynamic_range:
                       Only values within this many dB of the loudest point get
                       a colour, and anything quieter is drawn in the darkest one.
                       This helps with noisy recordings, where the noise would
                       otherwise fill the picture. Try 80 to start. Needs
                       ``db_scale=True``. A loud band cut off with ``max_freq``
                       won't set the scale, but one hidden with ``ax.set_ylim`` will.

        Raises:
            ValueError: if ``dynamic_range`` is given with ``db_scale=False``,
                or is not a finite positive number.
        """
        import matplotlib.pyplot as plt

        if dynamic_range is not None:
            if not db_scale:
                raise ValueError(
                    "dynamic_range is measured in dB, so it needs db_scale=True. "
                    "Set db_scale=True or leave dynamic_range out."
                )
            if not math.isfinite(dynamic_range) or dynamic_range <= 0:
                raise ValueError(
                    f"dynamic_range must be a finite positive number of dB, got {dynamic_range}."
                )

        if ax is None:
            _, ax = plt.subplots(figsize=(10, 4))

        freqs, mags = limit_to_max_freq(self.frequencies, self.magnitudes, max_freq)

        if db_scale:
            # Lift near-zero values up to a floor so the log never gives -inf, then
            # convert to dB. The floor sits 120 dB below the peak. When
            # dynamic_range is more than 120, the floor moves down to match, so the
            # bottom of the range shows real values instead of floored ones.
            peak = float(np.max(mags))
            depth = 120.0 if dynamic_range is None else max(120.0, dynamic_range)
            floor = peak * 10.0 ** (-depth / 20) if peak > 0 else 1e-12
            if floor == 0:
                # A huge dynamic_range made 10 ** (-depth / 20) round to zero.
                floor = float(np.finfo(np.float64).tiny)
            values = 20 * np.log10(np.maximum(mags, floor))
            cbar_label = "Magnitude (dB)"
        else:
            values = mags
            cbar_label = "Magnitude"

        mesh = ax.pcolormesh(self.times, freqs, values, shading="auto", cmap=cmap)
        if dynamic_range is not None:
            top = float(np.max(values))
            mesh.set_clim(top - dynamic_range, top)
        ax.set_xlabel(xlabel or "Time (s)")
        ax.set_ylabel(ylabel or "Frequency (Hz)")
        ax.set_title(title or "Spectrogram")
        if colorbar:
            ax.figure.colorbar(mesh, ax=ax, label=cbar_label)
        return ax
