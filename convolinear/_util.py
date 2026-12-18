"""Internal helpers shared by the signal, spectral and correlation modules.

Not re-exported from ``convolinear``.
"""

from __future__ import annotations

import io
import math
import os
from typing import IO, Any

import numpy as np
import numpy.typing as npt
from scipy import signal as scipy_signal


def require_finite(values: npt.NDArray[Any], what: str, hint: str = "") -> None:
    """Raise ``ValueError`` if ``values`` holds any NaN or inf.

    Works on float and complex arrays of any dimension (``np.isfinite``
    checks both parts of a complex value). ``what`` names the array in the
    message; a non-empty ``hint`` is appended after it.
    """
    finite = np.isfinite(values)
    if finite.all():
        return
    count = int(finite.size - np.count_nonzero(finite))
    first = tuple(int(i) for i in np.argwhere(~finite)[0])
    where = first[0] if len(first) == 1 else first
    message = (
        f"{what} contains {count} non-finite value(s) (NaN or inf); the first is at index {where}."
    )
    if hint:
        message = f"{message} {hint}"
    raise ValueError(message)


def buffered(source: str | os.PathLike[str] | IO[bytes]) -> str | os.PathLike[str] | IO[bytes]:
    """Return a path unchanged, or the rest of a binary file object as a fresh ``BytesIO``.

    Some readers need a seekable stream that starts at position 0. SciPy's WAV
    and MAT readers, pyarrow and libsndfile (for FLAC) can misread a stream at
    any other position, and NumPy cannot read an unseekable one. Copying the
    data into a new ``BytesIO`` avoids both problems. The caller's stream is
    read to the end and left open.
    """
    if isinstance(source, (str, os.PathLike)):
        return source
    return io.BytesIO(source.read())


def seconds_to_samples(seconds: float, sample_rate: float) -> int:
    """Convert a time in seconds to a whole number of samples, rounding down.

    The product is floored, except that a value within floating-point noise
    of an integer snaps to it: 0.29 s at 100 Hz is 28.999999999999996 in
    binary floating point, and means 29 samples, not 28.
    """
    exact = seconds * sample_rate
    nearest = round(exact)
    if math.isclose(exact, nearest, rel_tol=1e-12, abs_tol=1e-9):
        return int(nearest)
    return math.floor(exact)


def rate_from_elapsed(elapsed: npt.NDArray[np.float64]) -> float:
    """Infer a sample rate in Hz from timestamps, rejecting non-uniform spacing.

    ``elapsed`` holds the timestamps in seconds, in row order, relative to any
    origin. The rate is the mean rate ``(n - 1) / (last - first)``. Quantised
    timestamps shift the span by at most one quantisation step, so the rate
    stays close to the true one: 10 s of 360 Hz data with millisecond
    timestamps (intervals of 3, 3, 2, 3, ... ms) reads 360.008 Hz, while the
    typical (most common) interval of 3 ms would give 333.3 Hz.

    An interval that differs from the mean by more than 50% is a
    missing or extra sample, not jitter, so it raises. The offending interval
    reported is the *worst* one, not the first: a gap inflates the mean enough
    that ordinary intervals can also cross the threshold.
    """
    n = len(elapsed)
    if n < 2:
        raise ValueError("Need at least 2 rows to infer sample rate.")
    if not np.isfinite(elapsed).all():
        raise ValueError(
            "Timestamps contain missing values (NaT or NaN). If they are at the start or end of "
            "the data, drop those rows. If they are elsewhere, dropping a row leaves a gap, so "
            "fill in the missing timestamp instead (e.g. by calling pandas' Series.interpolate() "
            "on the timestamp column). You can also pass sample_rate explicitly."
        )
    intervals = np.diff(elapsed)
    if np.any(intervals <= 0):
        raise ValueError(
            "Timestamps must be strictly increasing. Sort the data by time and drop duplicate "
            "timestamps before loading."
        )
    span = float(elapsed[-1] - elapsed[0])
    mean = span / (n - 1)
    deviation = np.abs(intervals - mean)
    bad = deviation > 0.5 * mean
    if bad.any():
        worst = int(np.argmax(deviation))
        raise ValueError(
            f"Timestamps are not uniformly spaced: {int(bad.sum())} of {len(intervals)} "
            f"intervals differ from the mean interval ({mean:g} s) by more than 50%. "
            f"The largest irregularity is {float(intervals[worst]):g} s, between rows {worst} "
            f"and {worst + 1}. This usually means missing or extra samples, and spectral "
            "results computed on such data would be wrong. Resample onto a uniform grid first "
            "(e.g. pandas' DataFrame.resample(...).interpolate()), or pass sample_rate "
            "explicitly if the rows are uniform in some other sense (e.g. trading days)."
        )
    return _without_rounding_error((n - 1) / span)


def _without_rounding_error(rate: float) -> float:
    """Return the nominal rate that ``rate`` differs from only by rounding error.

    Rounding error in the timestamps depends on the recording's length, so two
    1 kHz recordings could read 1000.0 and 1000.0000000000001 Hz. Signals with
    different rates can't be combined, so both must read 1000.0.

    A nominal rate has at most 10 significant digits. The sampling period is
    checked as well as the rate, because a period of 0.3 s is a rate of
    3.333... Hz. Any other rate, such as an estimate from timestamps with
    jitter, is returned unchanged.
    """
    if math.isinf(rate):  # duration too short: the rate overflowed, and Signal rejects inf
        return rate
    for candidate in (float(f"{rate:.10g}"), 1 / float(f"{1 / rate:.10g}")):
        if math.isclose(candidate, rate, rel_tol=1e-12):
            return candidate
    return rate


def frozen(values: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Return a read-only float64 copy of ``values`` (never aliases the input)."""
    arr = np.asarray(values, dtype=np.float64)
    if arr is values:
        # np.asarray returned the caller's own object - copy so freezing
        # doesn't mutate an array the caller still holds.
        arr = arr.copy()
    arr.flags.writeable = False
    return arr


def limit_to_max_freq(
    frequencies: npt.NDArray[np.float64],
    values: npt.NDArray[np.float64],
    max_freq: float | None,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Restrict a frequency axis (and its values) to ``<= max_freq``.

    Shared by :meth:`Spectrum.plot`, :meth:`PowerSpectrum.plot` and
    :meth:`Spectrogram.plot`. ``values`` may be 1-D (magnitude per bin) or 2-D
    (frequency x time); in both cases the boolean mask selects rows along the
    frequency axis. Returns the inputs unchanged when ``max_freq`` is ``None``.
    """
    if max_freq is None:
        return frequencies, values
    mask = frequencies <= max_freq
    return frequencies[mask], values[mask]


def top_peaks(
    frequencies: npt.NDArray[np.float64],
    values: npt.NDArray[np.float64],
    n: int,
    min_prominence: float | None,
) -> list[tuple[float, float]]:
    """Return up to ``n`` true local maxima as (frequency, value) pairs.

    Peaks come from :func:`scipy.signal.find_peaks`, ordered by descending
    value. Edge bins cannot qualify, so the list may be shorter than ``n``.
    """
    if n < 1:
        raise ValueError(f"n must be at least 1, got {n}.")
    peak_idx, _ = scipy_signal.find_peaks(values, prominence=min_prominence)
    order = np.argsort(values[peak_idx])[::-1][:n]
    top = peak_idx[order]
    return [(float(frequencies[i]), float(values[i])) for i in top]


def in_band_mask(
    frequencies: npt.NDArray[np.float64],
    low: float,
    high: float,
    subject: str,
) -> npt.NDArray[np.bool_]:
    """Return the boolean mask selecting ``[low, high]`` Hz from ``frequencies``.

    ``subject`` names the caller in the error message ("spectrum", "estimate"),
    so the two callers keep the wording they had before.
    """
    if low > high:
        raise ValueError(f"low ({low}) must not exceed high ({high}).")
    mask = (frequencies >= low) & (frequencies <= high)
    if not mask.any():
        spacing = frequencies[1] - frequencies[0] if len(frequencies) > 1 else 0
        raise ValueError(
            f"No frequency bins in [{low}, {high}] Hz. This {subject} spans "
            f"{frequencies[0]:g}-{frequencies[-1]:g} Hz with {spacing:g} Hz spacing."
        )
    return mask
