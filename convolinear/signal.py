"""Core Signal class for time-domain signal manipulation."""

from __future__ import annotations

import io
import math
import numbers
import os
import warnings
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import IO, TYPE_CHECKING, Any, ClassVar, Literal, TypeGuard, cast, final

import numpy as np
import numpy.typing as npt
from scipy import signal as scipy_signal
from scipy.io import loadmat, wavfile

from ._util import buffered, rate_from_elapsed, require_finite, seconds_to_samples
from .correlation import Correlation

WindowName = Literal["hann", "hamming", "blackman", "bartlett"]
ConvolveMode = Literal["full", "same", "valid"]

_NON_FINITE_HINT = (
    "NaN usually marks missing samples: drop or interpolate them first (for pandas data, "
    "Series.dropna() or Series.interpolate()). inf usually means an overflow upstream."
)


def _is_real_scalar(value: object) -> TypeGuard[numbers.Real]:
    """Whether ``value`` is a real number that Signal's operators and ``gain()`` accept.

    Accepts Python and NumPy ints and floats. Rejects bools, because
    ``sig * True`` is almost certainly a mistake. Also rejects complex numbers
    and arrays, including 0-d arrays.
    """
    return isinstance(value, numbers.Real) and not isinstance(value, bool)


@final
@dataclass(frozen=True)
class PeakResult:
    """The peaks found by :meth:`Signal.find_peaks`.

    Holds two parallel arrays - the ``times`` (in seconds) at which peaks
    occur and their ``heights`` (the signal amplitude at each peak), both in
    ascending time order.

    Unpacks as ``times, heights = sig.find_peaks(...)`` and reports the number
    of peaks via ``len(result)``.
    """

    times: npt.NDArray[np.float64]
    heights: npt.NDArray[np.float64]

    def __iter__(self) -> Iterator[npt.NDArray[np.float64]]:
        yield self.times
        yield self.heights

    def __len__(self) -> int:
        return len(self.times)


# imports Spectrum/Spectrogram only at type-check time so fft()/spectrogram()
# don't create a circular import
if TYPE_CHECKING:
    import pandas as pd
    from matplotlib.axes import Axes

    from .power_spectrum import PowerSpectrum
    from .spectrogram import Spectrogram
    from .spectrum import Spectrum


@final
class Signal:
    """A time-domain signal: an array of samples with a known sample rate.

    Signals are immutable. Each transformation returns a new Signal,
    allowing fluent method chaining:

        Signal.from_wav("audio.wav").normalize().bandpass(300, 3000).plot()

    Operators: ``a + b`` mixes two signals, ``sig * 2`` (or ``2 * sig``)
    scales by a number, and ``sum(signals)`` mixes a list of them.
    ``a == b`` is ``True`` only if the sample rates and all samples are
    identical. Signals can't be used as dict keys or set members.

    The public classes are not designed to be subclassed. To add behaviour,
    write functions that take a Signal, or wrap one in your own class.
    """

    def __init__(self, data: npt.ArrayLike, sample_rate: float):
        """Create a Signal from a 1-D array of samples and a sample rate in Hz.

        Args:
            data:        A 1-D array of samples (mono). The array is copied and
                         frozen, so the Signal is immutable and never aliases a
                         caller-owned array.
            sample_rate: Samples per second. A float that may be fractional or
                         below 1 Hz - e.g. ``1 / 86400`` for daily data.

        Raises:
            ValueError: if ``data`` is not 1-D, is empty, contains non-finite
                values (NaN or inf), or ``sample_rate`` is not finite and
                positive.
        """
        arr = np.asarray(data, dtype=np.float64)
        if arr is data:
            # np.asarray returned the caller's own object (already float64) -
            # copy so freezing doesn't mutate an array the caller still holds.
            arr = arr.copy()

        if arr.ndim != 1:
            raise ValueError(
                f"Signal data must be 1-D (mono), got shape {arr.shape}. "
                "For stereo, take a single channel."
            )
        if arr.size == 0:
            raise ValueError("Signal must contain at least one sample; got an empty array.")
        require_finite(arr, "Signal data", _NON_FINITE_HINT)

        self._sample_rate = float(sample_rate)
        if not math.isfinite(self._sample_rate) or self._sample_rate <= 0:
            raise ValueError(f"Sample rate must be a finite positive number, got {sample_rate}.")

        arr.flags.writeable = False
        self._data = arr

    @property
    def data(self) -> npt.NDArray[np.float64]:
        """The signal's samples as a read-only 1-D array.

        Writing to the returned array raises ``ValueError``; use
        :meth:`to_numpy` (which copies by default) for a writable array.
        """
        return self._data

    @property
    def sample_rate(self) -> float:
        """The sample rate in Hz (read-only)."""
        return self._sample_rate

    # --- Constructors ---

    @classmethod
    def from_wav(cls, path: str | os.PathLike[str] | IO[bytes]) -> Signal:
        """Load a signal from a WAV file. Stereo files are converted to mono.

        Integer PCM is scaled into [-1, 1): 8-bit unsigned (offset binary) and
        16-, 24- and 32-bit signed. Float WAVs (32- and 64-bit) load as stored,
        so samples outside [-1, 1] are kept.

        Args:
            path: Path to the WAV file, or a binary file object such as
                  ``io.BytesIO``. A file object is read from its current
                  position to the end and left open.

        Example::

            # A WAV held in memory, e.g. from a web upload
            sig = Signal.from_wav(io.BytesIO(wav_bytes))
        """
        sample_rate, raw = wavfile.read(buffered(path))
        original_dtype = raw.dtype
        data = raw.astype(np.float64)
        if data.ndim > 1:
            data = data.mean(axis=1)  # average channels to mono
        if np.issubdtype(original_dtype, np.unsignedinteger):
            # 8-bit WAV is unsigned offset-binary: silence = 128, full scale = [0, 255].
            info = np.iinfo(original_dtype)
            half = (info.max + 1) / 2.0
            data = (data - half) / half
        elif np.issubdtype(original_dtype, np.integer):
            # Divide by |min| (e.g. 32768), not max (32767): maps the full int range
            # into [-1, 1) exactly, instead of pushing the minimum below -1.
            data = data / -float(np.iinfo(original_dtype).min)
        return cls(data, sample_rate)

    @classmethod
    def from_audio(cls, path: str | os.PathLike[str] | IO[bytes]) -> Signal:
        """Load a signal from an audio file (WAV, FLAC, MP3, OGG, and others).

        Args:
            path: Path to the audio file, or a binary file object such as
                  ``io.BytesIO``. A file object is read from its current
                  position to the end and left open. Its format is detected
                  from its contents.
        """
        try:
            import soundfile as sf
        except ImportError:
            raise ImportError(
                "from_audio() requires the 'soundfile' package. "
                "Install it with: pip install soundfile. "
                "MP3 support additionally depends on libsndfile being compiled "
                "with MP3 support."
            ) from None
        data, sample_rate = sf.read(buffered(path))
        data = data.astype(np.float64)
        if data.ndim > 1:
            data = data.mean(axis=1)
        return cls(data, sample_rate)

    @classmethod
    def _rate_from_dataframe(
        cls,
        df: pd.DataFrame,
        time_column: str | None,
        sample_rate: float | None,
    ) -> float:
        """Shared logic for inferring sample rate from Dataframe time column."""

        import pandas as pd

        if sample_rate is not None:
            return sample_rate

        if time_column is None:
            raise ValueError(
                "You must provide either a 'time_column' (so the sample rate "
                "can be inferred) or an explicit 'sample_rate'."
            )

        if time_column not in df.columns:
            available = ", ".join(df.columns.tolist())
            raise ValueError(
                f"Time column '{time_column}' not found. Available columns: {available}"
            )

        times = df[time_column]
        # Check the length first: times.iloc[0] below fails on an empty frame.
        if len(times) < 2:
            raise ValueError("Need at least 2 rows to infer sample rate.")

        # Handle datetime strings by converting to seconds since the first sample.
        # NOTE: Check for object/string dtypes rather than using np.issubdtype, which
        # is incompatible with newer pandas StringDtype.
        is_numeric = pd.api.types.is_numeric_dtype(times)
        if not is_numeric:
            times = pd.to_datetime(times)
            elapsed = (times - times.iloc[0]).dt.total_seconds()
        else:
            elapsed = times - times.iloc[0]

        return rate_from_elapsed(np.asarray(elapsed, dtype=np.float64))

    @classmethod
    def from_csv(
        cls,
        path: str | os.PathLike[str] | IO[bytes] | IO[str],
        value_column: str,
        time_column: str | None = None,
        sample_rate: float | None = None,
        **pandas_kwargs: Any,
    ) -> Signal:
        """Load a signal from a CSV file.

        You must provide either a ``time_column`` (and the sample rate will be
        inferred from it) or an explicit ``sample_rate``. If you provide both,
        the explicit ``sample_rate`` takes precedence.

        When the rate is inferred, it is the mean rate ``(rows - 1) / (last - first)``,
        so the timestamps must be uniformly spaced. Jitter and timestamp rounding are
        fine, but an interval that differs from the mean by more than 50% (a missing
        or extra sample) raises ``ValueError``. Pass ``sample_rate`` to skip inference.

        Args:
            path:           Path to the CSV file, or a file object (binary or
                            text) such as ``io.BytesIO`` or ``io.StringIO``. A
                            file object is read from its current position and
                            left open.
            value_column:   Name of the column containing the signal values.
            time_column:    Name of the column containing timestamps. Can be
                            numeric seconds or a datetime string - both are
                            handled automatically.
            sample_rate:    Samples per second (a float; fractional and sub-1 Hz
                            rates are supported). Required if ``time_column`` is
                            not provided.
            **pandas_kwargs: Extra keyword arguments forwarded to
                            ``pandas.read_csv`` (e.g. ``sep``, ``skiprows``).

        Example::

            # CSV with a numeric time column - sample rate inferred
            Signal.from_csv("sensor.csv", value_column="voltage", time_column="t_s")

            # CSV with no time column - sample rate provided explicitly
            Signal.from_csv("samples.csv", value_column="pressure", sample_rate=500)

            # CSV with ISO datetime timestamps
            Signal.from_csv("log.csv", value_column="temp", time_column="timestamp")

            # CSV held in memory, e.g. from a web upload
            Signal.from_csv(io.BytesIO(csv_bytes), value_column="voltage", sample_rate=500)

        Raises:
            ValueError: if a column is not found, neither ``time_column`` nor
                ``sample_rate`` is given, the values contain NaN or inf, or the
                rate is inferred and the timestamps are fewer than 2 rows, contain
                missing values, are not strictly increasing, or are not uniformly
                spaced.
        """
        try:
            import pandas as pd
        except ImportError:
            raise ImportError(
                "Reading CSV files requires pandas. Install it with: pip install pandas "
            ) from None

        df = pd.read_csv(path, **pandas_kwargs)

        if value_column not in df.columns:
            available = ", ".join(df.columns.tolist())
            raise ValueError(f"Column '{value_column}' not found. Available columns: {available}")

        data = df[value_column].to_numpy(dtype=np.float64)

        rate = cls._rate_from_dataframe(df, time_column, sample_rate)
        return cls(data, rate)

    @classmethod
    def from_parquet(
        cls,
        path: str | os.PathLike[str] | IO[bytes],
        value_column: str,
        time_column: str | None = None,
        sample_rate: float | None = None,
        **pandas_kwargs: Any,
    ) -> Signal:
        """Load a signal from a Parquet file.

        You must provide either a ``time_column`` (and the sample rate will be
        inferred from it) or an explicit ``sample_rate``. If you provide both,
        the explicit ``sample_rate`` takes precedence.

        When the rate is inferred, it is the mean rate ``(rows - 1) / (last - first)``,
        so the timestamps must be uniformly spaced. Jitter and timestamp rounding are
        fine, but an interval that differs from the mean by more than 50% (a missing
        or extra sample) raises ``ValueError``. Pass ``sample_rate`` to skip inference.

        Args:
            path:           Path to the parquet file, or a binary file object
                            such as ``io.BytesIO``. A file object is read from
                            its current position to the end and left open.
                            The whole stream is read into memory, even when
                            a ``columns`` keyword selects only some of it.
            value_column:   Name of the column containing the signal values.
            time_column:    Name of the column containing timestamps. Can be
                            numeric seconds or a datetime string - both are
                            handled automatically.
            sample_rate:    Samples per second (a float; fractional and sub-1 Hz
                            rates are supported). Required if ``time_column`` is
                            not provided.
            **pandas_kwargs: Extra keyword arguments forwarded to
                            ``pandas.read_parquet`` (e.g. ``columns``, ``filters``).

        Example::

            # Parquet with a numeric time column - sample rate inferred
            Signal.from_parquet("sensor.parquet", value_column="voltage", time_column="t_s")

            # Parquet with no time column - sample rate provided explicitly
            Signal.from_parquet("samples.parquet", value_column="pressure", sample_rate=500)

            # Parquet with ISO datetime timestamps
            Signal.from_parquet("log.parquet", value_column="temp", time_column="timestamp")

        Raises:
            ValueError: if a column is not found, neither ``time_column`` nor
                ``sample_rate`` is given, the values contain NaN or inf, or the
                rate is inferred and the timestamps are fewer than 2 rows, contain
                missing values, are not strictly increasing, or are not uniformly
                spaced.
        """
        try:
            import pandas as pd
        except ImportError:
            raise ImportError(
                "Reading parquet files requires pandas and pyarrow. "
                "Install them with: pip install pandas pyarrow "
            ) from None

        df = pd.read_parquet(buffered(path), **pandas_kwargs)

        if value_column not in df.columns:
            available = ", ".join(df.columns.tolist())
            raise ValueError(f"Column '{value_column}' not found. Available columns: {available}")

        data = df[value_column].to_numpy(dtype=np.float64)

        rate = cls._rate_from_dataframe(df, time_column, sample_rate)
        return cls(data, rate)

    @classmethod
    def from_numpy(
        cls,
        array: npt.NDArray[np.float64] | str | os.PathLike[str] | IO[bytes],
        sample_rate: float,
        column: int | None = None,
    ) -> Signal:
        """Load a signal from a NumPy array or a .npy / .npz file.

        Args:
            array:       A 1D NumPy array of samples, a path string to a
                         .npy or .npz file, or a binary file object holding
                         either, such as ``io.BytesIO``. A file object is read
                         from its current position to the end and left open.
                         The format (.npy or .npz) is detected from its
                         contents.
            sample_rate: Samples per second (a float; fractional and sub-1 Hz
                         rates are supported).
            column:      If ``array`` is 2D (multiple channels), which column
                         index to use. Defaults to None (resolved to 0 for 2D arrays).

        Example::

            # From an array already in memory
            Signal.from_numpy(my_array, sample_rate=1000)

            # From a saved .npy file
            Signal.from_numpy("data.npy", sample_rate=500)

            # From a .npz archive - first array is used by default
            Signal.from_numpy("data.npz", sample_rate=500)

            # From .npy or .npz bytes held in memory, e.g. from a web upload
            Signal.from_numpy(io.BytesIO(npy_bytes), sample_rate=500)

            # Multi-channel array - pick channel 1
            Signal.from_numpy(multichannel_array, sample_rate=1000, column=1)
        """
        if isinstance(array, (str, os.PathLike)):
            path = os.fspath(array)
            if path.endswith(".npz"):
                archive = np.load(path)
                keys = list(archive.keys())
                if not keys:
                    raise ValueError(
                        f".npz archive '{path}' contains no arrays. "
                        "Save at least one array into it, e.g. np.savez(file, data=arr)."
                    )
                array = archive[keys[0]]
            else:
                array = np.load(path)
        elif (
            not isinstance(array, np.ndarray)
            and not hasattr(array, "__array__")
            and callable(getattr(array, "read", None))
        ):
            # A file object has a callable read() and no __array__. pandas exposes labels
            # as attributes, so a Series or DataFrame with a label named "read" also has
            # a `read` attribute. The __array__ check makes sure it loads as an array.
            loaded = np.load(buffered(array))
            if isinstance(loaded, np.lib.npyio.NpzFile):
                keys = list(loaded.keys())
                if not keys:
                    raise ValueError(
                        ".npz archive contains no arrays. "
                        "Save at least one array into it, e.g. np.savez(file, data=arr)."
                    )
                array = loaded[keys[0]]
            else:
                array = loaded

        array = np.asarray(array, dtype=np.float64)

        if array.ndim == 2:
            col = column if column is not None else 0
            if col >= array.shape[1]:
                raise ValueError(
                    f"Column index {col} is out of range for array with {array.shape[1]} columns."
                )
            array = array[:, col]
        elif array.ndim != 1:
            raise ValueError(f"Array must be 1D or 2D, got shape {array.shape}.")

        return cls(array, sample_rate)

    @classmethod
    def from_pandas(
        cls,
        series_or_df: pd.Series[float] | pd.DataFrame,
        sample_rate: float | None = None,
        column: str | None = None,
    ) -> Signal:
        """Load a signal from a pandas Series or DataFrame.

        For a Series, values are used directly.
        For a DataFrame, ``column`` specifies which column to use.

        If the Series or DataFrame index is a DatetimeIndex or a numeric index
        representing seconds, the sample rate will be inferred automatically.
        An explicit ``sample_rate`` always takes precedence.

        When the rate is inferred, it is the mean rate ``(rows - 1) / (last - first)``,
        so the timestamps must be uniformly spaced. Jitter and timestamp rounding are
        fine, but an interval that differs from the mean by more than 50% (a missing
        or extra sample) raises ``ValueError``. Pass ``sample_rate`` to skip inference.

        Args:
            series_or_df: A ``pandas.Series`` or ``pandas.DataFrame``.
            sample_rate:  Samples per second (a float; fractional and sub-1 Hz
                          rates are supported). Inferred from the index if absent.
            column:       Column name to use when passing a DataFrame.

        Example::

            import pandas as pd

            # From a Series
            Signal.from_pandas(df["voltage"], sample_rate=1000)

            # From a DataFrame - column name required
            Signal.from_pandas(df, column="voltage", sample_rate=1000)

            # With a DatetimeIndex - sample rate inferred automatically
            Signal.from_pandas(df["voltage"])

        Raises:
            ValueError: if ``column`` is missing or not found, the values contain
                NaN or inf, the index cannot give a rate, or the rate is inferred
                and the index has fewer than 2 rows, contains missing values, is
                not strictly increasing, or is not uniformly spaced.
        """
        try:
            import pandas as pd
        except ImportError:
            raise ImportError(
                "from_pandas requires pandas. Install it with: pip install pandas"
            ) from None

        if isinstance(series_or_df, pd.DataFrame):
            if column is None:
                raise ValueError(
                    "When passing a DataFrame you must specify 'column', "
                    "e.g. Signal.from_pandas(df, column='voltage')."
                )
            if column not in series_or_df.columns:
                available = ", ".join(series_or_df.columns.tolist())
                raise ValueError(f"Column '{column}' not found. Available: {available}")
            series = series_or_df[column]
        elif isinstance(series_or_df, pd.Series):
            series = series_or_df
        else:
            raise TypeError(
                f"Expected a pandas Series or DataFrame, got {type(series_or_df).__name__}."
            )

        data = series.to_numpy(dtype=np.float64)

        if sample_rate is not None:
            return cls(data, sample_rate)

        # Try to infer sample rate from the index
        index = series.index
        # The DatetimeIndex and numeric branches below both check the length first,
        # because index[0] and values[0] fail on an empty index.
        if isinstance(index, pd.DatetimeIndex):
            if len(index) < 2:
                raise ValueError("Need at least 2 rows to infer sample rate.")
            elapsed = (index - index[0]).total_seconds().to_numpy(dtype=np.float64)
            return cls(data, rate_from_elapsed(elapsed))

        if pd.api.types.is_numeric_dtype(index):
            if len(index) < 2:
                raise ValueError("Need at least 2 rows to infer sample rate.")
            values = index.to_numpy(dtype=np.float64)
            return cls(data, rate_from_elapsed(values - values[0]))

        raise ValueError(
            "Could not infer sample rate from index. Please provide an explicit 'sample_rate'."
        )

    @classmethod
    def from_matlab(
        cls,
        path: str | os.PathLike[str] | IO[bytes],
        variable: str | None = None,
        sample_rate_variable: str | None = None,
        sample_rate: float | None = None,
        column: int | None = None,
    ) -> Signal:
        """Load a signal from a MATLAB .mat file.

        Supports MATLAB files up to v7.2 (the large majority of .mat files).
        Files saved with ``-v7.3`` are HDF5 under the hood and are not
        supported.

        Args:
            path:                  Path to the .mat file, or a binary file
                                   object such as ``io.BytesIO``. A file object
                                   is read from its current position to the
                                   end and left open.
            variable:              Name of the variable to load. If the file
                                   contains only one numeric variable, it is
                                   selected automatically.
            sample_rate_variable:  Name of a scalar variable in the file that
                                   holds the sample rate (e.g. ``"fs"`` or
                                   ``"Fs"``). Common in MATLAB workspaces.
            sample_rate:           Explicit sample rate (a float; fractional and
                                   sub-1 Hz rates are supported). Takes precedence
                                   over ``sample_rate_variable``.
            column:                For multi-column arrays, which column index
                                   to use. Defaults to 0.

        Example::

            # MATLAB file with one signal array and a sample rate variable
            Signal.from_matlab("eeg.mat", variable="eeg", sample_rate_variable="Fs")

            # Explicit sample rate
            Signal.from_matlab("data.mat", variable="accel_x", sample_rate=2048)

            # Auto-detect the only numeric variable in the file
            Signal.from_matlab("simple.mat", sample_rate=100)
        """
        mat = loadmat(buffered(path))

        # Filter out metadata keys that loadmat injects starting with '__'
        data_keys = [k for k in mat.keys() if not k.startswith("__")]

        # Resolve sample rate: explicit arg > variable in file > error
        if sample_rate is None:
            if sample_rate_variable is not None:
                if sample_rate_variable not in mat:
                    raise ValueError(
                        f"Sample rate variable '{sample_rate_variable}' not found. "
                        f"Available variables: {', '.join(data_keys)}"
                    )
                sample_rate = float(np.asarray(mat[sample_rate_variable]).flat[0])
            else:
                raise ValueError(
                    "Provide either 'sample_rate' or 'sample_rate_variable' "
                    "(the name of the variable in the .mat file that holds the "
                    "sample rate, e.g. sample_rate_variable='Fs')."
                )

        # Resolve which variable holds the signal
        if variable is not None:
            if variable not in mat:
                raise ValueError(
                    f"Variable '{variable}' not found. Available variables: {', '.join(data_keys)}"
                )
            array = np.asarray(mat[variable], dtype=np.float64).squeeze()
        else:
            # Auto-detect: find numeric arrays (exclude scalars / sample rate)
            numeric_keys = [
                k for k in data_keys if isinstance(mat[k], np.ndarray) and mat[k].size > 1
            ]
            if len(numeric_keys) == 0:
                raise ValueError(
                    "No numeric array variables found in the .mat file. "
                    f"Available variables: {', '.join(data_keys)}"
                )
            if len(numeric_keys) > 1:
                raise ValueError(
                    f"Multiple numeric variables found: {', '.join(numeric_keys)}. "
                    "Specify which one to use with the 'variable' argument."
                )
            array = np.asarray(mat[numeric_keys[0]], dtype=np.float64).squeeze()

        # Handle multi-column arrays (e.g. multi-channel (stereo) recordings)
        if array.ndim == 2:
            col = column if column is not None else 0
            if col >= array.shape[1]:
                raise ValueError(
                    f"Column index {col} is out of range for array with {array.shape[1]} columns."
                )
            array = array[:, col]
        elif array.ndim != 1:
            raise ValueError(
                f"Expected a 1D or 2D array from the .mat file, got shape {array.shape}."
            )

        return cls(array, sample_rate)

    @classmethod
    def from_function(
        cls,
        func: Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]],
        duration: float,
        sample_rate: float = 44100.0,
    ) -> Signal:
        """Generate a signal by sampling a function of time.

        ``sample_rate`` is a float (fractional and sub-1 Hz rates are supported).
        ``duration * sample_rate`` must round to at least one sample, otherwise
        the resulting empty signal is rejected at construction.

        Example::
            sine = Signal.from_function(lambda t: np.sin(2*np.pi*440*t), duration=1.0)
        """
        n_samples = round(duration * sample_rate)
        t = np.arange(n_samples) / sample_rate
        data = func(t)
        return cls(data, sample_rate)

    @classmethod
    def sine(
        cls,
        frequency: float,
        duration: float,
        sample_rate: float = 44100.0,
        amplitude: float = 1.0,
        phase: float = 0.0,
    ) -> Signal:
        """Generate a pure sine wave. Convenience constructor."""
        return cls.from_function(
            lambda t: amplitude * np.sin(2 * np.pi * frequency * t + phase),
            duration,
            sample_rate,
        )

    @classmethod
    def noise(
        cls,
        duration: float,
        sample_rate: float = 44100.0,
        amplitude: float = 1.0,
        seed: int | None = None,
    ) -> Signal:
        """Generate white noise. Convenience constructor."""
        rng = np.random.default_rng(seed)
        n_samples = round(duration * sample_rate)
        return cls(amplitude * rng.standard_normal(n_samples), sample_rate)

    # --- Properties ---

    @property
    def duration(self) -> float:
        """Length of the signal in seconds."""
        return len(self.data) / self.sample_rate

    @property
    def time_axis(self) -> npt.NDArray[np.float64]:
        """Array of time values for each sample, in seconds."""
        return np.arange(len(self.data)) / self.sample_rate

    @property
    def rms(self) -> float:
        """Root mean square amplitude - a measure of average signal energy.

        A full-scale sine wave (amplitude 1.0) has an RMS of 1/√2 ≈ 0.707.
        """
        return float(np.sqrt(np.mean(self.data**2)))

    @property
    def rms_db(self) -> float:
        """RMS amplitude in dBFS (decibels relative to full scale).

        Returns ``-inf`` for a silent signal.
        """
        r = self.rms
        return float("-inf") if r == 0.0 else float(20 * np.log10(r))

    @property
    def power(self) -> float:
        """Mean square power - the average of the squared samples.

        This is the square of :attr:`rms`. A full-scale sine wave
        (amplitude 1.0) has a power of 0.5.
        """
        return float(np.mean(self.data**2))

    @property
    def power_db(self) -> float:
        """Mean square power in decibels (relative to full scale).

        Equal to :attr:`rms_db`, since power is the square of RMS.
        Returns ``-inf`` for a silent signal.
        """
        p = self.power
        return float("-inf") if p == 0.0 else float(10 * np.log10(p))

    @property
    def peak_db(self) -> float:
        """Peak absolute amplitude in dBFS.

        Returns ``-inf`` for a silent signal.
        """
        p = float(np.max(np.abs(self.data)))
        return float("-inf") if p == 0.0 else float(20 * np.log10(p))

    def __len__(self) -> int:
        return len(self.data)

    def __repr__(self) -> str:
        return (
            f"Signal(samples={len(self.data)}, "
            f"sample_rate={self.sample_rate:g} Hz, "
            f"duration={self.duration:.3f} s)"
        )

    # --- Transformations (each returns a new Signal) ---

    def normalize(self) -> Signal:
        """Scale the signal so its peak absolute value is 1.0."""
        peak = np.max(np.abs(self.data))
        if peak == 0:
            return Signal(self.data.copy(), self.sample_rate)
        return Signal(self.data / peak, self.sample_rate)

    def trim(self, start: float = 0.0, end: float | None = None) -> Signal:
        """Cut the signal to a time range, in seconds.

        ``end`` beyond the signal's duration is capped at the end of the signal.
        Times are converted to sample indices by rounding down, and a time
        within floating-point noise of a sample boundary counts as that
        boundary.

        Raises:
            ValueError: if ``start`` is negative, ``end`` is before ``start``,
                or the selected range contains no samples.
        """
        if start < 0:
            raise ValueError(f"trim start must be non-negative, got {start}.")
        if end is not None and end < start:
            raise ValueError(f"trim end ({end}) must not be before start ({start}).")
        start_idx = seconds_to_samples(start, self.sample_rate)
        end_idx = seconds_to_samples(end, self.sample_rate) if end is not None else len(self.data)
        end_idx = min(end_idx, len(self.data))
        if start_idx >= end_idx:
            raise ValueError(
                f"trim range [{start}, {end}) selects no samples from a signal of "
                f"duration {self.duration:.6g} s."
            )
        return Signal(self.data[start_idx:end_idx], self.sample_rate)

    def gain(self, factor: float) -> Signal:
        """Multiply the signal by a constant (in linear scale).

        Raises:
            TypeError: if ``factor`` is a bool or is not a real number (a
                complex number or an array, for example).
            ValueError: if ``factor`` is NaN or infinite.
        """
        # Without this check, math.isfinite would accept a NumPy complex scalar with only a
        # ComplexWarning. The product would then be complex, and the constructor's float
        # conversion would silently drop the imaginary part. Bools and arrays are rejected
        # to match the * operator.
        if not _is_real_scalar(factor):
            hint = (
                " To scale by a per-sample envelope, use Signal(sig.data * env, sig.sample_rate)."
                if isinstance(factor, np.ndarray)
                else ""
            )
            raise TypeError(
                "Gain factor must be a real number (an int or a float, not a bool); "
                f"got {type(factor).__name__}.{hint}"
            )
        # checked here so the error names the factor; otherwise the constructor's
        # non-finite check fires with a hint about missing samples
        if not math.isfinite(factor):
            raise ValueError(f"Gain factor must be finite; got the non-finite value {factor}.")
        return Signal(self.data * float(factor), self.sample_rate)

    def gain_db(self, db: float) -> Signal:
        """Apply gain in decibels. +6dB doubles amplitude, -6dB halves it."""
        return self.gain(10 ** (db / 20))

    def __add__(self, other: Signal) -> Signal:
        """Mix two signals by adding their samples element-wise.

        If the signals differ in length, the shorter one is zero-padded.
        Both signals must have the same sample rate.

        Raises:
            ValueError: if sample rates differ.
        """
        if not isinstance(other, Signal):
            return NotImplemented
        if self.sample_rate != other.sample_rate:
            raise ValueError(
                f"Cannot mix signals with different sample rates: "
                f"{self.sample_rate} Hz vs {other.sample_rate} Hz."
            )
        n = max(len(self.data), len(other.data))
        a = np.pad(self.data, (0, n - len(self.data)))
        b = np.pad(other.data, (0, n - len(other.data)))
        return Signal(a + b, self.sample_rate)

    def __radd__(self, other: object) -> Signal:
        """Support ``sum(signals)``, which starts from ``0`` and computes ``0 + sig``.

        ``0 + sig`` returns this Signal unchanged. Any other number on the left
        raises ``TypeError``, including ``False`` and complex zero.
        """
        if _is_real_scalar(other) and other == 0:
            # safe to return self rather than a copy: Signals are immutable
            return self
        return NotImplemented

    def __mul__(self, other: object) -> Signal:
        """Scale by a real scalar: ``sig * 2`` is ``sig.gain(2)``.

        Python and NumPy ints and floats are accepted; bools are not.
        ``Signal * Signal`` (sample-wise multiplication) is deliberately
        unsupported.
        """
        if _is_real_scalar(other):
            return self.gain(float(other))
        return NotImplemented

    __rmul__ = __mul__

    # stops NumPy treating a Signal as an array element: array * sig raises TypeError
    # instead of returning an array of Signals, and sig == array is False
    __array_ufunc__: ClassVar[None] = None

    def __eq__(self, other: object) -> bool:
        """Whether both signals have the same sample rate and identical samples.

        There is no tolerance for rounding error. For example,
        ``sig.fft().to_signal() == sig`` is usually ``False``, because the round
        trip changes samples very slightly (by about 1e-15 of the peak). To
        compare approximately, use ``np.testing.assert_allclose`` on ``.data``
        with a small ``atol`` (the default of 0 fails on samples that are zero).

        Comparing with an array or a scalar returns ``False``.
        """
        if not isinstance(other, Signal):
            return NotImplemented
        return bool(
            self._sample_rate == other._sample_rate and np.array_equal(self._data, other._data)
        )

    # Signals compare by value, so like ndarray they can't be dict keys or set
    # members. Use a label as the key instead.
    __hash__: ClassVar[None]  # type: ignore[assignment]

    def concat(self, other: Signal) -> Signal:
        """Append another signal onto the end of this one.

        Use this to join signals end-to-end. To overlay (mix) two signals
        at the same time, use the ``+`` operator instead.

        Both signals must have the same sample rate.

        Raises:
            TypeError: if ``other`` is not a Signal.
            ValueError: if sample rates differ.
        """
        if not isinstance(other, Signal):
            raise TypeError(f"Expected a Signal, got {type(other).__name__}.")
        if self.sample_rate != other.sample_rate:
            raise ValueError(
                f"Cannot concatenate signals with different sample rates: "
                f"{self.sample_rate} Hz vs {other.sample_rate} Hz."
            )
        return Signal(np.concatenate([self.data, other.data]), self.sample_rate)

    def window(self, window: WindowName = "hann") -> Signal:
        """Apply a window function (taper) to the signal.

        Multiplies the signal by a window that smoothly falls to zero at both
        ends (a plain ``data * window``), reducing spectral leakage.

        For spectral analysis prefer :meth:`fft` with its ``window`` argument:
        it both windows the data and corrects the magnitude for the window's
        coherent gain, so a unit-amplitude sine still reads a magnitude of 1.
        This method applies no such correction, so ``sig.window(w).fft()`` is
        **not** amplitude-equivalent to ``sig.fft(window=w)`` (the peak is
        scaled down by the window's mean). Reach for ``window()`` when you want
        the tapered *waveform* itself - removing edge clicks before
        :meth:`to_wav`, windowed-sinc FIR design, or visualising the taper.

        The taper here is the **symmetric** variant (NumPy's ``np.hanning``
        etc), which reaches zero at both ends. It therefore differs slightly
        from the periodic taper that ``fft(window=...)`` applies.

        Args:
            window: Window name. Accepted values are ``"hann"`` (recommended
                    for general use), ``"hamming"``, ``"blackman"``, and
                    ``"bartlett"``.

        Example::

            # Taper the edges before saving, to avoid clicks
            sig.window("hann").to_wav("tapered.wav")

        Raises:
            ValueError: if ``window`` is not a recognised name.
        """
        key = Signal._validate_window(window)
        w = Signal._TAPERS[key](len(self.data))
        return Signal(self.data * w, self.sample_rate)

    def remove_dc(self) -> Signal:
        """Remove the DC offset by subtracting the mean from every sample."""
        return Signal(self.data - np.mean(self.data), self.sample_rate)

    def reverse(self) -> Signal:
        """Flip the signal in time."""
        return Signal(self.data[::-1].copy(), self.sample_rate)

    def clip(self, min_val: float = -1.0, max_val: float = 1.0) -> Signal:
        """Clamp all samples to the range [min_val, max_val].

        Raises:
            ValueError: if min_val >= max_val.
        """
        if min_val >= max_val:
            raise ValueError(f"min_val ({min_val}) must be less than max_val ({max_val}).")
        return Signal(np.clip(self.data, min_val, max_val), self.sample_rate)

    def fade_in(self, duration: float) -> Signal:
        """Apply a linear fade-in from 0 to 1 over ``duration`` seconds.

        The ramp is capped at the full signal length so oversized durations
        do not raise an error.
        """
        n_fade = min(seconds_to_samples(duration, self.sample_rate), len(self.data))
        envelope = self.data.copy()
        if n_fade < 1:  # ramp shorter than a sample - nothing to fade
            return Signal(envelope, self.sample_rate)
        envelope[:n_fade] *= np.linspace(0.0, 1.0, n_fade)
        return Signal(envelope, self.sample_rate)

    def fade_out(self, duration: float) -> Signal:
        """Apply a linear fade-out from 1 to 0 over ``duration`` seconds.

        The ramp is capped at the full signal length so oversized durations
        do not raise an error.
        """
        n_fade = min(seconds_to_samples(duration, self.sample_rate), len(self.data))
        envelope = self.data.copy()
        if n_fade < 1:  # ramp shorter than a sample; envelope[-0:] would be the
            return Signal(envelope, self.sample_rate)  # whole array - guard it
        envelope[-n_fade:] *= np.linspace(1.0, 0.0, n_fade)
        return Signal(envelope, self.sample_rate)

    def lowpass(self, cutoff: float, order: int = 4) -> Signal:
        """Apply a zero-phase Butterworth low-pass filter. Cutoff in Hz.

        The Butterworth design of the given ``order`` is applied forward and
        then backward, with ``scipy.signal.sosfiltfilt``. That cancels phase
        distortion entirely, but it also squares the magnitude response: the
        gain at ``cutoff`` is -6.02 dB rather than the -3.01 dB of a single
        pass (linear magnitude is squared so logarithmic dB is doubled), and the roll-off is that of
        a filter of order ``2 * order``.
        Because the backward pass reads the whole signal, the filter is
        non-causal and cannot be used for streaming; reach for
        ``scipy.signal.sosfilt`` when causality matters more than phase.

        Args:
            cutoff: Cutoff frequency in Hz. The response there is -6.02 dB.
            order:  Order of the Butterworth design. The forward-backward pass
                    doubles the effective order. Must be a positive integer.

        Raises:
            ValueError: if ``cutoff`` is outside (0, Nyquist), ``order`` is not
                a positive integer, or the signal has too few samples for a
                filter of this order (the message gives the minimum).
        """
        return self._butter_filter(cutoff, order, btype="low")

    def highpass(self, cutoff: float, order: int = 4) -> Signal:
        """Apply a zero-phase Butterworth high-pass filter. Cutoff in Hz.

        Zero-phase forward-backward filtering, exactly as :meth:`lowpass`: the
        gain at ``cutoff`` is -6.02 dB, the effective order is ``2 * order``,
        and the filter is non-causal.

        Raises:
            ValueError: if ``cutoff`` is outside (0, Nyquist), ``order`` is not
                a positive integer, or the signal has too few samples for a
                filter of this order (the message gives the minimum).
        """
        return self._butter_filter(cutoff, order, btype="high")

    def bandpass(self, low: float, high: float, order: int = 4) -> Signal:
        """Apply a zero-phase Butterworth band-pass filter. Frequencies in Hz.

        Zero-phase forward-backward filtering, exactly as :meth:`lowpass`: the
        gain at each band edge is -6.02 dB, the effective order is
        ``2 * order``, and the filter is non-causal.

        Raises:
            ValueError: if either cutoff is outside (0, Nyquist), ``order`` is
                not a positive integer, or the signal has too few samples for a
                filter of this order (the message gives the minimum).
        """
        return self._butter_filter([low, high], order, btype="band")

    def bandstop(self, low: float, high: float, order: int = 4) -> Signal:
        """Apply a zero-phase Butterworth band-stop (notch) filter. Frequencies in Hz.

        Attenuates the band between ``low`` and ``high`` Hz and passes
        everything outside it. The inverse of ``bandpass``.

        Zero-phase forward-backward filtering, exactly as :meth:`lowpass`: the
        gain at each band edge is -6.02 dB, the effective order is
        ``2 * order``, and the filter is non-causal.

        Raises:
            ValueError: if either cutoff is outside (0, Nyquist), ``order`` is
                not a positive integer, or the signal has too few samples for a
                filter of this order (the message gives the minimum).
        """
        return self._butter_filter([low, high], order, btype="bandstop")

    def _butter_filter(
        self,
        cutoff: float | Sequence[float],
        order: int,
        btype: Literal["low", "high", "band", "bandstop"],
    ) -> Signal:
        # bool is an int subclass, and butter() would accept a float such as
        # 4.0, so check the type explicitly rather than relying on SciPy.
        if isinstance(order, bool) or not isinstance(order, (int, np.integer)) or order < 1:
            raise ValueError(f"Filter order must be a positive integer, got {order!r}.")
        # SciPy's butter() computes -order, which overflows for unsigned NumPy integers
        # (np.uint16(4) makes it fail), so pass a plain Python int.
        order = int(order)
        nyquist = self.sample_rate / 2
        normalized = np.asarray(cutoff) / nyquist
        if np.any(normalized >= 1) or np.any(normalized <= 0):
            raise ValueError(
                f"Cutoff frequency {cutoff} Hz is out of range. "
                f"Must be between 0 and {nyquist} Hz (Nyquist limit)."
            )
        sos = scipy_signal.butter(order, normalized, btype=btype, output="sos")
        # Second-order sections, not (b, a): high-order and narrow-band IIR
        # designs lose numerical accuracy badly in transfer-function form.
        # sosfiltfilt runs the filter forward then backward - zero phase, at
        # the cost of a squared magnitude response (see lowpass's docstring).

        # sosfiltfilt's default padlen, computed here and passed explicitly below so
        # that this length check and the filter itself can never disagree.
        padlen = 3 * (
            2 * len(sos) + 1 - min(int((sos[:, 2] == 0).sum()), int((sos[:, 5] == 0).sum()))
        )
        if len(self.data) <= padlen:
            method = {
                "low": "lowpass",
                "high": "highpass",
                "band": "bandpass",
                "bandstop": "bandstop",
            }[btype]
            raise ValueError(
                f"{method}() with order {order} needs at least {padlen + 1} samples, but this "
                f"signal has {len(self.data)}. Use a lower order or a longer signal."
            )
        filtered = scipy_signal.sosfiltfilt(sos, self.data, padlen=padlen)
        return Signal(filtered, self.sample_rate)

    def resample(self, new_sample_rate: float) -> Signal:
        """Resample the signal to a new sample rate.

        When the new rate divided by the old rate reduces to a fraction whose
        numerator and denominator are both at most 1000, this uses polyphase FIR
        filtering. Most audio conversions qualify: 44.1 kHz to 48 kHz has the
        ratio 160/147. Otherwise, or for a single-sample signal, it falls back to
        the FFT method. For example, 11.025 kHz to 32 kHz has the ratio 1280/441,
        so it uses the FFT method. Both paths return
        ``round(n * new_sample_rate / sample_rate)`` samples, and both apply
        anti-aliasing when downsampling.

        The polyphase filter changes the amplitude of a tone by under 0.2% up to
        95% of the lower of the two Nyquist frequencies, and reduces a tone above
        102.5% of it to under 1%. Between 95% and 102.5% (the transition band) the
        amplitude falls from about 1 to 0, and a tone exactly at that Nyquist
        frequency is halved.

        The FFT method assumes the signal is periodic, so it distorts the edges
        unless the first and last samples match. The polyphase path instead
        continues the data along the straight line through the first and last
        samples. That keeps the edges of slowly varying or trending signals
        accurate, but a signal that oscillates quickly near its ends (close to
        the lower Nyquist frequency) is still distorted there.

        Raises:
            ValueError: if the new rate is too low to keep at least one sample.
        """
        new_n = round(len(self.data) * new_sample_rate / self.sample_rate)
        if new_n < 1:
            raise ValueError(
                f"Resampling to {new_sample_rate:g} Hz leaves no samples for a signal of "
                f"{len(self.data)} samples at {self.sample_rate:g} Hz. Choose a higher rate."
            )
        ratio = Fraction(float(new_sample_rate)) / Fraction(self.sample_rate)
        approx = ratio.limit_denominator(1000)
        # limit_denominator only keeps the denominator small. The filter's length
        # grows with the larger of the two numbers (120 x max(numerator,
        # denominator)), so 1 kHz -> 999999 Hz on 100 samples would need
        # gigabytes. Keep the numerator small too.
        if (
            len(self.data) >= 2
            and approx.numerator <= 1000
            and abs(approx - ratio) <= ratio * Fraction(1, 10**9)
        ):
            up, down = approx.numerator, approx.denominator
            longest = max(up, down)
            if longest == 1:  # the same rate: nothing to filter
                resampled = self.data
            else:
                # SciPy's default filter has 20 x longest + 1 taps and lets through 24%
                # of a tone 5% above the lower Nyquist frequency. Six times as many taps
                # let through under 0.1%. Longer is sharper but slower.
                taps = scipy_signal.firwin(120 * longest + 1, 1 / longest, window=("kaiser", 5.0))
                # resample_poly pads the ends by continuing the data along the straight
                # line through the first and last samples, so it doesn't assume the
                # signal repeats. It returns ceil(n x up / down) samples, never fewer
                # than new_n, so trim to new_n.
                resampled = scipy_signal.resample_poly(
                    self.data, up, down, window=taps, padtype="line"
                )[:new_n]
        else:
            # The ratio isn't a fraction with both numbers at most 1000 (e.g.
            # 44100 -> 22050.3, or 1 -> 44100), or there is only one sample:
            # fall back to the FFT method, which assumes the signal repeats.
            resampled = scipy_signal.resample(self.data, new_n)
        return Signal(np.asarray(resampled), new_sample_rate)

    def _coerce_other(self, other: Signal | npt.ArrayLike, op: str) -> npt.NDArray[np.float64]:
        """Return the sample array of ``other`` for a two-signal operation.

        Accepts either another Signal (whose sample rate must match) or a raw
        1-D array (e.g. an FIR kernel), and returns it as a 1-D float64 array.
        """
        if isinstance(other, Signal):
            if self.sample_rate != other.sample_rate:
                raise ValueError(
                    f"Cannot {op} signals with different sample rates: "
                    f"{self.sample_rate} Hz vs {other.sample_rate} Hz."
                )
            return other.data
        arr = np.asarray(other, dtype=np.float64)
        if arr.ndim != 1:
            raise ValueError(f"Expected a Signal or 1-D array for {op}, got shape {arr.shape}.")
        return arr

    def convolve(self, other: Signal | npt.ArrayLike, mode: ConvolveMode = "full") -> Signal:
        """Convolve this signal with another signal or a kernel.

        Convolution is the operation behind FIR filtering: passing a kernel
        (impulse response) here applies that filter to the signal. It is
        computed efficiently in the frequency domain via
        ``scipy.signal.fftconvolve``.

        Args:
            other: Another Signal (same sample rate) or a 1-D array to use as
                   the convolution kernel.
            mode:  Output length convention, forwarded to scipy:

                   - ``"full"``  - full discrete convolution (default).
                   - ``"same"``  - same length as this signal, centred.
                   - ``"valid"`` - only fully overlapping points.

        Example::

            # Smooth a signal with a 5-tap moving-average FIR kernel
            kernel = np.ones(5) / 5
            smoothed = sig.convolve(kernel, mode="same")

        Raises:
            ValueError: if ``other`` is a Signal with a different sample rate,
                or is not 1-D.
        """
        kernel = self._coerce_other(other, "convolve")
        if mode == "valid" and len(kernel) > len(self.data):
            raise ValueError(
                f"mode='valid' requires the kernel to be no longer than the signal, "
                f"but the kernel has {len(kernel)} samples and the signal has "
                f"{len(self.data)}. The roles of signal and kernel would silently invert."
            )
        result = scipy_signal.fftconvolve(self.data, kernel, mode=mode)
        return Signal(np.asarray(result), self.sample_rate)

    def correlate(self, other: Signal | npt.ArrayLike, mode: ConvolveMode = "full") -> Correlation:
        """Cross-correlate this signal with another signal or array.

        Cross-correlation measures how similar two signals are as one is slid
        past the other. The result is a :class:`Correlation` whose ``lags``
        axis is in seconds, so you can read the delay at the peak directly. In
        ``"full"`` mode the first value is at a negative lag, not lag 0. A
        **positive** lag means this signal is delayed relative
        to ``other`` (its features arrive later); a negative lag means it
        arrives earlier.

        Example::

            corr = received.correlate(sent)
            corr.peak_lag    # delay of received relative to sent, in seconds
            corr.plot()

        Args:
            other: Another Signal (same sample rate) or a 1-D array.
            mode:  Output length convention forwarded to
                   ``scipy.signal.correlate`` (``"full"``, ``"same"`` or
                   ``"valid"``). Defaults to ``"full"``.

        Returns:
            A Correlation holding the lag axis, the correlation values and this
            signal's sample rate.

        Raises:
            ValueError: if ``other`` is a Signal with a different sample rate,
                or is not 1-D.
        """
        other_data = self._coerce_other(other, "correlate")
        values = scipy_signal.correlate(self.data, other_data, mode=mode)
        if mode == "same":
            # scipy.signal.correlation_lags is one sample off in "same" mode when
            # len(self) is odd and len(other) is even. Work the lags out directly
            # instead: scipy.signal.correlate's "same" output always starts at
            # lag -(len(other) // 2).
            lags = np.arange(len(self.data)) - len(other_data) // 2
        else:
            lags = scipy_signal.correlation_lags(len(self.data), len(other_data), mode=mode)
        return Correlation(lags / self.sample_rate, values, self.sample_rate)

    def time_delay(
        self,
        other: Signal | npt.ArrayLike,
        *,
        max_delay: float | None = None,
        allow_inverted: bool = True,
    ) -> float:
        """Estimate the time delay (in seconds) between this signal and ``other``.

        By default, returns the lag of the largest *absolute* cross-correlation,
        so a polarity-inverted copy (as some echoes are) still gives the right delay.
        Without ``max_delay``, read the polarity from
        ``correlate(other).peak_value``: negative means inverted.

        A **positive** result means this signal is delayed relative to
        ``other`` (its features arrive later); a negative result means it
        arrives earlier.

        Remove any constant offset from both signals first with ``remove_dc()``,
        because it can hide the real match.

        **Repeating signals**, such as a steady tone, match again one period
        away, and can match an inverted copy half a period away. For these, use
        ``allow_inverted=False`` and set ``max_delay`` to less than half a
        period. If the real delay is longer than ``max_delay``, the result is
        wrong, and this can't always be detected, so base the limit on something
        you know, such as the distance between two microphones.

        Args:
            other:          The signal to compare with, or a 1-D array.
            max_delay:      The longest delay to consider, in seconds, in either
                            direction. Defaults to ``None`` (no limit).
            allow_inverted: Whether a polarity-inverted match can be returned.

        Example::

            # Recover a known 0.1 s delay between two microphones
            delay = mic_a.time_delay(mic_b)

            # A steady hum, with the microphones 1 m (about 3 ms) apart
            delay = hum_a.time_delay(hum_b, max_delay=0.0032, allow_inverted=False)

        Raises:
            ValueError: if ``other`` is a Signal with a different sample rate,
                or is not 1-D; if ``max_delay`` is not finite or is shorter than
                one sample; if the correlation is still rising at ``max_delay``;
                or if nothing matches, such as when a signal is silent.

        Warns:
            UserWarning: if there is a much stronger match beyond ``max_delay``.
        """
        limit = None
        if max_delay is not None:
            finite = math.isfinite(max_delay)
            limit = seconds_to_samples(max_delay, self.sample_rate) if finite else 0
            if limit < 1:
                raise ValueError(
                    f"max_delay must be finite and at least one sample "
                    f"({1 / self.sample_rate:g} s), got {max_delay}."
                )

        corr = self.correlate(other)
        magnitudes = np.abs(corr.values)
        scores = magnitudes if allow_inverted else corr.values
        start, stop = 0, len(scores)
        if limit is not None:
            zero_lag = len(scores) - len(self.data)
            start = max(zero_lag - limit, 0)
            stop = min(zero_lag + limit + 1, len(scores))
        best = start + int(np.argmax(scores[start:stop]))

        # Treat tiny scores as zero, because FFT rounding error can leave small positive
        # values where the true correlation is zero.
        if scores[best] <= 1e-12 * magnitudes.max():
            raise ValueError(
                "No match was found between the signals. Check that neither signal is silent, that "
                "max_delay is long enough, and that neither is inverted if allow_inverted=False."
            )

        before, after = scores[:start], scores[stop:]  # both empty without max_delay
        rising_before = best == start and len(before) > 0 and before[-1] > scores[best]
        rising_after = best == stop - 1 and len(after) > 0 and after[0] > scores[best]
        if rising_before or rising_after:
            raise ValueError(
                f"The correlation is still rising at max_delay={max_delay} s, so there is a "
                "stronger match beyond it. Increase max_delay if the real delay could be longer. "
                "If the signals repeat and neither is inverted, use allow_inverted=False."
            )
        # A repeating signal matches about equally well one period away, so warn only
        # about a clearly stronger match.
        if max(before.max(initial=0), after.max(initial=0)) > 1.5 * scores[best]:
            warnings.warn(
                f"There is a much stronger match beyond max_delay={max_delay} s, so the real "
                "delay may be longer. Increase max_delay, unless you mean to ignore that match.",
                stacklevel=2,
            )
        return float(corr.lags[best])

    def find_peaks(
        self,
        min_height: float | None = None,
        min_distance: float | None = None,
    ) -> PeakResult:
        """Find local maxima (peaks) in the signal.

        Useful for pulse detection, heartbeat analysis, vibration analysis and
        any task where you need to locate discrete events in a waveform.

        Args:
            min_height:   Minimum amplitude a sample must reach to count as a
                          peak. Peaks below this are ignored. Defaults to
                          ``None`` (no height threshold).
            min_distance: Minimum spacing between peaks, in seconds. When two
                          peaks fall closer than this, the lower one is
                          discarded. Useful to avoid double-counting a single
                          event. Defaults to ``None`` (no spacing constraint).

        Returns:
            A :class:`PeakResult` with the peak ``times`` (in seconds) and their
            ``heights`` (signal amplitude at each peak), in ascending time
            order. Both arrays are empty if no peaks are found.

        Example::

            # Heartbeats in an ECG, ignoring noise and ringing
            beats = ecg.find_peaks(min_height=0.5, min_distance=0.3)
            bpm = 60.0 / np.diff(beats.times).mean()

        Raises:
            ValueError: if ``min_distance`` is negative.
        """
        distance = None
        if min_distance is not None:
            if min_distance < 0:
                raise ValueError(f"min_distance must be non-negative, got {min_distance}.")
            # scipy expects the distance in samples and requires it to be >= 1.
            distance = int(max(1, round(min_distance * self.sample_rate)))

        indices, _ = scipy_signal.find_peaks(self.data, height=min_height, distance=distance)
        return PeakResult(indices / self.sample_rate, self.data[indices])

    _TAPERS: ClassVar[dict[str, Callable[[int], npt.NDArray[np.float64]]]] = {
        "hann": np.hanning,
        "hamming": np.hamming,
        "blackman": np.blackman,
        "bartlett": np.bartlett,
    }

    @classmethod
    def _validate_window(cls, window: str) -> WindowName:
        """Normalise and validate a window name against the supported set.

        Returns the lower-cased key. Shared by :meth:`window`, :meth:`fft`,
        :meth:`spectrogram` and :meth:`psd` so the accepted names and error
        message stay in sync across all four. The names are the keys of
        ``_TAPERS``, although only :meth:`window` builds its taper from that
        table; the other three build SciPy's periodic window of the same name.
        """
        key = window.lower()
        if key not in cls._TAPERS:
            raise ValueError(f"Unknown window '{window}'. Choose from: {', '.join(cls._TAPERS)}.")
        return cast(WindowName, key)

    # NOTE: Spectrum doesn't need quotes due to if TYPE_CHECKING import
    def fft(self, window: WindowName | None = None) -> Spectrum:
        """Convert to the frequency domain via FFT.

        Args:
            window: Window function to reduce spectral leakage. Accepted values
                    are ``"hann"`` (recommended for general use), ``"hamming"``,
                    ``"blackman"``, and ``"bartlett"``. Defaults to ``None``
                    (rectangular window - no windowing).

        Returns a complex-valued Spectrum: it stores the raw rfft coefficients,
        so the transform is invertible via :meth:`Spectrum.to_signal`. The
        ``magnitudes`` it exposes follow the same convention as before (a
        unit-amplitude sine reads ~1).

        The windows are SciPy's **periodic** variants, the same tapers
        :meth:`spectrogram` and :meth:`psd` use. :meth:`window` uses the
        symmetric variants instead, because a waveform taper should reach zero
        at both ends.

        Raises:
            ValueError: if ``window`` is not a recognised name.
        """
        from .spectrum import Spectrum

        n = len(self.data)
        data = self.data

        scale: float
        if window is not None:
            key = Signal._validate_window(window)
            w = np.asarray(scipy_signal.get_window(key, n, fftbins=True), dtype=np.float64)
            data = data * w
            scale = 2.0 / w.sum()
        else:
            scale = 2.0 / n

        frequencies = np.fft.rfftfreq(n, d=1.0 / self.sample_rate)
        coefficients = np.fft.rfft(data)
        # The Spectrum stores raw coefficients; the DC/Nyquist halving that keeps
        # the amplitude convention lives in Spectrum.magnitudes now.
        return Spectrum(
            coefficients,
            frequencies,
            n_samples=n,
            sample_rate=self.sample_rate,
            scale=scale,
        )

    def spectrogram(
        self,
        segment_length: int = 256,
        overlap: float = 0.5,
        window: WindowName = "hann",
    ) -> Spectrogram:
        """Compute a spectrogram via the short-time Fourier transform (STFT).

        The signal is split into overlapping segments; each is windowed and
        Fourier-transformed, producing a picture of how the frequency content
        evolves over time. This is the standard tool for non-stationary
        signals - speech, music, chirps - whose spectrum changes as they play.

        Each segment is detrended before transforming - SciPy's
        ``detrend="constant"`` default, which subtracts the segment mean. A
        constant offset in the signal therefore does not appear in the DC row.
        Use :meth:`fft` if you need the DC component preserved.

        Args:
            segment_length: Number of samples per STFT segment. Larger values
                            give finer frequency resolution but coarser time
                            resolution. Defaults to 256.
            overlap:        Fraction of overlap between consecutive segments,
                            in ``[0, 1)``. Defaults to 0.5 (50%).
            window:         Window applied to each segment. Accepted values are
                            ``"hann"`` (default), ``"hamming"``, ``"blackman"``
                            and ``"bartlett"``.

        Returns:
            A Spectrogram object with magnitude indexed by frequency and time.

        Example::

            # Visualise a frequency sweep
            chirp = Signal.from_function(
                lambda t: np.sin(2 * np.pi * (200 + 400 * t) * t), duration=2.0
            )
            chirp.spectrogram().plot(max_freq=2000)

        Raises:
            ValueError: if ``window`` is unrecognised or ``overlap`` is not in
                ``[0, 1)``.
        """
        from .spectrogram import Spectrogram

        key = Signal._validate_window(window)
        if not 0.0 <= overlap < 1.0:
            raise ValueError(f"overlap must be in [0, 1), got {overlap}.")
        if int(segment_length) < 1:
            raise ValueError(f"segment_length must be a positive integer, got {segment_length}.")

        # Never request a segment longer than the signal itself.
        nperseg = min(int(segment_length), len(self.data))
        noverlap = int(nperseg * overlap)

        frequencies, times, mags = scipy_signal.spectrogram(
            self.data,
            fs=self.sample_rate,
            window=key,
            nperseg=nperseg,
            noverlap=noverlap,
            mode="magnitude",
            scaling="spectrum",
        )
        # scipy's one-sided magnitude splits a real tone across the implied
        # +/- frequency pair; double the non-DC/Nyquist bins so a sinusoid of
        # amplitude 1 reads ~1, matching the Signal.fft() convention.
        mags = mags.copy()
        if mags.shape[0] > 1:
            last = -1 if nperseg % 2 == 0 else None
            mags[1:last] *= 2.0
        return Spectrogram(frequencies, times, mags)

    def psd(
        self,
        segment_length: int = 256,
        overlap: float = 0.5,
        window: WindowName = "hann",
    ) -> PowerSpectrum:
        """Estimate the power spectral density with Welch's method.

        Averages the periodograms of overlapping windowed segments, trading
        frequency resolution for a statistically consistent estimate - the
        standard choice for noisy data, where a single-shot FFT periodogram
        has variance that does not shrink with signal length.

        Each segment is detrended before transforming - SciPy's
        ``detrend="constant"`` default, which subtracts the segment mean. The
        estimate therefore integrates to the signal's **variance**, not to its
        mean square: a signal with a non-zero mean carries no DC power here.
        Use :meth:`fft` if you need the DC component preserved.

        Args:
            segment_length: Number of samples per Welch segment. Larger values
                            give finer frequency resolution but a noisier
                            (less-averaged) estimate. Defaults to 256.
            overlap:        Fraction of overlap between consecutive segments,
                            in ``[0, 1)``. Defaults to 0.5 (50%).
            window:         Window applied to each segment. Accepted values are
                            ``"hann"`` (default), ``"hamming"``, ``"blackman"``
                            and ``"bartlett"``.

        Returns:
            A PowerSpectrum: power density (units^2 / Hz) indexed by frequency.

        Example::

            # Find the dominant cycle of a noisy signal
            sig = Signal.sine(50, 5.0, 1000) + Signal.noise(5.0, 1000, seed=0)
            sig.psd().peak_frequency  # ~50

        Raises:
            ValueError: if ``window`` is unrecognised, ``overlap`` is not in
                ``[0, 1)``, or ``segment_length`` is less than 1.
        """
        from .power_spectrum import PowerSpectrum

        key = Signal._validate_window(window)
        if not 0.0 <= overlap < 1.0:
            raise ValueError(f"overlap must be in [0, 1), got {overlap}.")
        if int(segment_length) < 1:
            raise ValueError(f"segment_length must be a positive integer, got {segment_length}.")

        # Never request a segment longer than the signal itself.
        nperseg = min(int(segment_length), len(self.data))
        noverlap = int(nperseg * overlap)

        frequencies, pxx = scipy_signal.welch(
            self.data,
            fs=self.sample_rate,
            window=key,
            nperseg=nperseg,
            noverlap=noverlap,
            scaling="density",
        )
        return PowerSpectrum(frequencies, pxx)

    # --- Input/Output & visualisation ---

    def to_wav(self, path: str | os.PathLike[str] | IO[bytes]) -> Signal:
        """Save the signal as a 16-bit WAV file. Returns self for chaining.

        Samples are clipped to [-1, 1], scaled by 32768 and rounded to the
        nearest 16-bit value. :meth:`from_wav` reverses the scaling. +1.0 is
        saved as 32767, the largest 16-bit value.

        Args:
            path: Path to write to, or a writable binary file object such as
                  ``io.BytesIO``. A file object receives the WAV at its current
                  position and is left open.

        Example::

            # WAV bytes in memory, e.g. for a download response
            buf = io.BytesIO()
            sig.to_wav(buf)
            wav_bytes = buf.getvalue()

        Raises:
            ValueError: if the sample rate is not integer-valued. WAV headers
                store an integer rate, so resample first (integer-valued floats
                such as ``48000.0`` are accepted).
        """
        if self.sample_rate != int(self.sample_rate):
            raise ValueError(
                f"WAV files require an integer sample rate; this signal's rate is "
                f"{self.sample_rate:g} Hz. Resample first, e.g. "
                f".resample({max(1, round(self.sample_rate))})."
            )
        # from_wav divides 16-bit samples by 32768, so multiply by the same number
        # here. +1.0 becomes 32768, but the largest int16 is 32767, so clip again.
        scaled = np.round(np.clip(self.data, -1.0, 1.0) * 32768)
        int_data = np.clip(scaled, -32768, 32767).astype(np.int16)
        if isinstance(path, (str, os.PathLike)):
            wavfile.write(path, int(self.sample_rate), int_data)
        else:
            # scipy patches the header by seeking to absolute offsets, which
            # corrupts a stream not at position 0 and fails on an unseekable one.
            buf = io.BytesIO()
            wavfile.write(buf, int(self.sample_rate), int_data)
            path.write(buf.getvalue())
        return self

    def to_numpy(self, include_time: bool = False, copy: bool = True) -> npt.NDArray[np.float64]:
        """Export the signal's samples as a NumPy array.

        This is the way out of the Signal pipeline back into plain NumPy: hand
        the result to scikit-learn, PyTorch, SciPy, or any code that just wants
        an array of samples.

        Args:
            include_time: If True, return a 2D array of shape ``(n_samples, 2)``
                          whose first column is the sample times (seconds) and
                          second column is the amplitudes. Defaults to False,
                          which returns the 1D amplitude array on its own. The
                          2D form round-trips back through :meth:`from_numpy`
                          with ``column=1``.
            copy:         If True (the default), return a fresh, writable array
                          that is safe to mutate. Pass False to avoid the copy
                          and get the Signal's frozen underlying array directly -
                          it is read-only, so writing to it raises ``ValueError``.

        Example::

            # Drop a filtered signal into a NumPy / scikit-learn pipeline
            features = sig.bandpass(300, 3000).to_numpy()

            # Keep the time axis alongside the samples
            arr = sig.to_numpy(include_time=True)  # shape (n, 2)
            times, amplitudes = arr[:, 0], arr[:, 1]
        """
        if include_time:
            # column_stack always allocates, so the copy flag is moot here.
            return cast("npt.NDArray[np.float64]", np.column_stack((self.time_axis, self.data)))
        return self.data.copy() if copy else self.data

    def to_dataframe(
        self,
        value_column: str = "amplitude",
        time_column: str | None = "time",
        time_index: bool = False,
    ) -> pd.DataFrame:
        """Export the signal to a pandas DataFrame for further analysis.

        The returned DataFrame has one row per sample, with the amplitude in
        ``value_column``. By default the sample times (in seconds) are included
        as well, so the result is self-describing and can be handed straight to
        a pandas pipeline (resampling, plotting, joining with other data, ...).

        The output round-trips back through :meth:`from_pandas`: pass
        ``time_index=True`` and the time axis becomes the DataFrame index, from
        which ``from_pandas`` can re-infer the sample rate automatically.

        Args:
            value_column: Name of the column holding the signal amplitudes.
                          Defaults to ``"amplitude"``.
            time_column:  Name of the column holding the sample times in
                          seconds. Pass ``None`` to omit the time column.
                          Ignored when ``time_index`` is True.
            time_index:   If True, place the sample times (seconds) in the
                          DataFrame index instead of a column. Defaults to
                          False (a default RangeIndex is used).

        Example::

            # Hand a filtered signal back to pandas for resampling
            df = sig.bandpass(300, 3000).to_dataframe()
            df.rolling(window=10).mean()

            # Round-trip through pandas with the sample rate preserved
            df = sig.to_dataframe(time_index=True)
            Signal.from_pandas(df, column="amplitude")

        Raises:
            ImportError: if pandas is not installed.
        """
        try:
            import pandas as pd
        except ImportError:
            raise ImportError(
                "to_dataframe requires pandas. Install it with: pip install pandas"
            ) from None

        if time_index:
            return pd.DataFrame(
                {value_column: self.data},
                index=pd.Index(self.time_axis, name=time_column),
            )

        columns: dict[str, npt.NDArray[np.float64]] = {}
        if time_column is not None:
            columns[time_column] = self.time_axis
        columns[value_column] = self.data
        return pd.DataFrame(columns)

    def plot(
        self,
        title: str | None = None,
        xlabel: str | None = None,
        ylabel: str | None = None,
        ax: Axes | None = None,
    ) -> Axes:
        """Plot the signal in the time domain. Returns the matplotlib axis."""
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots(figsize=(10, 3))
        ax.plot(self.time_axis, self.data, linewidth=0.8)
        ax.set_xlabel(xlabel or "Time (s)")
        ax.set_ylabel(ylabel or "Amplitude")
        ax.set_title(title or "Signal")
        ax.grid(True, alpha=0.3)
        return ax
