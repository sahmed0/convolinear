# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.3.0] - 2026-12-30

A breaking correctness release. Many inputs that used to give a silently wrong answer, such as NaN
samples and gapped timestamps, now raise an error that says what to do. Others now give the right
answer, so some results change. There are no compatibility shims: the migration table below maps
0.2 code to 0.3.

### Breaking changes

- **Python 3.12 or later is required, and minimum dependency versions rise.** The core needs
  NumPy 2.3.0 and SciPy 1.15.0; the optional extras need matplotlib 3.10.0, pandas 2.3.0 and
  pyarrow 19.0. See the
  [support policy](https://github.com/sahmed0/convolinear/blob/main/RELEASING.md#support-policy).
- **`Signal.correlate()` returns a `Correlation`, not a `Signal`.** Times read off the old result
  were usually wrong, because its axis always started at zero instead of the first lag.
  `Correlation` has the correct `lags` in seconds, plus `values`, `sample_rate`, `peak_lag`,
  `peak_value` and `plot()`.
- **`Spectrum.in_range()` is renamed `band_limit()`**, because it zeroes out-of-band bins rather
  than selecting a range. `PowerSpectrum.in_range()` keeps its name.
- **NaN and infinite values are rejected.** Constructing a `Signal` or any spectrum, spectrogram or
  correlation from them raises `ValueError`. `Spectrum` also rejects a non-finite or non-positive
  `scale`.
- **Timestamps must be uniformly spaced to infer a sample rate.** `from_csv()`, `from_parquet()` and
  `from_pandas()` raise if any interval differs from the mean by more than 50%. Before, gaps
  silently compressed time.
- **`from_pandas()` rejects unsorted, duplicate or missing (`NaT`) timestamps** when it infers the
  sample rate. It often used to accept them silently.
- **`gain()` rejects invalid factors.** NaN and infinity raise `ValueError`; complex, bool and array
  factors raise `TypeError`. `gain_db()` now rejects arrays, NaN and positive infinity too.
- **Filter `order` must be an integer of at least 1.** Floats such as `4.0`, bools and `0` now
  raise. `order=0` used to return the input unfiltered.
- **`time_delay()` raises `ValueError` when nothing matches**, such as when a signal is silent. It
  used to return the earliest possible lag, as if that were a match.
- **`to_wav()` leaves a file object at the end of the WAV it wrote**, not back at the start. Call
  `buf.seek(0)` before reading it back; otherwise `buf.read()` returns no data and `from_wav(buf)`
  fails.
- **Signals are unhashable**, because `==` now compares values. Signals can't be dict keys, set
  members or `lru_cache` arguments.
- **`sig == array` returns `False`** instead of an array filled with `False`. Neither compares the
  samples.
- **Public classes are `@final`.** Subclassing still works at runtime, but type checkers report an
  error.

### Migration from 0.2

| 0.2.x | 0.3.0 |
|---|---|
| Python 3.11 | upgrade to Python 3.12 or later; on 3.11, pip and uv keep installing 0.2.1 |
| `sig.correlate(x).data` | `sig.correlate(x).values`; the lag axis is `.lags` |
| Signal methods on a correlation result | `Signal(corr.values, corr.sample_rate)` rebuilds the 0.2 object |
| `time_delay()` on signals that may be silent | catch `ValueError` and treat it as no match |
| Reading a file object straight after `sig.to_wav(buf)` | call `buf.seek(0)` first |
| `spec.in_range(lo, hi)` on a `Spectrum` | `spec.band_limit(lo, hi)` |
| Loading data containing NaN | drop or interpolate first, e.g. `series.interpolate()` |
| Loading gapped timestamps | resample onto a uniform grid, or pass `sample_rate=` explicitly |
| `from_pandas()` with unsorted or duplicate timestamps | sort by time and drop duplicates first |
| `from_pandas()` with missing timestamps | drop those rows at the start or end and interpolate the timestamps elsewhere, or pass `sample_rate=` explicitly |
| Combining recordings loaded with rounded timestamps or Unix times stored as floats | load each with the same `sample_rate=` |
| `sig.gain(envelope)` with an array | `Signal(sig.data * envelope, sig.sample_rate)` |
| `sig.gain_db(envelope_db)` with an array | `Signal(sig.data * 10 ** (envelope_db / 20), sig.sample_rate)` |
| `lowpass(..., order=4.0)` or another float order | pass an int: `order=4`, or `order=int(x)` |
| Signals as dict keys, in sets, or as `lru_cache` arguments | key by a label such as the file path, not `id(sig)`, which Python can reuse |
| `sig == array` | `sig.data == array` compares the samples |
| Subclassing `Signal` | wrap a `Signal` instead |

### Changed results

These give different numbers from 0.2 without raising an error.

- **Inferred sample rates** use the mean interval instead of the median, which was wrong for rounded
  timestamps: 10 s of 360 Hz data with millisecond timestamps now reads 360.008 Hz, not 333.3 Hz.
  With rounded timestamps, or Unix times stored as floats, recordings of different lengths usually
  get slightly different rates, so combining them raises an error more often than before.
- **`time_delay()`** finds polarity-inverted echoes by taking the peak of the absolute correlation.
  It used to return the wrong lag for them. However, it can now give the wrong lag for steady tones
  delayed by more than about an eighth of a period: a 10 Hz sine delayed by 0.03 s can give -0.02 s.
  If the signals are not inverted, pass `allow_inverted=False` and set `max_delay` to less than half
  a period. The real delay must be within that limit.
- **`resample()`** uses a polyphase filter when the rate ratio reduces to a fraction with both
  numbers at most 1000, such as 44.1 kHz to 48 kHz. This distorts the edges of non-periodic data
  much less, but takes about 2 to 4 times as long at common audio rates. Content up to 95% of the
  lower Nyquist frequency is kept to within 0.2%, and content more than 2.5% above it is reduced to
  under 1% (the FFT method removed it completely). Other ratios still use the FFT method. Output
  lengths are unchanged.
- **`fft(window=...)`** uses periodic windows, matching `spectrogram()` and `psd()`. Magnitudes
  shift slightly: an off-bin Hann peak in 1000 samples reads 0.8488 instead of 0.8491. `window()`
  still uses symmetric windows, so `sig.fft(window="hann").to_signal()` no longer equals
  `sig.window("hann")`.
- **`to_wav()`** scales by 32768, matching `from_wav()`, and rounds to the nearest value. Saving and
  reloading no longer makes a signal slightly quieter. Saved 16-bit values can differ by up to 2.
- **`trim()`, `fade_in()` and `fade_out()`** no longer come up one sample short because of
  floating-point error: `trim(0, 0.29)` at 100 Hz now keeps 29 samples, not 28. Likewise,
  `trim(0.29)` now starts at sample 29, not 28.

### Added

- **Full support for file objects**, such as `io.BytesIO`, in `to_wav()` and every `from_*` file
  loader. `from_numpy()` did not accept them before; the others often worked, but the type hints
  rejected them. All now start at the object's current position, leave it open and don't need it to
  be seekable. Every loader except `from_csv()` reads the rest of the stream into memory first.
- **`Spectrogram.plot(dynamic_range=N)`** colours only the top N dB, so background noise doesn't
  hide the signal in noisy recordings.
- **`time_delay(other, max_delay=..., allow_inverted=False)`**. Use these options for repeating
  signals that are known not to be inverted, such as steady tones.
  - `max_delay` is the longest delay to consider, in seconds. If the real delay is longer, the call
    raises `ValueError` or returns a wrong result, with a warning only in some cases.
  - `allow_inverted=False` ignores polarity-inverted matches.
- **`sum(signals)`** mixes a list of signals. In typed code, write `sum(rest, start=first)` so that
  the result is typed as `Signal`.
- **`sig * 2` and `2 * sig`** are equivalent to `sig.gain(2)`.
- **`==` on signals** is true when the sample rates and all samples are identical. For approximate
  comparison, use `np.testing.assert_allclose` on `.data` with a small `atol`.

### Fixed

- `to_wav()` silently corrupted a file object that already held data, and `from_wav()` could fail to
  read a WAV that did not start at position 0.
- Evenly spaced recordings could not always be combined, because rounding error made their inferred
  rates differ in the last few digits. When the rate or interval is a round number, errors of up to
  1 part in 10^12 are now removed.
- Filtering a signal that is too short raises an error giving the minimum length, instead of SciPy's
  `padlen` error.
- Filters accept unsigned NumPy integer orders such as `np.uint16(4)`.
- `fft(window=...)` no longer returns NaN (Hann, Bartlett) or negative (Blackman) magnitudes for
  2-sample signals.
- `from_csv()` and `from_parquet()` raise a clear `ValueError` instead of `IndexError` when
  inferring the sample rate of a file with no data rows.

### Other changes

- `window()` is typed `WindowName`, like `fft()`, `spectrogram()` and `psd()`, so type checkers
  reject a plain `str` variable.
- `time_delay()` reports mismatched sample rates as `Cannot correlate signals ...`.

## [0.2.1] - 2026-10-04

A documentation and packaging release. No API or behaviour changes; every 0.2.0 call site keeps
working exactly as it did.

### Fixed

- **The filters' semantics are now documented.** `lowpass`, `highpass`, `bandpass` and `bandstop`
  have always been zero-phase (`sosfiltfilt`, forward and backward), which squares the magnitude
  response: the gain at the cutoff you pass in is -6.02 dB, not -3.01 dB, the effective order is
  doubled, and the filter is non-causal. None of this was explained in the documentation in earlier
  releases.
  It is now, in all four docstrings, on the benchmarks page, and in a new "Filter semantics"
  section of the quickstart page.
- The `from_audio()` ImportError concatenated three sentences without separators.
- The `from_matlab()` docstring trailed off into a sentence about a `from_hdf5` constructor that
  does not exist in the current release.
- The quickstart said `+` mixes signals "of equal length"; it zero-pads the shorter one.

### Changed

- Documentation links point directly at the custom domain instead of at the redirecting GitHub
  Pages domain.
- `spectrogram()` and `psd()` docstrings now state that SciPy detrends each segment, so a
  constant offset does not appear in the result; `fft()` notes that its windows are NumPy's
  symmetric variants, whereas the other two use SciPy's periodic ones.
- Packaging metadata uses the PEP 639 licence expression (`license = "MIT"` plus
  `license-files`) instead of the deprecated table form.
- The author email has been dropped from the package metadata. Attribution is unchanged and the
  issue tracker is the contact route; `[project.urls]` already points at it.

## [0.2.0] - 2026-08-11

A correctness and feature release. The frequency-domain classes were rebuilt so that a transform can be
undone, and several silent-wrong-answer bugs were fixed. There are breaking changes and no compatibility
shims; the notes below are the migration path.

### Added

- `Spectrogram` and `Signal.spectrogram()` - how the frequency content changes over time.
- `Signal.convolve()`, `correlate()` and `time_delay()`. `convolve(mode="valid")` raises when the kernel
  is longer than the signal.
- `Signal.find_peaks()`, which returns a `PeakResult` holding the peak times and heights.
- `Signal.bandstop()`, `window()`, `fade_in()`, `fade_out()`, `concat()`, `clip()`, `reverse()` and
  `remove_dc()`.
- Level properties on `Signal`: `rms`, `rms_db`, `power`, `power_db` and `peak_db`.
- `Signal.to_numpy()` and `Signal.to_dataframe()` for exporting samples.
- `Signal.fft(window=...)`, for reducing spectral leakage.
- `Spectrum.to_signal()` - a lossless inverse of `Signal.fft()`.
- `PowerSpectrum` and `Signal.psd()` - power spectral density estimation with Welch's method, for noisy
  data where a single-shot FFT has variance that never shrinks.
- `Spectrum.coefficients`, `.phase` and `.power` - the raw complex coefficients and derived views over
  them. Phase information was previously unavailable.
- `Spectrum.from_magnitudes()` - zero-phase synthesis from a magnitude spectrum, for spectral-shaping
  workflows.
- Float sample rates, including rates below 1 Hz. Daily-sampled data loads at its true `1/86400 Hz`
  instead of being rounded to zero and rejected.
- `min_prominence` on `Spectrum.top_n()`, for suppressing noise peaks.
- `Signal.from_numpy()` accepts `pathlib.Path` objects as well as string paths.

### Changed

- **`Spectrum` stores complex coefficients instead of magnitudes**, so `sig.fft().to_signal()` returns
  the original signal to floating-point precision.
- **`Spectrum.magnitudes` halves the DC bin and, for even-length signals, the Nyquist bin.** 0.1.0
  doubled them by mistake: a constant signal of 2 read 4 at 0 Hz, and now reads 2. All other bins are
  unchanged.
- **The `Spectrum` constructor** now takes `(coefficients, frequencies, n_samples, sample_rate, scale)`.
  For synthesis from magnitudes, use `Spectrum.from_magnitudes(mags, freqs, sample_rate).to_signal()`.
- **`Spectrum.in_range()` zeroes out-of-band bins rather than dropping them.** The result keeps the full
  frequency axis and stays invertible, so `in_range(...).to_signal()` is a brick-wall filter. It raises
  if the band contains no bins.
- **`Spectrum.top_n()` returns true spectral peaks**, found with `scipy.signal.find_peaks`, rather than
  the `n` largest bins - the largest bins of a leaky spectrum are usually the same lobe sampled several
  times. It returns *up to* `n` peaks, possibly fewer or none.
- **`Signal.data` and `Signal.sample_rate` are read-only properties** over frozen arrays; the same holds
  for the arrays on `Spectrum`, `Spectrogram` and `PowerSpectrum`. Writing to them raises. Arrays passed
  into a constructor are copied first, so the caller's own array is never frozen.
- **Empty signals and spectra are rejected at construction.** `trim()` raises rather than returning an
  empty signal.
- **Generated and resampled signals can be one sample longer.** `from_function()`, `sine()`, `noise()` and
  `resample()` round the number of samples to the nearest whole number instead of rounding down:
  `Signal.sine(5, 0.29, 100)` now has 29 samples, not 28.
- Sample rates are floats throughout. `Signal.to_wav()` raises with guidance if the rate is not
  integer-valued rather than writing a file with a wrong header.
- **Minimum dependency versions rise.** The core needs SciPy 1.9.2 (was 1.8.0), and the `plot` extra needs
  matplotlib 3.6.0 (was 3.4.0).
- The package is `mypy --strict` clean, so the shipped `py.typed` marker is now accurate.

### Fixed

- 8-bit WAV files were scaled without removing their midpoint of 128, leaving every sample in `[0, 1]`
  with a large DC offset. They are unsigned offset-binary and now decode to `[-1, 1)` centred on zero.
- Signed PCM was normalised by `iinfo.max` (32767 for int16), pushing full-scale negative samples past
  -1.0. It now divides by `|iinfo.min|` (32768), mapping the full integer range into `[-1, 1)`.
- `trim()` silently returned garbage or an empty signal for a negative start, an end before the start, or
  a range past the end of the signal. It now validates its arguments and caps an over-long end.
- Fractional sample rates were silently changed to whole numbers: 2.5 Hz data was inferred as 2 Hz, and an
  explicit 44100.7 Hz became 44100 Hz. Both are now kept as given.
- Degenerate spectra could be constructed and then crash on use; they are now rejected at construction.

## [0.1.0] - 2026-05-22

> **Note on project history:** `convolinear` was originally published
> under a different name and retired due to a trademark conflict. It was
> then renamed, and the source code was migrated to this repo in one commit,
> which is why the v0.1.0 tag and release were added retroactively.
> The package was published to PyPI and conda-forge after the rename
> but before the repo migration, so early timelines are out of sync.


- Initial release: the `Signal` and `Spectrum` classes, with a fluent API covering generation,
  loading from audio files (WAV/FLAC/MP3/OGG) and CSV/Parquet/NumPy/MATLAB/pandas, filtering, mixing,
  resampling, spectral analysis and plotting.

[0.1.0]: https://github.com/sahmed0/convolinear/releases/tag/v0.1.0
[0.2.0]: https://github.com/sahmed0/convolinear/releases/tag/v0.2.0
[0.2.1]: https://github.com/sahmed0/convolinear/releases/tag/v0.2.1
[0.3.0]: https://github.com/sahmed0/convolinear/releases/tag/v0.3.0
