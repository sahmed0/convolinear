# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

A breaking correctness release. Every path that used to return a silently wrong answer - NaN
samples, gapped timestamps, a correlation with the wrong time axis, a time delay read off the
wrong peak - now either returns the right answer or raises an error that says what to do. As in
0.2.0, there are no compatibility shims; the migration table at the end of this section maps each
0.2 call site to its 0.3 form.

### Breaking changes

- **Python 3.12 or later is required, and the minimum dependency versions rise.** The current
  versions of NumPy and SciPy no longer support Python 3.11, and convolinear now follows them.
  The core needs NumPy 2.3.0 and SciPy 1.15.0. The optional extras need matplotlib 3.10.0,
  pandas 2.3.0 and pyarrow 19.0; soundfile stays at 0.13.0. These versions come from a new
  [support policy](https://github.com/sahmed0/convolinear/blob/main/RELEASING.md#support-policy)
  based on [SPEC 0](https://scientific-python.org/specs/spec-0000/).
  On Python 3.11, pip and uv keep installing convolinear 0.2.1, so upgrade Python to get 0.3.0.
- **`Signal.correlate()` returns a `Correlation`** instead of a `Signal`. A `Signal` has a time
  axis that starts at zero, but index 0 of a full cross-correlation is lag `-(len(other) - 1)`
  samples, so every time read off the old result was wrong. `Correlation` carries `lags` (in
  seconds, correct in all three modes), `values`, `sample_rate`, `peak_lag`, `peak_value` and
  `plot()`. Read `.values` where you read `.data`, and use `.lags` as the axis.
- **`Spectrum.in_range()` is now `Spectrum.band_limit()`.** It zeroes out-of-band bins and keeps
  the full axis, which is band-limiting, not selecting a range; `PowerSpectrum.in_range()` does
  select a range, and keeps its name. There is no alias: rename the call.
- **Non-finite values are rejected by every constructor.** `Signal`, `Spectrum`, `PowerSpectrum`,
  `Spectrogram` and `Correlation` raise `ValueError` on NaN or inf, and the message gives the
  count and the index of the first one. Before, a single NaN propagated silently into every
  filter, FFT and peak. `Spectrum` also rejects a non-finite or non-positive `scale`. Drop or
  interpolate missing values before constructing a signal, e.g. `series.interpolate()`.
- **Inferred sample rates require uniformly spaced timestamps, and use the mean interval.**
  `from_csv`, `from_parquet` and `from_pandas` raise if any interval differs from the mean by more
  than half of it, which is a missing or extra sample, not jitter; the error names the worst
  interval and its rows. 0.2.1 took the median interval and silently compressed time across gaps.
  Rates also change slightly for jittered or quantised timestamps, and correctly so: 360 Hz data
  with millisecond timestamps now reads 360.008 Hz, not 333.3 Hz. Resample gapped data onto a
  uniform grid, or pass `sample_rate=` explicitly.
- **Signals are unhashable.** `==` now compares values (see Added), and value equality on a
  container of floats follows the NumPy and pandas convention of being unhashable. `hash(sig)`,
  sets, dict keys and `functools.lru_cache` on Signal arguments raise `TypeError`. Key by a
  label, such as the file path, instead. Don't key by `id(sig)`: Python reuses the id once a
  Signal is freed, so a cache can return the wrong result.
- **Public classes are `@final`.** `Signal`, `Spectrum`, `PowerSpectrum`, `Spectrogram`,
  `Correlation` and `PeakResult` are closed by design, and the classmethods are now annotated as
  returning `Signal` and `Spectrum` (they returned `Self` in 0.2.1). Runtime behaviour is
  unchanged, but mypy now reports an error on a subclass. Wrap a `Signal` instead of subclassing
  it.
- **Filter `order` must be an integer >= 1.** 0.2.1 silently accepted floats such as `4.0` (and
  `np.float64(4)`) and bools such as `True` (order 1). These now raise, as does `order=0`, which
  used to return the input unchanged. Pass an int: `order=4`, or `order=int(x)`.

### Fixed

- Median-based rate inference gave wrong rates for quantised timestamps: 360 Hz data logged with
  millisecond timestamps read as 333.3 Hz, so a 10 Hz tone came out at 9.26 Hz.
- `time_delay()` gave the wrong lag for polarity-inverted echoes, because it took the largest
  positive correlation. It now takes the peak of the absolute correlation, and `peak_value` keeps
  its sign, so a negative value tells you the echo was inverted.
- Short signals leaked SciPy's `padlen` error from the filters. Each filter now raises its own
  error with the minimum length, e.g. `lowpass() with order 4 needs at least 16 samples, but this
  signal has 15.`
- `order=0` silently returned the input, and unsigned NumPy integer orders such as `np.uint16(4)`
  failed inside SciPy with `Array contains complex value with no matching conjugate.`
- `trim`, `fade_in` and `fade_out` came up one sample short on floating-point edge cases:
  `0.29 * 100` is `28.999999999999996`, so `trim(0, 0.29)` at 100 Hz kept 28 samples. Products
  within floating-point noise of an integer now count as that integer.
- `fft(window=...)` returned NaN magnitudes for 2-sample signals.
- `resample()` rang at the edges of non-periodic data: on a ramp plus a 50 Hz sine resampled
  from 8 kHz to 4 kHz, the edge error drops from 0.125 to 0.0012.
- `from_pandas` gave a confusing error for unsorted indexes (`Sample rate must be a finite
  positive number, got -1.0.` for a reversed numeric index), and silently accepted an unsorted
  `DatetimeIndex` and duplicate timestamps. All of these now raise `Timestamps must be strictly
  increasing.`
- An empty CSV with a time column raised `IndexError`; it now raises `ValueError` saying that at
  least 2 rows are needed.
- `to_wav()` and `from_wav()` could fail on a file object that was not at position 0. SciPy
  accepted file objects even though the type hints did not. `to_wav()` wrote the RIFF size field
  over bytes 4-7 of the stream, so the existing data was corrupted and the WAV could not be read
  back, with no error. `from_wav()` raised SciPy's `UnboundLocalError` when enough other data
  came before the WAV. Both now read or write at the stream's current position, and `to_wav()`
  also writes to unseekable streams.

### Changed

- `fft()` uses SciPy's periodic windows, which are correct for spectral analysis and match
  `spectrogram()` and `psd()`. `window()` keeps NumPy's symmetric windows, because a waveform taper
  should reach zero at both ends. Windowed magnitudes shift slightly (an off-bin Hann peak reads
  0.8488 instead of 0.8491).
- `resample()` is polyphase (`scipy.signal.resample_poly` with `padtype="line"`) when the rate
  ratio reduces to a fraction with numerator and denominator both at most 1000, and falls back to
  the FFT method otherwise. Output lengths are unchanged; output values change.
- `window()` is typed `WindowName`, like `fft`, `spectrogram` and `psd`.
- `gain()` rejects a NaN or infinite factor with `Gain factor must be finite; got the non-finite
  value inf.`; 0.2.1 silently returned a signal of NaN or inf samples. A complex
  factor (Python or NumPy), which used to return a silently wrong all-zero signal for a pure
  imaginary gain, an array factor, which was never documented, and a bool, which `sig * True`
  already rejects, now raise `TypeError`. To scale by an envelope, use
  `Signal(sig.data * env, sig.sample_rate)`.
- The mismatched-sample-rate error from `time_delay()` now reads `Cannot correlate signals ...`,
  because `time_delay()` delegates to `correlate()`.
- `ndarray + sig` and NumPy ufuncs such as `np.sin(sig)` raise `TypeError`. Neither worked
  before; apply ufuncs to `sig.data`.
- `to_wav()` now scales samples by 32768 and rounds to the nearest 16-bit value. Before, it scaled
  by 32767 and always rounded towards zero, so saving and reloading a signal made it very slightly
  quieter. The new scale matches `from_wav()`, and reloaded samples are now as close to the
  originals as 16-bit audio allows. The 16-bit values in saved files can differ from 0.2 by up to 2.

### Added

- `Correlation`, the result type of `Signal.correlate()`, with a true lag axis. See Breaking
  changes.
- `Spectrogram.plot(dynamic_range=N)` colours only the top N dB below the loudest point shown, and
  draws anything quieter in the darkest colour. Without it, the colours stretch from the quietest
  point to the loudest, so in a noisy recording the background noise is drawn bright and can hide
  the signal. It needs `db_scale=True` and must be passed by name. A loud band cut off with
  `max_freq` won't set the scale, but one hidden with `ax.set_ylim` will. Quiet values are
  normally clipped 120 dB below the peak, and a wider range moves that limit down to match. Calls
  that leave it out draw exactly as before.
- `sum()` on a list of signals, because `0 + sig` returns `sig`. Type checkers see the result of
  `sum(signals)` as `Signal | Literal[0]`; typed code should write `sum(rest, start=first)`,
  which types as `Signal`.
- Scalar `*` on `Signal`, in either order: `sig * 2` and `2 * sig` are `sig.gain(2)`.
- Exact `==` on `Signal`: same sample rate and identical samples. An FFT round trip changes
  samples by about 1e-15 of the peak, so when you mean "close", compare `.data` with
  `np.testing.assert_allclose` and a small `atol`.
- `from_wav()`, `from_audio()`, `from_csv()`, `from_parquet()`, `from_matlab()`, `from_numpy()`
  and `to_wav()` accept a file object as well as a path: a binary stream such as `io.BytesIO`, or
  for `from_csv()` a binary or text stream. The type hints include `IO[bytes]` (and `IO[str]` for
  `from_csv()`), so typed code such as a web upload handler needs no `cast`. `from_numpy()` tells
  .npy from .npz by the stream's contents.
- All of these methods read or write a file object at its current position and leave it open. The
  object does not need to be seekable. Every loader except `from_csv()` first copies the rest of
  the stream into memory, because some of the underlying readers fail or return wrong data when a
  stream is not at position 0 or cannot seek.

### Migration from 0.2

| 0.2.x | 0.3.0 |
|---|---|
| Python 3.11 | upgrade to Python 3.12 or later; on 3.11, pip keeps installing 0.2.1 |
| `spec.in_range(lo, hi)` on a `Spectrum` | `spec.band_limit(lo, hi)` |
| `sig.correlate(x).data` | `sig.correlate(x).values`; the lag axis is `.lags` |
| Signal methods on a correlation result | `Signal(corr.values, corr.sample_rate)` rebuilds the 0.2 object |
| Loading data containing NaN | drop or interpolate first, e.g. `series.interpolate()` |
| Loading gapped timestamps | resample onto a uniform grid, or pass `sample_rate=` explicitly |
| Signals as dict keys, in sets, or as `lru_cache` arguments | key by a label, such as the file path |
| Subclassing `Signal` (mypy now errors) | wrap a `Signal` instead |
| `lowpass(..., order=4.0)` or another float/bool order | pass an int: `order=4`, or `order=int(x)` |

## [0.2.1] - 2026-10-04

A documentation and packaging release. No API or behaviour changes; every 0.2.0 call site keeps
working exactly as it did.

### Fixed

- **The filters' semantics are now documented.** `lowpass`, `highpass`, `bandpass` and `bandstop`
  have always been zero-phase (`sosfiltfilt`, forward and backward), which squares the magnitude
  response: the gain at the cutoff you pass in is -6.02 dB, not -3.01 dB, the effective order is
  doubled, and the filter is non-causal. None of this was explained in documentation in earlier
  releases.
  It is now, in all four docstrings, on the benchmarks page, and in a new "Filter semantics"
  section of the quickstart page. A test pins the -6.02 dB figure both analytically and
  end to end.
- The hero image's caption claimed the echo sat "3 dB under the noise floor". That number was
  `20*log10(0.7)`, an amplitude ratio compared against a noise standard deviation; the actual
  power SNR was -6 dB. The hero has been rebuilt to show the same echo at -6 dB and at -20 dB
  SNR, with the convention stated, and the caption now matches what the image shows.
- The `from_audio()` ImportError concatenated three sentences without separators.
- The `from_matlab()` docstring trailed off into a sentence about a `from_hdf5` constructor that
 does not exist in the current release.
- The quickstart said `+` mixes signals "of equal length"; it zero-pads the shorter one.

### Changed

- Documentation links point at the custom domain directly instead of redirecting github pages
 domain.
- `spectrogram()` and `psd()` docstrings now state that SciPy detrends each segment, so a
  constant offset does not appear in the result; `fft()` notes that its windows are NumPy's
  symmetric variants where the other two use SciPy's periodic ones.
- Packaging metadata uses the PEP 639 licence expression (`license = "MIT"` plus
  `license-files`) instead of the deprecated table form.
- The author email has been dropped from the package metadata. Attribution is unchanged and the
  issue tracker is the contact route; `[project.urls]` already points at it.
- Shared internal helpers moved to a single private `convolinear/_util.py`.
- Images live under `docs/assets/` instead of the repository root.

### Added

- A tag-triggered release workflow: the distribution smoke test gates publication, PyPI upload
  uses Trusted Publishing (OIDC, no stored token), and the GitHub Release notes are generated
  from this file.
- `RELEASING.md` containing a release checklist and design decisions.

## [0.2.0] - 2026-08-11

A correctness and feature release. The frequency-domain classes were rebuilt so that a transform can be
undone, several silent-wrong-answer bugs were fixed. Furthermore, GitHub Actions CI has been set up to enforce strict typing and testing across multiple Python versions and operating systems. There are breaking
changes and no compatibility shims; the notes below are the migration path.

### Added

- `PowerSpectrum` and `Signal.psd()` - power spectral density estimation with Welch's method, for noisy
  data where a single-shot FFT has variance that never shrinks.
- `Spectrum.coefficients`, `.phase` and `.power` - the raw complex coefficients and derived views over
  them. Phase information is now available at all.
- `Spectrum.from_magnitudes()` - zero-phase synthesis from a magnitude spectrum. This is where the old
  lossy `to_signal(sample_rate)` behaviour went; spectral-shaping workflows use this now.
- Float sample rates, including rates below 1 Hz. Daily-sampled data loads at its true `1/86400 Hz`
  instead of being rounded to zero and rejected.
- `min_prominence` on `Spectrum.top_n()`, for suppressing noise peaks.
- A property-based test suite (Hypothesis) sealing the round-trip, Parseval, linearity, involution and
  commutativity invariants across randomised inputs.
- Continuous integration: lint, format, type-check and the full suite on Python 3.11–3.14 across Linux,
  Windows and macOS, with a coverage floor.

### Changed

- **`Spectrum` stores complex coefficients instead of magnitudes.** `to_signal()` takes no argument and
  is now a lossless inverse - `sig.fft().to_signal()` returns the original signal to floating-point
  precision. Magnitude values are unchanged; `.magnitudes` reads exactly as before.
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
- **Empty signals and spectra are rejected at construction**, so every object that exists supports every
  method. `trim()` raises rather than returning an empty signal, and `convolve(mode="valid")` raises when
  the kernel is longer than the signal.
- Sample rates are floats throughout. `Signal.to_wav()` raises with guidance if the rate is not
  integer-valued rather than writing a file with a wrong header.
- The package is `mypy --strict` clean, so the shipped `py.typed` marker is now accurate.

### Fixed

- 8-bit WAV files decoded as if they were two's-complement, leaving every sample in `[0, 1]` with a large
  DC offset. They are unsigned offset-binary and now decode to `[-1, 1)` centred on zero.
- Signed PCM was normalised by `iinfo.max` (32767 for int16), pushing full-scale negative samples past
  -1.0. It now divides by `|iinfo.min|` (32768), mapping the full integer range into `[-1, 1)`.
- `trim()` silently returned garbage or an empty signal for a negative start, an end before the start, or
  a range past the end of the signal. It now validates its arguments and caps an over-long end.
- Degenerate spectra and spectrograms could be constructed and then crash on use; they are now rejected
  at construction.
- The duplicated dev-dependency stanza in `pyproject.toml`, which let the two copies drift apart.

## [0.1.0] - 2026-05-22

> **Note on project history:** `convolinear` was originally published
> under a different name and retired due to a trademark conflict. Then
> it was renamed and the source code was migrated here as a single commit,
> which is why history starts fresh - and the v0.1.0 tag/release were
> added retroactively, once I learned GitHub Releases existed.
> Additionally, it was published to PyPi and conda-forge after the rename
> but before the repo migration, so early timelines are out of sync.
> 
> Nevertheless, this is a learning project, and gaps like these are part
> of the process, but they will become less common as I make progress
> and improve my workflows.

- Initial release: the `Signal`, `Spectrum` and `Spectrogram` classes, with a fluent API covering
  generation, WAV/CSV/Parquet/NumPy/MATLAB/pandas loading, filtering, mixing, convolution, correlation,
  peak finding, spectral analysis and plotting.

[0.1.0]: https://github.com/sahmed0/convolinear/releases/tag/v0.1.0
[0.2.0]: https://github.com/sahmed0/convolinear/releases/tag/v0.2.0
[0.2.1]: https://github.com/sahmed0/convolinear/releases/tag/v0.2.1
