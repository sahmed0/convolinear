---
title: Fluent signal processing for Python
description: convolinear is a chainable Python library for digital signal processing - load audio, filter, take the FFT, build spectrograms and detect peaks in one line, on top of NumPy and SciPy.
---

# convolinear

A clean, chainable Python library for digital signal processing.

<p align="center">
  <img src="assets/hero.png" alt="convolinear pulse compression: the same chirp echo shown at -6 dB SNR, where the sweep is still visible in a spectrogram, and at -20 dB SNR, where it is not; one correlate() call recovers the 1400 ms round-trip delay in both cases" width="900">
</p>

<p align="center">
  <em>Pulse compression - the core of every radar, sonar and GPS receiver. The same echo is shown
  at -6 dB and at -20 dB SNR (echo power against noise power). At -20 dB the spectrogram shows
  nothing at all, and one <code>correlate()</code> call still collapses the echo into a spike at
  the exact round-trip delay. Reproduce with <code>python examples/hero.py</code>.</em>
</p>

`convolinear` wraps the power of NumPy and SciPy in a fluent, readable API. Common DSP tasks -
loading audio, filtering, mixing, and spectral analysis - become short, expressive one-liners
instead of 10+ lines of boilerplate.

Extract data from a `.wav` file, bandpass it, normalise it, take the Fourier transform, and plot
it - in a single line:

```python
Signal.from_wav("audio.wav").bandpass(300, 3000).normalize().fft().plot()
```

<p align="center">
  <img src="assets/demo_output.png" alt="Waveform, filtered waveform and spectrum plots" width="700">
</p>

## Install

**Core requirements:** Python 3.12+, NumPy >= 2.3.0, SciPy >= 1.15.0

**Optional dependencies** unlock the following loaders and features:

| Extra | Packages installed | Unlocks |
|-------|--------------------|---------|
| `plot` | matplotlib | every `.plot()` method |
| `audio` | soundfile | `Signal.from_audio()` |
| `pandas` | pandas, pyarrow | `from_csv()`, `from_parquet()`, `from_pandas()`, `to_dataframe()` |

MATLAB `.mat` files load through SciPy, already a core dependency - no extra needed.

### With pip

`convolinear` is published on [PyPi](https://pypi.org/project/convolinear):

```bash
pip install convolinear
```

```bash
pip install "convolinear[plot,audio,pandas]"
```

### With conda

`convolinear` is published on [conda-forge](https://anaconda.org/conda-forge/convolinear):

```bash
conda install -c conda-forge convolinear
```

conda-forge packages don't support pip-style extras - install the optional dependencies as
separate packages instead:

```bash
conda install -c conda-forge convolinear matplotlib soundfile pandas pyarrow
```

### With uv

```bash
uv add convolinear
```

```bash
uv add "convolinear[plot,audio,pandas]"
```

## Core concepts

### Immutability and chaining

Every transformation returns a **new** object; the original is never modified. A `Signal`'s sample
array is genuinely read-only, so branching from one source is always safe:

```python
raw = Signal.from_wav("recording.wav")

# Two independent processing paths from the same source
voice = raw.highpass(80).bandpass(300, 3400).normalize()
full = raw.lowpass(8000).normalize()
```

Signals support a few operators: `+` mixes two signals, `*` scales by a number, `sum()` works on
a list of signals, and `==` compares samples and sample rate exactly.

### The five types

| Type | Domain | Produced by |
|------|--------|-------------|
| [`Signal`](api/signal.md) | Time (samples x amplitude) | Constructors, transformations |
| [`Spectrum`](api/spectrum.md) | Frequency (Hz x complex coefficient) | `Signal.fft()` |
| [`PowerSpectrum`](api/power_spectrum.md) | Frequency (Hz x power density) | `Signal.psd()` |
| [`Spectrogram`](api/spectrogram.md) | Time-frequency (Hz x time x magnitude) | `Signal.spectrogram()` |
| [`Correlation`](api/correlation.md) | Lag (seconds x correlation) | `Signal.correlate()` |

A `Spectrum` holds the raw complex FFT coefficients, so it inverts losslessly:
`sig.fft().to_signal()` returns `sig` to floating-point precision. Magnitude, phase and power are
derived views over those coefficients.

Sample rates are floats, and rates below 1 Hz are fully supported - one sample per day is
`sample_rate=1/86400`.

## Where next

- [Quickstart](quickstart.md) - five worked snippets covering the common paths.
- [API Reference](api/signal.md) - every public method, generated from the source.
- [ECG: heart rate from raw samples](examples/ecg_heart_rate.ipynb) - the flagship walkthrough.
- [Daily data: finding slow cycles](examples/daily_cycles.md) - sub-1 Hz sample rates.
- [Benchmarks](examples/benchmarks.md) - measured convolution and filter throughput.
- [Changelog](https://github.com/sahmed0/convolinear/blob/main/CHANGELOG.md)
