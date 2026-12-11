"""Property-based tests (Hypothesis) for rules that should hold for any valid signal.

Most of these tests check convolinear's own code. Three mostly check NumPy:

- Parseval and linearity mainly test ``np.fft.rfft``. They are kept because they
  would fail if ``coefficients`` stopped being the raw, unscaled rfft output.
- Reversing twice mainly tests NumPy slicing, since ``reverse`` is just ``[::-1]``.
"""

import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from convolinear import Signal
from convolinear._util import seconds_to_samples

settings.register_profile("default", deadline=None)  # numpy-heavy tests; wall-time varies
settings.load_profile("default")

finite = st.floats(-1e6, 1e6, allow_nan=False, allow_infinity=False, width=64)
signal_arrays = arrays(np.float64, st.integers(min_value=1, max_value=2048), elements=finite)
rates = st.floats(min_value=1e-5, max_value=1e6, allow_nan=False, allow_infinity=False)


@given(signal_arrays, rates)
def test_fft_roundtrip_is_lossless(data, rate):
    sig = Signal(data, rate)
    rt = sig.fft().to_signal()
    tol = 1e-9 * max(1.0, float(np.max(np.abs(data))))
    np.testing.assert_allclose(rt.data, sig.data, rtol=0, atol=tol)
    assert rt.sample_rate == sig.sample_rate


@given(signal_arrays, rates)
def test_parseval(data, rate):
    sig = Signal(data, rate)
    c = sig.fft().coefficients
    n = len(sig)
    # Full-spectrum energy from the half spectrum: interior bins appear
    # twice (+/- frequency pair), DC once, and for even n Nyquist once.
    e_freq = (
        2.0 * np.sum(np.abs(c) ** 2)
        - np.abs(c[0]) ** 2
        - (np.abs(c[-1]) ** 2 if n % 2 == 0 else 0.0)
    ) / n
    e_time = float(np.sum(data**2))
    np.testing.assert_allclose(e_freq, e_time, rtol=1e-9, atol=1e-6)


@given(
    st.integers(1, 1024).flatmap(
        lambda n: st.tuples(
            arrays(np.float64, n, elements=finite),
            arrays(np.float64, n, elements=finite),
        )
    ),
    finite,
    finite,
    rates,
)
def test_fft_linearity(arrays_pair, a, b, rate):
    x, y = arrays_pair
    combined = Signal(a * x + b * y, rate).fft().coefficients
    expected = a * Signal(x, rate).fft().coefficients + b * Signal(y, rate).fft().coefficients
    scale = max(1.0, float(np.max(np.abs(x))), float(np.max(np.abs(y))))
    np.testing.assert_allclose(combined, expected, rtol=1e-7, atol=1e-6 * scale)


@given(signal_arrays, rates)
def test_reverse_is_an_involution(data, rate):
    sig = Signal(data, rate)
    np.testing.assert_array_equal(sig.reverse().reverse().data, sig.data)


@given(signal_arrays, rates, st.floats(0, 10), st.floats(0, 10))
def test_trim_never_returns_garbage(data, rate, start, end):
    sig = Signal(data, rate)
    n = len(sig)
    try:
        result = sig.trim(start, end)
    except ValueError:
        return
    # This test checks that trim caps the end and rejects empty ranges.
    # test_trim_to_k_samples_keeps_k_samples below checks the rounding.
    expected_len = min(seconds_to_samples(end, rate), n) - seconds_to_samples(start, rate)
    assert len(result) == expected_len
    assert len(result) >= 1


@given(
    st.integers(1, 2048).flatmap(lambda n: st.tuples(st.just(n), st.integers(1, n))),
    rates,
)
def test_trim_to_k_samples_keeps_k_samples(n_and_k, rate):
    """Trimming to k / rate seconds keeps exactly k samples (0.2.1 sometimes kept k - 1)."""
    n, k = n_and_k
    sig = Signal(np.zeros(n), rate)
    assert len(sig.trim(0, k / rate)) == k


@given(
    signal_arrays.flatmap(lambda a: st.tuples(st.just(a), st.integers(0, len(a) - 1))),
    st.sampled_from([np.nan, np.inf, -np.inf]),
    rates,
)
def test_any_non_finite_sample_is_rejected(data_and_index, bad, rate):
    data, index = data_and_index
    data = data.copy()
    data[index] = bad
    with pytest.raises(ValueError, match="non-finite"):
        Signal(data, rate)


@given(signal_arrays, rates)
def test_normalize_bounds(data, rate):
    assume(np.any(data != 0))
    normalized = Signal(data, rate).normalize()
    assert np.max(np.abs(normalized.data)) == pytest.approx(1.0)
    assert np.all(np.abs(normalized.data) <= 1.0 + 1e-12)


@given(
    st.integers(1, 512).flatmap(
        lambda n: st.tuples(
            arrays(np.float64, n, elements=finite),
            arrays(np.float64, n, elements=finite),
        )
    ),
    rates,
)
def test_convolve_is_commutative(arrays_pair, rate):
    x, y = arrays_pair
    left = Signal(x, rate).convolve(y).data
    right = Signal(y, rate).convolve(x).data
    # fftconvolve's absolute error grows with the output magnitude, so scale
    # atol by it - a fixed atol is far too tight for large inputs, and rtol
    # alone can't cover the near-zero cancellation entries.
    scale = max(1.0, float(np.max(np.abs(left))), float(np.max(np.abs(right))))
    np.testing.assert_allclose(left, right, rtol=1e-7, atol=1e-6 * scale)


@given(signal_arrays, signal_arrays, rates)
def test_concat_length_arithmetic(a_data, b_data, rate):
    a = Signal(a_data, rate)
    b = Signal(b_data, rate)
    joined = a.concat(b)
    assert len(joined) == len(a) + len(b)
    np.testing.assert_array_equal(joined.data[len(a) :], b.data)


@given(
    st.integers(0, 2**32 - 1),
    st.integers(32, 1024),
    st.integers(0, 2**16),
    st.sampled_from([1, -1]),
    rates,
)
def test_time_delay_recovers_integer_shift_either_polarity(seed, n, k_raw, sign, rate):
    # Use random noise because Hypothesis often generates constant or repeating
    # arrays. Those can match equally well at several shifts, so there is no
    # single right answer.
    # Use % to keep k between 0 and n // 4. Asking Hypothesis for a k in that
    # range directly makes it pick 0 (no shift) far too often.
    k = k_raw % (n // 4 + 1)
    base_data = np.random.default_rng(seed).standard_normal(n)
    base = Signal(base_data, rate)
    shifted = Signal(sign * np.concatenate([np.zeros(k), base_data[: n - k]]), rate)
    assert shifted.time_delay(base) == pytest.approx(k / rate)
    assert base.time_delay(shifted) == pytest.approx(-k / rate)


@given(
    arrays(np.float64, st.integers(min_value=8, max_value=2048), elements=finite),
    st.integers(0, 2**16),
    st.integers(0, 2**16),
    rates,
)
def test_band_limit_is_an_exact_brick_wall(data, i_raw, j_raw, rate):
    spec = Signal(data, rate).fft()
    # Use % to turn the two integers into valid bin indices. Asking Hypothesis for
    # indices in range directly makes it pick a band holding only the 0 Hz bin
    # far too often.
    i, j = sorted((i_raw % len(spec), j_raw % len(spec)))
    lo, hi = spec.frequencies[i], spec.frequencies[j]
    bl = spec.band_limit(lo, hi)

    inside = np.zeros(len(spec), dtype=bool)
    inside[i : j + 1] = True
    assert np.all(bl.coefficients[~inside] == 0)
    np.testing.assert_array_equal(bl.coefficients[inside], spec.coefficients[inside])

    # Nothing leaks back out of band through irfft -> rfft.
    rt = bl.to_signal().fft().coefficients
    tol = 1e-9 * max(1.0, float(np.max(np.abs(spec.coefficients))))
    np.testing.assert_allclose(rt[~inside], 0, rtol=0, atol=tol)
