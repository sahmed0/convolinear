"""Tests for the Signal class: construction, properties, transformations,
operators, filters, convolution/correlation/delay, peaks, and generators."""

import warnings

import numpy as np
import pytest
from scipy import signal as scipy_signal

from convolinear import (
    Correlation,
    PeakResult,
    PowerSpectrum,
    Signal,
    Spectrogram,
    Spectrum,
)
from convolinear._util import seconds_to_samples


class TestSignalConstruction:
    def test_basic_construction(self):
        data = np.array([0.0, 0.5, -0.5, 1.0])
        sig = Signal(data, sample_rate=4)
        assert len(sig) == 4
        assert sig.sample_rate == 4
        assert sig.duration == 1.0

    def test_rejects_2d_data(self):
        with pytest.raises(ValueError, match="must be 1-D"):
            Signal(np.array([[1.0, 2.0], [3.0, 4.0]]), sample_rate=2)

    def test_rejects_negative_sample_rate(self):
        with pytest.raises(ValueError, match="positive"):
            Signal(np.array([1.0, 2.0]), sample_rate=-1)

    def test_rejects_empty_data(self):
        with pytest.raises(ValueError, match="at least one sample"):
            Signal(np.array([]), sample_rate=100)

    def test_sine_constructor(self):
        sig = Signal.sine(frequency=440, duration=0.5, sample_rate=8000)
        assert len(sig) == 4000
        assert sig.sample_rate == 8000

    def test_from_function(self):
        sig = Signal.from_function(lambda t: t * 2, duration=1.0, sample_rate=10)
        assert len(sig) == 10
        # First sample at t=0 should be 0
        assert sig.data[0] == pytest.approx(0.0)


class TestNonFiniteRejected:
    def test_message_counts_and_locates_non_finite_values(self):
        with pytest.raises(ValueError, match="2 non-finite value\\(s\\)") as excinfo:
            Signal(np.array([0.0, np.nan, 1.0, np.inf]), 10)
        assert "index 1" in str(excinfo.value)

    @pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
    def test_each_non_finite_kind_raises(self, bad):
        with pytest.raises(ValueError, match="non-finite"):
            Signal(np.array([0.0, bad, 1.0]), 10)

    def test_all_nan_raises(self):
        """An all-NaN signal used to construct silently."""
        with pytest.raises(ValueError, match="non-finite"):
            Signal(np.full(4, np.nan), 1.0)

    # 1e308 * 10 overflows to inf, so NumPy warns before the constructor raises.
    @pytest.mark.filterwarnings("ignore:overflow encountered:RuntimeWarning")
    def test_transform_producing_inf_raises(self):
        """A transform whose result overflows to inf is rejected by the constructor.

        The factor is finite because gain() rejects non-finite factors itself."""
        with pytest.raises(ValueError, match="Signal data contains 1 non-finite"):
            Signal(np.array([1e308, 1.0]), 10).gain(10)


class TestSignalImmutability:
    def test_data_is_read_only(self):
        sig = Signal(np.zeros(4), sample_rate=4)
        with pytest.raises(ValueError):
            sig.data[0] = 1.0

    def test_cannot_reassign_data(self):
        sig = Signal(np.zeros(4), sample_rate=4)
        with pytest.raises(AttributeError):
            sig.data = np.zeros(3)

    def test_cannot_reassign_sample_rate(self):
        sig = Signal(np.zeros(4), sample_rate=4)
        with pytest.raises(AttributeError):
            sig.sample_rate = 8000

    def test_construction_does_not_freeze_callers_array(self):
        a = np.zeros(4)
        sig = Signal(a, sample_rate=1.0)
        a[0] = 1.0  # caller still owns their array
        assert sig.data[0] == 0.0

    def test_to_numpy_no_copy_returns_read_only(self):
        sig = Signal(np.zeros(4), sample_rate=4)
        arr = sig.to_numpy(copy=False)
        with pytest.raises(ValueError):
            arr[0] = 1.0

    def test_to_numpy_default_is_writable_copy(self):
        sig = Signal(np.zeros(4), sample_rate=4)
        arr = sig.to_numpy()
        arr[0] = 1.0  # must not raise
        assert sig.data[0] == 0.0


class TestFloatSampleRates:
    def test_sub_one_hz_rate(self):
        sig = Signal(np.ones(10), sample_rate=0.5)
        assert sig.sample_rate == 0.5
        assert sig.duration == 20.0
        assert sig.time_axis[-1] == 18.0

    def test_fractional_rate_not_truncated(self):
        sig = Signal(np.ones(4), sample_rate=44100.9)
        assert sig.sample_rate == 44100.9

    @pytest.mark.parametrize("bad_rate", [0, -1, float("nan"), float("inf")])
    def test_rejects_non_finite_or_non_positive_rate(self, bad_rate):
        with pytest.raises(ValueError):
            Signal(np.ones(4), sample_rate=bad_rate)

    def test_repr_prints_integer_valued_rate_without_decimal(self):
        sig = Signal(np.ones(4), sample_rate=44100.0)
        assert "sample_rate=44100 Hz" in repr(sig)

    def test_resample_preserves_tone(self):
        # Downsampling should keep the tone frequency.
        sig = Signal.sine(100, 1.0, 8000)
        resampled = sig.resample(4000)
        assert resampled.sample_rate == 4000
        assert resampled.fft().peak_frequency == pytest.approx(100, abs=1.5)

    def test_resample_too_low_raises(self):
        sig = Signal(np.ones(4), sample_rate=10)
        with pytest.raises(ValueError, match=r"no samples|higher rate"):
            sig.resample(1)

    def test_fractional_rate_fft_peak(self):
        # 80 samples at 2 Hz; a 0.25 Hz tone should resolve.
        sig = Signal.sine(0.25, duration=40, sample_rate=2.0)
        assert sig.fft().peak_frequency == pytest.approx(0.25, abs=0.05)


class TestSignalTransformations:
    def test_normalize(self):
        sig = Signal(np.array([0.0, 0.5, -0.25, 0.3]), sample_rate=4)
        normalized = sig.normalize()
        assert np.max(np.abs(normalized.data)) == pytest.approx(1.0)

    def test_normalize_handles_zero_signal(self):
        sig = Signal(np.zeros(10), sample_rate=10)
        normalized = sig.normalize()
        assert np.all(normalized.data == 0)

    def test_trim(self):
        sig = Signal.sine(440, duration=1.0, sample_rate=1000)
        trimmed = sig.trim(start=0.2, end=0.6)
        assert len(trimmed) == 400
        assert trimmed.duration == pytest.approx(0.4)

    def test_trim_rejects_negative_start(self):
        sig = Signal.sine(440, duration=1.0, sample_rate=1000)
        with pytest.raises(ValueError, match="non-negative"):
            sig.trim(start=-0.1, end=0.5)

    def test_trim_rejects_end_before_start(self):
        sig = Signal.sine(440, duration=1.0, sample_rate=1000)
        with pytest.raises(ValueError, match="must not be before start"):
            sig.trim(start=0.6, end=0.2)

    def test_trim_rejects_start_past_end_of_signal(self):
        sig = Signal.sine(440, duration=1.0, sample_rate=1000)
        with pytest.raises(ValueError, match="selects no samples"):
            sig.trim(start=1.5)

    def test_trim_caps_end_beyond_signal(self):
        sig = Signal.sine(440, duration=1.0, sample_rate=1000)
        trimmed = sig.trim(start=0.5, end=5.0)  # end well beyond 1.0 s
        assert len(trimmed) == 500
        assert trimmed.duration == pytest.approx(0.5)

    def test_trim_exact_boundaries(self):
        sig = Signal.sine(440, duration=1.0, sample_rate=1000)
        trimmed = sig.trim(start=0.0, end=1.0)
        assert len(trimmed) == 1000

    def test_trim_end_on_float_noise_boundary(self):
        """0.29 * 100 is 28.999999999999996; this used to keep only 28 samples."""
        assert len(Signal(np.arange(100.0), 100).trim(0, 0.29)) == 29

    def test_trim_start_on_float_noise_boundary(self):
        assert Signal(np.arange(100.0), 100).trim(0.29).data[0] == 29.0

    def test_gain(self):
        sig = Signal(np.array([1.0, 2.0, 3.0]), sample_rate=3)
        amplified = sig.gain(2.0)
        np.testing.assert_array_almost_equal(amplified.data, [2.0, 4.0, 6.0])

    def test_gain_db(self):
        sig = Signal(np.array([1.0]), sample_rate=1)
        # +6dB ≈ 2x amplitude
        assert sig.gain_db(6).data[0] == pytest.approx(2.0, rel=0.01)

    def test_immutability(self):
        """Transformations must return new Signals, not mutate the original."""
        original = Signal(np.array([1.0, 2.0, 3.0]), sample_rate=3)
        original_data = original.data.copy()
        _ = original.normalize().gain(2.0)
        np.testing.assert_array_equal(original.data, original_data)

    def test_chaining(self):
        """Verify the fluent API actually works."""
        # One slow cycle, so the values show which part of the signal trim kept.
        sig = Signal.sine(2, duration=0.5, sample_rate=8000)
        result = sig.gain(0.5).normalize().trim(0.1, 0.4)
        assert result.duration == pytest.approx(0.3)
        # The tone peaks at exactly 1, so normalize undoes the gain; trim keeps 0.1-0.4 s.
        np.testing.assert_allclose(result.data, sig.data[800:3200], rtol=0, atol=1e-12)


class TestFiltering:
    def test_lowpass_removes_high_frequency(self):
        """A low-pass filter should attenuate high frequencies."""
        # Mix a 100 Hz tone and a 3000 Hz tone
        t = np.arange(8000) / 8000
        mixed = np.sin(2 * np.pi * 100 * t) + np.sin(2 * np.pi * 3000 * t)
        sig = Signal(mixed, sample_rate=8000)

        filtered = sig.lowpass(cutoff=500)
        # After low-pass at 500 Hz, the 3000 Hz component should be much smaller
        original_spectrum = sig.fft()
        filtered_spectrum = filtered.fft()

        # Find magnitudes near 3000 Hz
        orig_high = original_spectrum.band_limit(2900, 3100).peak_magnitude
        filt_high = filtered_spectrum.band_limit(2900, 3100).peak_magnitude
        assert filt_high < orig_high * 0.1  # at least 10x attenuation

    def test_cutoff_out_of_range_raises(self):
        sig = Signal.sine(440, duration=0.1, sample_rate=8000)
        with pytest.raises(ValueError, match="out of range"):
            sig.lowpass(cutoff=5000)  # above Nyquist (4000 Hz)

    def test_bandpass(self):
        """A tone inside the band survives; tones either side of it are removed."""
        mid = slice(1000, 3000)  # away from the filtfilt edge transients

        def rms_ratio(freq: float) -> float:
            sig = Signal.sine(freq, duration=0.5, sample_rate=8000)
            filtered = sig.bandpass(low=300, high=600)
            return float(np.sqrt(np.mean(filtered.data[mid] ** 2) / np.mean(sig.data[mid] ** 2)))

        assert rms_ratio(440) > 0.9
        assert rms_ratio(100) < 0.01
        assert rms_ratio(2000) < 0.01

    def test_cutoff_gain_is_minus_6_db_by_design(self):
        """Forward-backward filtering squares the response: -3.01 dB becomes -6.02 dB
        (linear magnitude is squared so logarithmic dB is doubled).

        This is the analytic half of the claim - it pins the design, not the
        application path. Butterworth is -3.01 dB at its cutoff at every order,
        so the doubled figure is order-independent.
        """
        sample_rate, cutoff = 1000.0, 100.0
        for order in (2, 4, 8):
            sos = scipy_signal.butter(order, cutoff / (sample_rate / 2), btype="low", output="sos")
            _, response = scipy_signal.sosfreqz(sos, worN=[cutoff], fs=sample_rate)
            single_pass_db = 20 * np.log10(abs(response[0]))
            assert single_pass_db == pytest.approx(-3.0103, abs=1e-3)
            # sosfiltfilt applies the same response twice.
            assert 2 * single_pass_db == pytest.approx(-6.0206, abs=1e-3)

    def test_tone_at_cutoff_is_attenuated_by_6_db(self):
        """A tone at the cutoff comes out 6 dB down, not 3 dB down.

        The end-to-end version of the test above: this one would fail if
        ``_butter_filter`` were switched to a single-pass ``sosfilt``. Half a
        second is trimmed from each end so the filter's edge transient does not
        pollute the RMS.
        """
        sample_rate, cutoff = 1000.0, 100.0
        tone = Signal.sine(frequency=cutoff, duration=4.0, sample_rate=sample_rate)
        filtered = tone.lowpass(cutoff=cutoff)

        edge = int(0.5 * sample_rate)
        rms_in = np.sqrt(np.mean(tone.data[edge:-edge] ** 2))
        rms_out = np.sqrt(np.mean(filtered.data[edge:-edge] ** 2))

        assert 20 * np.log10(rms_out / rms_in) == pytest.approx(-6.02, abs=0.05)

    @pytest.mark.parametrize(
        ("method", "args", "minimum"),
        [
            ("lowpass", (10.0,), 16),
            ("highpass", (10.0,), 16),
            ("bandpass", (10.0, 20.0), 28),
            ("bandstop", (10.0, 20.0), 28),
        ],
    )
    def test_minimum_length(self, method, args, minimum):
        too_short = Signal(np.ones(minimum - 1), 100)
        with pytest.raises(ValueError, match=f"at least {minimum} samples") as excinfo:
            getattr(too_short, method)(*args)
        assert f"has {minimum - 1}" in str(excinfo.value)

        just_enough = Signal(np.ones(minimum), 100)
        assert len(getattr(just_enough, method)(*args)) == minimum

    def test_short_signal_raises_our_message_not_scipys(self):
        """0.2.1 raised SciPy's confusing padlen error for this 15-sample signal."""
        with pytest.raises(ValueError, match="lowpass\\(\\) with order 4") as excinfo:
            Signal(np.ones(15), 100).lowpass(10)
        assert "padlen" not in str(excinfo.value)

    def test_explicit_padlen_matches_scipy_default(self):
        """Passing padlen explicitly must not change the output from SciPy's default."""
        sig = Signal(np.random.default_rng(0).standard_normal(1000), 100)
        sos = scipy_signal.butter(4, [0.2, 0.4], btype="band", output="sos")
        np.testing.assert_array_equal(
            sig.bandpass(10, 20).data, scipy_signal.sosfiltfilt(sos, sig.data)
        )

    @pytest.mark.parametrize("order", [0, -1, 2.0, True, "4"])
    def test_rejects_non_positive_integer_order(self, order):
        sig = Signal(np.ones(100), 100)
        with pytest.raises(ValueError, match="positive integer"):
            sig.lowpass(10, order=order)

    def test_accepts_numpy_integer_order(self):
        sig = Signal(np.ones(100), 100)
        assert len(sig.lowpass(10, order=np.int64(2))) == 100

    @pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.uint64])
    def test_unsigned_numpy_order_matches_int_order(self, dtype):
        """An unsigned NumPy order such as np.uint16(4) used to crash inside SciPy.

        It must now give the same result as order=4.
        """
        sig = Signal(np.random.default_rng(0).standard_normal(500), 100)
        np.testing.assert_array_equal(
            sig.lowpass(10, order=dtype(4)).data, sig.lowpass(10, order=4).data
        )


class TestSecondsToSamples:
    @pytest.mark.parametrize(
        ("seconds", "sample_rate", "expected"),
        [
            (0.29, 100, 29),
            (0.2899, 100, 28),
            (2.5, 1.0, 2),
            (0.0, 44100.0, 0),
            (1 / 3, 3.0, 1),
        ],
    )
    def test_floors_with_snapping(self, seconds, sample_rate, expected):
        assert seconds_to_samples(seconds, sample_rate) == expected

    def test_snap_window_is_relative_and_small(self):
        """The product is 158759999.91: rel_tol=1e-9 would wrongly snap it up to 158760000."""
        assert seconds_to_samples(3599.999998, 44100.0) == 158759999


class TestHighpass:
    def test_highpass_removes_low_frequency(self):
        t = np.arange(8000) / 8000
        mixed = np.sin(2 * np.pi * 100 * t) + np.sin(2 * np.pi * 3000 * t)
        sig = Signal(mixed, sample_rate=8000)
        filtered = sig.highpass(cutoff=500)
        orig_low = sig.fft().band_limit(50, 150).peak_magnitude
        filt_low = filtered.fft().band_limit(50, 150).peak_magnitude
        assert filt_low < orig_low * 0.1  # at least 10x attenuation

    def test_cutoff_out_of_range_raises(self):
        sig = Signal.sine(440, duration=0.1, sample_rate=8000)
        with pytest.raises(ValueError, match="out of range"):
            sig.highpass(cutoff=5000)  # above Nyquist (4000 Hz)


class TestResample:
    @pytest.mark.parametrize(
        ("freq", "low", "high"),
        [(3800, 0.998, 1.002), (4100, 0.0, 0.01), (4200, 0.0, 0.002), (6000, 0.0, 0.002)],
    )
    def test_keeps_content_below_the_new_nyquist_and_removes_it_above(self, freq, low, high):
        """Tone amplitude after resampling 48 kHz to 8 kHz (new Nyquist 4000 Hz).

        3800 Hz is 95% of the Nyquist frequency, 4100 Hz is 102.5% and 4200 Hz is 105%.
        SciPy's default filter keeps only 76% at 3800 Hz and lets through 24% at 4200 Hz.
        """
        down = Signal.sine(freq, duration=1.0, sample_rate=48000).resample(8000)
        # The filter reaches 60 samples into the data at 8 kHz, so skipping 1000 samples
        # at each end leaves out everything it distorts.
        middle = down.data[1000:-1000]
        assert low <= np.sqrt(2 * np.mean(middle**2)) <= high

    def test_upsampling_adds_no_images(self):
        """A 3800 Hz tone at 8 kHz stays one tone at 48 kHz.

        SciPy's default filter adds a second one at 4200 Hz, 24% as strong.
        """
        up = Signal.sine(3800, duration=1.0, sample_rate=8000).resample(48000)
        expected = np.sin(2 * np.pi * 3800 * up.time_axis)
        # The filter reaches 360 samples into the data at 48 kHz, so skipping 1000 samples
        # at each end leaves out everything it distorts. The remaining error is about
        # 0.0002 (the pass band ripple), so 0.003 is well clear of it, while a second tone
        # at 24% would be off by about 0.24.
        np.testing.assert_allclose(up.data[1000:-1000], expected[1000:-1000], atol=0.003)

    def test_same_rate_returns_the_samples_unchanged(self):
        """A ratio of 1/1 is not filtered.

        The filter's cutoff would be the Nyquist frequency, which ``firwin`` rejects.
        """
        sig = Signal(np.random.default_rng(0).standard_normal(100), 1000)
        out = sig.resample(1000)
        assert out == sig
        assert out is not sig

    def test_upsample_length(self):
        sig = Signal.sine(440, duration=1.0, sample_rate=8000)
        up = sig.resample(16000)
        assert len(up) == 16000

    def test_downsample_length(self):
        sig = Signal.sine(440, duration=1.0, sample_rate=8000)
        down = sig.resample(4000)
        assert len(down) == 4000

    def test_new_sample_rate_set(self):
        sig = Signal.sine(440, duration=0.5, sample_rate=8000)
        resampled = sig.resample(22050)
        assert resampled.sample_rate == 22050

    @pytest.mark.parametrize(
        ("old_rate", "new_rate"), [(8000, 4000), (8000, 12000), (44100, 48000), (48000, 44100)]
    )
    def test_edges_do_not_ring_on_non_periodic_data(self, old_rate, new_rate):
        """A ramp resamples without ringing at the edges.

        0.2.1's FFT method assumed the signal repeats, so a ramp rang at both
        ends (edge errors 0.125, 0.152, 0.031 and 0.020 for these cases).
        """
        sig = Signal.from_function(
            lambda t: 0.5 * t + 0.2 * np.sin(2 * np.pi * 50 * t),
            duration=1.0,
            sample_rate=old_rate,
        )
        out = sig.resample(new_rate)
        expected = np.interp(out.time_axis, sig.time_axis, sig.data)
        edge = len(out) // 100
        error = np.abs(out.data - expected)
        assert max(error[:edge].max(), error[-edge:].max()) < 0.005

    def test_length_is_rounded_not_ceiled(self):
        # resample_poly returns ceil(1001 / 2) = 501; the output keeps round() = 500.
        sig = Signal(np.random.default_rng(0).standard_normal(1001), 8000)
        assert len(sig.resample(4000)) == 500

    def test_downsampling_removes_aliases(self):
        """3500 Hz is above the 2 kHz Nyquist of the new rate and would fold to 500 Hz."""
        sig = Signal.sine(3500, 1.0, 8000) + Signal.sine(100, 1.0, 8000)
        spec = sig.resample(4000).fft()
        bin_500 = int(np.argmin(np.abs(spec.frequencies - 500)))
        assert spec.magnitudes[bin_500] < 1e-3

    def test_rate_without_small_ratio_falls_back_to_fft(self):
        """22050.3 / 44100 is very close to 1/2 but not equal to it.

        The polyphase path would resample to the wrong rate. Both paths give the
        same length, so the test compares values (they differ by about 0.002).
        """
        sig = Signal.sine(100, 1.0, 44100)
        out = sig.resample(22050.3)
        assert len(out) == 22050
        assert out.sample_rate == 22050.3
        np.testing.assert_allclose(out.data, scipy_signal.resample(sig.data, 22050), atol=1e-12)

    def test_large_up_factor_falls_back_to_fft(self):
        """1000 -> 2001 Hz is the fraction 2001/1000.

        Its denominator is small enough, but a polyphase filter for it would be
        about 240000 coefficients long, so the FFT method is used.
        """
        sig = Signal(np.random.default_rng(0).standard_normal(10), 1000)
        out = sig.resample(2001)
        np.testing.assert_allclose(out.data, scipy_signal.resample(sig.data, 20), atol=1e-12)

    def test_single_sample_uses_fft_fallback(self):
        # resample_poly(padtype="line") on one sample returns NaN.
        out = Signal([1.0], 1000).resample(2000)
        assert len(out) == 2
        np.testing.assert_array_equal(out.data, [1.0, 1.0])

    def test_sub_hz_rates_use_polyphase(self):
        """Daily to hourly data (1/86400 -> 1/3600 Hz) is the exact ratio 24/1.

        Neither rate is a whole number, so this only takes the polyphase path if
        the ratio is worked out from the exact float values.
        """
        sig = Signal(np.random.default_rng(0).standard_normal(1000), 1 / 86400)
        out = sig.resample(1 / 3600)
        assert len(out) == 24000
        assert out.sample_rate == 1 / 3600
        taps = scipy_signal.firwin(120 * 24 + 1, 1 / 24, window=("kaiser", 5.0))
        expected = scipy_signal.resample_poly(sig.data, 24, 1, window=taps, padtype="line")[:24000]
        np.testing.assert_allclose(out.data, expected, atol=1e-12)


class TestNoise:
    def test_length_and_sample_rate(self):
        sig = Signal.noise(duration=0.5, sample_rate=1000)
        assert len(sig) == 500
        assert sig.sample_rate == 1000

    def test_seed_is_reproducible(self):
        sig1 = Signal.noise(duration=0.1, sample_rate=1000, seed=42)
        sig2 = Signal.noise(duration=0.1, sample_rate=1000, seed=42)
        np.testing.assert_array_equal(sig1.data, sig2.data)

    def test_amplitude_scales_output(self):
        sig1 = Signal.noise(duration=1.0, sample_rate=8000, amplitude=1.0, seed=0)
        sig2 = Signal.noise(duration=1.0, sample_rate=8000, amplitude=2.0, seed=0)
        assert np.std(sig2.data) == pytest.approx(2.0 * np.std(sig1.data), rel=1e-9)


class TestTimeAxis:
    def test_length_matches_signal(self):
        sig = Signal.sine(440, duration=0.5, sample_rate=8000)
        assert len(sig.time_axis) == len(sig)

    def test_starts_at_zero(self):
        sig = Signal(np.array([1.0, 2.0, 3.0]), sample_rate=10)
        assert sig.time_axis[0] == 0.0

    def test_last_value(self):
        n, sr = 100, 1000
        sig = Signal(np.zeros(n), sample_rate=sr)
        assert sig.time_axis[-1] == pytest.approx((n - 1) / sr)


# ─── v0.2.0 feature tests ─────────────────────────────────────────────────────


class TestMixing:
    """Tests for Signal.__add__ (mixing operator)."""

    def test_add_element_wise(self):
        a = Signal(np.array([1.0, 2.0, 3.0]), sample_rate=3)
        b = Signal(np.array([0.1, 0.2, 0.3]), sample_rate=3)
        mixed = a + b
        np.testing.assert_array_almost_equal(mixed.data, [1.1, 2.2, 3.3])

    def test_add_same_sample_rate_preserved(self):
        a = Signal.sine(440, duration=0.1, sample_rate=8000)
        b = Signal.sine(880, duration=0.1, sample_rate=8000)
        assert (a + b).sample_rate == 8000

    def test_add_pads_shorter_signal(self):
        long_sig = Signal(np.ones(10), sample_rate=10)
        short_sig = Signal(np.ones(4), sample_rate=10)
        result = long_sig + short_sig
        assert len(result) == 10
        np.testing.assert_array_almost_equal(result.data[:4], 2.0)
        np.testing.assert_array_almost_equal(result.data[4:], 1.0)

    def test_add_commutativity(self):
        a = Signal(np.array([1.0, 2.0, 3.0]), sample_rate=3)
        b = Signal(np.array([0.5, 0.5, 0.5]), sample_rate=3)
        np.testing.assert_array_almost_equal((a + b).data, (b + a).data)

    def test_add_mismatched_sample_rate_raises(self):
        a = Signal.sine(440, duration=0.1, sample_rate=8000)
        b = Signal.sine(440, duration=0.1, sample_rate=44100)
        with pytest.raises(ValueError, match="sample rate"):
            _ = a + b

    def test_add_non_signal_returns_not_implemented(self):
        sig = Signal(np.array([1.0, 2.0]), sample_rate=2)
        assert sig.__add__(42) is NotImplemented

    def test_add_returns_signal_instance(self):
        a = Signal(np.array([1.0]), sample_rate=1)
        b = Signal(np.array([2.5]), sample_rate=1)
        mixed = a + b
        assert isinstance(mixed, Signal)
        np.testing.assert_array_equal(mixed.data, [3.5])


class TestConcat:
    """Tests for Signal.concat()."""

    def test_concat_length(self):
        a = Signal(np.ones(4), sample_rate=4)
        b = Signal(np.ones(6), sample_rate=4)
        assert len(a.concat(b)) == 10

    def test_concat_data_order(self):
        a = Signal(np.array([1.0, 2.0]), sample_rate=2)
        b = Signal(np.array([3.0, 4.0]), sample_rate=2)
        np.testing.assert_array_almost_equal(a.concat(b).data, [1.0, 2.0, 3.0, 4.0])

    def test_concat_sample_rate_preserved(self):
        a = Signal(np.ones(4), sample_rate=8000)
        b = Signal(np.ones(4), sample_rate=8000)
        assert a.concat(b).sample_rate == 8000

    def test_concat_mismatched_rate_raises(self):
        a = Signal(np.ones(4), sample_rate=8000)
        b = Signal(np.ones(4), sample_rate=44100)
        with pytest.raises(ValueError, match="sample rate"):
            a.concat(b)

    def test_concat_non_signal_raises(self):
        sig = Signal(np.ones(4), sample_rate=4)
        with pytest.raises(TypeError):
            sig.concat([1.0, 2.0])

    def test_concat_is_not_commutative(self):
        a = Signal(np.array([1.0, 2.0]), sample_rate=2)
        b = Signal(np.array([3.0, 4.0]), sample_rate=2)
        assert not np.array_equal(a.concat(b).data, b.concat(a).data)


def _three_signals() -> tuple[Signal, Signal, Signal]:
    rng = np.random.default_rng(0)
    return (
        Signal(rng.standard_normal(50), sample_rate=100),
        Signal(rng.standard_normal(30), sample_rate=100),
        Signal(rng.standard_normal(40), sample_rate=100),
    )


class TestOperators:
    """Tests for __radd__ (sum()), scalar __mul__/__rmul__ and __array_ufunc__."""

    def test_sum_matches_chained_add(self):
        a, b, c = _three_signals()
        assert sum([a, b, c]) == a + b + c

    @pytest.mark.parametrize("zero", [0, 0.0, np.float64(0), np.int64(0)])
    def test_zero_plus_signal_is_the_signal(self, zero):
        a, _, _ = _three_signals()
        assert (zero + a) is a

    @pytest.mark.parametrize("other", [1, False, 0j])
    def test_unsupported_value_plus_signal_raises(self, other):
        a, _, _ = _three_signals()
        with pytest.raises(TypeError):
            other + a

    def test_multiply_by_scalar_matches_gain(self):
        a, _, _ = _three_signals()
        assert a * 2 == a.gain(2)
        assert 2 * a == a.gain(2)
        assert np.float64(2) * a == a.gain(2)
        assert np.int64(3) * a == a.gain(3)

    def test_multiply_keeps_sign_and_fraction(self):
        a, _, _ = _three_signals()
        np.testing.assert_array_equal((a * -0.5).data, a.data * -0.5)

    @pytest.mark.parametrize("other", [True, 1j, "2"], ids=["bool", "complex", "str"])
    def test_multiply_by_unsupported_operand_raises(self, other):
        a, _, _ = _three_signals()
        with pytest.raises(TypeError):
            a * other

    def test_signal_times_signal_raises(self):
        a, _, _ = _three_signals()
        with pytest.raises(TypeError):
            a * a

    def test_signal_times_array_raises(self):
        """Without __array_ufunc__ = None, NumPy would return an array of Signals."""
        a, _, _ = _three_signals()
        with pytest.raises(TypeError):
            a * a.data
        with pytest.raises(TypeError):
            a.data * a

    def test_multiply_by_inf_raises(self):
        a, _, _ = _three_signals()
        with pytest.raises(ValueError, match="non-finite"):
            a * np.inf

    @pytest.mark.parametrize("factor", [np.inf, -np.inf, np.nan], ids=["inf", "-inf", "nan"])
    def test_non_finite_factor_error_names_the_factor(self, factor):
        """The error is about the factor, not the constructor's missing-samples hint."""
        a, _, _ = _three_signals()
        with pytest.raises(ValueError, match="Gain factor must be finite") as excinfo:
            a * factor
        assert f"non-finite value {factor}." in str(excinfo.value)
        assert "missing samples" not in str(excinfo.value)
        with pytest.raises(ValueError, match="Gain factor must be finite"):
            a.gain(factor)

    @pytest.mark.parametrize(
        "factor",
        [1j, np.complex128(1j), np.complex128(2), True, np.array(2.0), np.array([2.0])],
        ids=["complex", "np-complex", "np-complex-real", "bool", "0d-array", "1-element-array"],
    )
    def test_gain_rejects_non_real_scalar_factor(self, factor):
        """gain() raises TypeError for complex, bool and array factors.

        Without the check, a NumPy complex scalar passes math.isfinite with only a
        warning and its imaginary part is silently dropped, so gain(np.complex128(1j))
        returns zeros."""
        a, _, _ = _three_signals()
        with pytest.raises(TypeError, match="Gain factor must be a real number"):
            a.gain(factor)

    @pytest.mark.parametrize(
        "factor",
        [np.int64(3), np.float32(0.5), np.float64(2.0)],
        ids=["np-int64", "np-float32", "np-float64"],
    )
    def test_gain_accepts_numpy_real_scalars(self, factor):
        """The * operator converts to float before calling gain(), so this is the only
        test that passes NumPy scalars to gain() directly."""
        a, _, _ = _three_signals()
        assert a.gain(factor) == Signal(a.data * float(factor), a.sample_rate)


class TestEquality:
    """Tests for exact __eq__ and the deliberate lack of __hash__."""

    def test_identical_data_and_rate_are_equal(self):
        a = Signal(np.array([1.0, 2.0, 3.0]), sample_rate=10)
        b = Signal(np.array([1.0, 2.0, 3.0]), sample_rate=10)
        assert a == b
        assert not (a != b)

    def test_different_rate_is_not_equal(self):
        a = Signal(np.array([1.0, 2.0, 3.0]), sample_rate=10)
        assert a != Signal(a.data, sample_rate=11)
        # the next float after 10, so any tolerance would call these equal
        assert a != Signal(a.data, sample_rate=np.nextafter(10.0, 11.0))

    def test_different_length_is_not_equal(self):
        a = Signal(np.array([1.0, 2.0, 3.0]), sample_rate=10)
        assert a != Signal(a.data[:2], sample_rate=10)

    def test_one_changed_sample_is_not_equal(self):
        a = Signal(np.array([1.0, 2.0, 3.0]), sample_rate=10)
        assert a != Signal(np.array([1.0, 2.0, 3.5]), sample_rate=10)
        # the next float after 3, so any tolerance would call these equal
        assert a != Signal(np.array([1.0, 2.0, np.nextafter(3.0, 4.0)]), sample_rate=10)

    def test_comparison_with_array_is_plain_bool(self):
        a = Signal(np.array([1.0, 2.0, 3.0]), sample_rate=10)
        assert (a == a.data) is False
        assert (a != a.data) is True

    def test_hash_raises(self):
        a = Signal(np.array([1.0, 2.0, 3.0]), sample_rate=10)
        with pytest.raises(TypeError):
            hash(a)
        with pytest.raises(TypeError):
            {a}  # noqa: B018


class TestFinalClasses:
    """Tests that the six public classes are marked @typing.final."""

    @pytest.mark.parametrize(
        "cls", [Signal, PeakResult, Spectrum, PowerSpectrum, Spectrogram, Correlation]
    )
    def test_public_class_is_final(self, cls):
        assert getattr(cls, "__final__", False) is True


class TestAmplitudeProperties:
    """Tests for Signal.rms, Signal.rms_db, Signal.power, Signal.power_db,
    and Signal.peak_db."""

    def test_rms_full_scale_sine(self):
        sig = Signal.sine(440, duration=1.0, sample_rate=44100, amplitude=1.0)
        assert sig.rms == pytest.approx(1.0 / np.sqrt(2), rel=1e-3)

    def test_rms_constant_signal(self):
        sig = Signal(np.full(100, 2.0), sample_rate=100)
        assert sig.rms == pytest.approx(2.0)

    def test_rms_zero_signal(self):
        sig = Signal(np.zeros(100), sample_rate=100)
        assert sig.rms == pytest.approx(0.0)

    def test_rms_db_full_scale_sine(self):
        sig = Signal.sine(440, duration=1.0, sample_rate=44100, amplitude=1.0)
        # RMS of a sine = 1/√2 → 20*log10(1/√2) ≈ -3.0103 dB
        assert sig.rms_db == pytest.approx(-3.0103, abs=0.05)

    def test_rms_db_zero_signal(self):
        sig = Signal(np.zeros(100), sample_rate=100)
        assert sig.rms_db == float("-inf")

    def test_power_full_scale_sine(self):
        sig = Signal.sine(440, duration=1.0, sample_rate=44100, amplitude=1.0)
        # Power of a sine = (1/√2)² = 0.5
        assert sig.power == pytest.approx(0.5, rel=1e-3)

    def test_power_constant_signal(self):
        sig = Signal(np.full(100, 2.0), sample_rate=100)
        assert sig.power == pytest.approx(4.0)

    def test_power_zero_signal(self):
        sig = Signal(np.zeros(100), sample_rate=100)
        assert sig.power == pytest.approx(0.0)

    def test_power_is_rms_squared(self):
        sig = Signal.sine(440, duration=1.0, sample_rate=44100, amplitude=0.7)
        assert sig.power == pytest.approx(sig.rms**2)

    def test_power_db_full_scale_sine(self):
        sig = Signal.sine(440, duration=1.0, sample_rate=44100, amplitude=1.0)
        # Power = 0.5 → 10*log10(0.5) ≈ -3.0103 dB
        assert sig.power_db == pytest.approx(-3.0103, abs=0.05)

    def test_power_db_equals_rms_db(self):
        sig = Signal.sine(440, duration=1.0, sample_rate=44100, amplitude=0.7)
        assert sig.power_db == pytest.approx(sig.rms_db)

    def test_power_db_zero_signal(self):
        sig = Signal(np.zeros(100), sample_rate=100)
        assert sig.power_db == float("-inf")

    def test_peak_db_unit_amplitude(self):
        sig = Signal(np.array([1.0, -0.5, 0.2]), sample_rate=3)
        assert sig.peak_db == pytest.approx(0.0)

    def test_peak_db_half_amplitude(self):
        sig = Signal(np.array([0.5, -0.5]), sample_rate=2)
        assert sig.peak_db == pytest.approx(20 * np.log10(0.5))

    def test_peak_db_zero_signal(self):
        sig = Signal(np.zeros(10), sample_rate=10)
        assert sig.peak_db == float("-inf")


class TestRemoveDC:
    def test_remove_dc_zeroes_mean(self):
        sig = Signal(np.array([1.1, 1.5, 0.9, 1.3]), sample_rate=4)
        assert sig.remove_dc().data.mean() == pytest.approx(0.0, abs=1e-12)

    def test_remove_dc_preserves_length_and_rate(self):
        sig = Signal(np.array([1.0, 2.0, 3.0]), sample_rate=10)
        out = sig.remove_dc()
        assert len(out) == 3
        assert out.sample_rate == 10

    def test_remove_dc_zero_input_unchanged(self):
        sig = Signal(np.zeros(5), sample_rate=5)
        np.testing.assert_array_almost_equal(sig.remove_dc().data, np.zeros(5))

    def test_remove_dc_returns_new_signal(self):
        sig = Signal(np.array([1.0, 2.0, 3.0]), sample_rate=3)
        assert sig.remove_dc() is not sig


class TestReverse:
    def test_reverse_known_array(self):
        sig = Signal(np.array([1.0, 2.0, 3.0, 4.0]), sample_rate=4)
        np.testing.assert_array_equal(sig.reverse().data, [4.0, 3.0, 2.0, 1.0])

    def test_reverse_twice_is_identity(self):
        sig = Signal.sine(440, duration=0.1, sample_rate=8000)
        np.testing.assert_array_almost_equal(sig.reverse().reverse().data, sig.data)

    def test_reverse_preserves_sample_rate(self):
        sig = Signal(np.array([1.0, 2.0, 3.0]), sample_rate=42)
        assert sig.reverse().sample_rate == 42


class TestClip:
    def test_clip_clamps_above_max(self):
        sig = Signal(np.array([1.5, -0.5, 0.8]), sample_rate=3)
        out = sig.clip(-1.0, 1.0)
        assert out.data[0] == pytest.approx(1.0)

    def test_clip_clamps_below_min(self):
        sig = Signal(np.array([-1.5, 0.5, 0.3]), sample_rate=3)
        out = sig.clip(-1.0, 1.0)
        assert out.data[0] == pytest.approx(-1.0)

    def test_clip_in_range_unchanged(self):
        sig = Signal(np.array([0.3, -0.3, 0.5]), sample_rate=3)
        np.testing.assert_array_almost_equal(sig.clip(-1.0, 1.0).data, sig.data)

    def test_clip_custom_bounds(self):
        sig = Signal(np.array([0.8, 0.1, -0.2]), sample_rate=3)
        out = sig.clip(0.0, 0.5)
        assert out.data[0] == pytest.approx(0.5)
        assert out.data[2] == pytest.approx(0.0)

    def test_clip_invalid_bounds_raises(self):
        sig = Signal(np.array([1.0, 2.0]), sample_rate=2)
        with pytest.raises(ValueError):
            sig.clip(1.0, 0.5)


class TestFades:
    def test_fade_in_first_sample_is_zero(self):
        sig = Signal(np.ones(1000), sample_rate=1000)
        faded = sig.fade_in(0.5)
        assert faded.data[0] == pytest.approx(0.0)

    def test_fade_in_end_of_ramp_is_full(self):
        sig = Signal(np.ones(1000), sample_rate=1000)
        faded = sig.fade_in(0.5)  # 500-sample ramp
        # Sample at index 499 (last fade sample) should be multiplied by 1.0
        assert faded.data[499] == pytest.approx(1.0)

    def test_fade_in_beyond_signal_length_no_error(self):
        sig = Signal(np.ones(10), sample_rate=10)
        out = sig.fade_in(999.0)  # duration >> signal length
        # The fade is capped at the signal's length, so it covers every sample.
        np.testing.assert_allclose(out.data, np.linspace(0.0, 1.0, 10), rtol=0, atol=1e-12)

    def test_fade_out_last_sample_is_zero(self):
        sig = Signal(np.ones(1000), sample_rate=1000)
        faded = sig.fade_out(0.5)
        assert faded.data[-1] == pytest.approx(0.0)

    def test_fade_out_beyond_signal_length_no_error(self):
        sig = Signal(np.ones(10), sample_rate=10)
        out = sig.fade_out(999.0)
        np.testing.assert_allclose(out.data, np.linspace(1.0, 0.0, 10), rtol=0, atol=1e-12)

    def test_fade_in_on_float_noise_boundary(self):
        """0.29 s at 100 Hz is a 29-sample ramp; it used to be 28, so data[27] was 1.0."""
        faded = Signal(np.ones(100), 100).fade_in(0.29)
        assert faded.data[28] == 1.0
        assert faded.data[27] < 1.0

    def test_fade_out_on_float_noise_boundary(self):
        faded = Signal(np.ones(100), 100).fade_out(0.29)
        assert faded.data[-29] == 1.0
        assert faded.data[-28] < 1.0

    def test_fade_in_out_chain(self):
        sig = Signal.sine(440, duration=1.0, sample_rate=8000)
        out = sig.fade_in(0.05).fade_out(0.05)
        assert len(out) == len(sig)
        n = 400  # 0.05 s at 8 kHz
        ramp = np.linspace(0.0, 1.0, n)
        np.testing.assert_allclose(out.data[:n], sig.data[:n] * ramp, rtol=0, atol=1e-12)
        np.testing.assert_allclose(out.data[-n:], sig.data[-n:] * ramp[::-1], rtol=0, atol=1e-12)
        # The fades don't touch the middle, so it must match exactly.
        np.testing.assert_array_equal(out.data[n:-n], sig.data[n:-n])


class TestBandstop:
    def test_bandstop_attenuates_stopped_frequency(self):
        t = np.arange(8000) / 8000
        mixed = np.sin(2 * np.pi * 200 * t) + np.sin(2 * np.pi * 1000 * t)
        sig = Signal(mixed, sample_rate=8000)
        filtered = sig.bandstop(900, 1100)
        orig_mag = sig.fft().band_limit(950, 1050).peak_magnitude
        filt_mag = filtered.fft().band_limit(950, 1050).peak_magnitude
        assert filt_mag < orig_mag * 0.1  # at least 10x attenuation

    def test_bandstop_passes_outside_frequencies(self):
        t = np.arange(8000) / 8000
        mixed = np.sin(2 * np.pi * 200 * t) + np.sin(2 * np.pi * 1000 * t)
        sig = Signal(mixed, sample_rate=8000)
        filtered = sig.bandstop(900, 1100)
        orig_low = sig.fft().band_limit(150, 250).peak_magnitude
        filt_low = filtered.fft().band_limit(150, 250).peak_magnitude
        assert filt_low > orig_low * 0.9  # 200 Hz component largely preserved

    def test_bandstop_cutoff_out_of_range_raises(self):
        sig = Signal.sine(440, duration=0.1, sample_rate=8000)
        with pytest.raises(ValueError, match="out of range"):
            sig.bandstop(900, 5000)  # 5000 Hz > Nyquist (4000 Hz)

    def test_bandstop_preserves_length_and_removes_tone(self):
        sig = Signal.sine(440, duration=0.1, sample_rate=8000)
        out = sig.bandstop(300, 600)
        assert len(out) == len(sig)
        mid = slice(200, 600)  # away from the filtfilt edge transients
        assert np.max(np.abs(out.data[mid])) < 0.01


class TestWindow:
    """Tests for Signal.window() (applying a taper)."""

    def test_window_tapers_ends_to_zero(self):
        sig = Signal(np.ones(1000), sample_rate=1000)
        out = sig.window("hann")
        assert out.data[0] == pytest.approx(0.0, abs=1e-9)
        assert out.data[-1] == pytest.approx(0.0, abs=1e-9)

    def test_window_preserves_length_and_rate(self):
        sig = Signal.sine(440, duration=0.1, sample_rate=8000)
        out = sig.window("hamming")
        assert len(out) == len(sig)
        assert out.sample_rate == 8000

    def test_window_returns_new_signal(self):
        sig = Signal(np.ones(10), sample_rate=10)
        assert sig.window() is not sig

    def test_window_default_is_hann(self):
        sig = Signal.sine(440, duration=0.1, sample_rate=8000)
        np.testing.assert_array_equal(sig.window().data, sig.window("hann").data)

    @pytest.mark.parametrize(
        ("win", "taper"),
        [
            ("hann", np.hanning),
            ("hamming", np.hamming),
            ("blackman", np.blackman),
            ("bartlett", np.bartlett),
        ],
    )
    def test_all_windows_run(self, win, taper):
        sig = Signal.sine(440, duration=0.1, sample_rate=8000)
        np.testing.assert_array_equal(sig.window(win).data, sig.data * taper(len(sig)))

    def test_window_case_insensitive(self):
        sig = Signal.sine(440, duration=0.1, sample_rate=8000)
        np.testing.assert_array_equal(sig.window("HANN").data, sig.window("hann").data)

    def test_unknown_window_raises(self):
        sig = Signal.sine(440, duration=0.1, sample_rate=8000)
        with pytest.raises(ValueError, match="Unknown window"):
            sig.window("kaiser")

    def test_window_then_fft_preserves_peak_frequency(self):
        """sig.window(w).fft() peaks at the same frequency as fft(window=w)."""
        sig = Signal.sine(440, duration=1.0, sample_rate=8000)
        assert sig.window("hann").fft().peak_frequency == pytest.approx(440, abs=2)

    def test_window_then_fft_is_not_amplitude_equivalent(self):
        """window().fft() lacks the coherent-gain correction that fft(window=)
        applies, so its magnitude is scaled down by the window's mean (~0.5 for
        Hann). This guards against re-introducing a false 'equivalence' claim."""
        sig = Signal.sine(440, duration=1.0, sample_rate=8000, amplitude=1.0)
        corrected = sig.fft(window="hann").peak_magnitude
        plain = sig.window("hann").fft().peak_magnitude
        w = np.hanning(len(sig))
        assert plain == pytest.approx(corrected * w.mean(), rel=1e-3)
        assert corrected == pytest.approx(1.0, abs=0.05)


class TestConvolve:
    """Tests for Signal.convolve()."""

    def test_matches_numpy_full(self):
        sig = Signal(np.array([1.0, 2.0, 3.0]), sample_rate=3)
        kernel = np.array([0.0, 1.0, 0.5])
        out = sig.convolve(kernel, mode="full")
        np.testing.assert_array_almost_equal(
            out.data, np.convolve([1.0, 2.0, 3.0], [0.0, 1.0, 0.5], mode="full")
        )

    def test_same_mode_preserves_length(self):
        sig = Signal(np.arange(10, dtype=float), sample_rate=10)
        out = sig.convolve(np.ones(3) / 3, mode="same")
        assert len(out) == len(sig)

    def test_full_mode_length(self):
        sig = Signal(np.ones(5), sample_rate=5)
        out = sig.convolve(np.ones(3), mode="full")
        assert len(out) == 5 + 3 - 1

    def test_moving_average_smooths(self):
        sig = Signal(np.array([0.0, 10.0, 0.0, 10.0, 0.0]), sample_rate=5)
        out = sig.convolve(np.ones(3) / 3, mode="same")
        # The smoothed signal should have lower peak-to-peak spread
        assert np.ptp(out.data) < np.ptp(sig.data)

    def test_accepts_signal_argument(self):
        a = Signal(np.array([1.0, 2.0, 3.0]), sample_rate=4)
        b = Signal(np.array([1.0, 0.0]), sample_rate=4)
        out = a.convolve(b)
        np.testing.assert_allclose(out.data, np.convolve(a.data, b.data), rtol=0, atol=1e-12)
        assert out.sample_rate == 4

    def test_preserves_sample_rate(self):
        sig = Signal(np.ones(5), sample_rate=8000)
        assert sig.convolve(np.ones(3)).sample_rate == 8000

    def test_mismatched_sample_rate_raises(self):
        a = Signal(np.ones(5), sample_rate=8000)
        b = Signal(np.ones(3), sample_rate=44100)
        with pytest.raises(ValueError, match="sample rate"):
            a.convolve(b)

    def test_non_1d_kernel_raises(self):
        sig = Signal(np.ones(5), sample_rate=5)
        with pytest.raises(ValueError, match="1-D"):
            sig.convolve(np.ones((3, 3)))

    def test_valid_mode_kernel_longer_than_signal_raises(self):
        sig = Signal(np.ones(3), sample_rate=5)
        with pytest.raises(ValueError, match="mode='valid'"):
            sig.convolve(np.ones(5), mode="valid")


class TestCorrelate:
    """Tests for Signal.correlate() and Signal.time_delay()."""

    def test_correlate_returns_correlation(self):
        a = Signal(np.array([1.0, 2.0, 3.0]), sample_rate=3)
        b = Signal(np.array([0.0, 1.0, 0.5]), sample_rate=3)
        corr = a.correlate(b)
        assert isinstance(corr, Correlation)
        assert corr.sample_rate == 3.0

    def test_correlate_full_length(self):
        a = Signal(np.ones(5), sample_rate=5)
        b = Signal(np.ones(3), sample_rate=5)
        assert len(a.correlate(b)) == 5 + 3 - 1

    def test_correlate_matches_scipy(self):
        from scipy.signal import correlate as sp_correlate

        a = Signal(np.array([1.0, 2.0, 3.0, 4.0]), sample_rate=4)
        b = Signal(np.array([0.0, 1.0, 0.5]), sample_rate=4)
        np.testing.assert_array_almost_equal(
            a.correlate(b).values, sp_correlate(a.data, b.data, mode="full")
        )

    @pytest.mark.parametrize("mode", ["full", "same", "valid"])
    @pytest.mark.parametrize("n_other", [50, 51])
    @pytest.mark.parametrize("n_self", [101, 100])
    def test_lags_are_correct_in_every_mode(self, n_self, n_other, mode):
        """Every value sits at its true lag, so a copy delayed by 10 samples peaks at +10.

        The expected lags are worked out from the full correlation, not taken from
        scipy.signal.correlation_lags. That function is one sample too high in
        "same" mode when len(self) is odd and len(other) is even, so a 101-sample
        signal correlated with a 50-sample one would peak at 11 samples, not 10.
        """
        sr = 1000
        base = np.random.default_rng(0).standard_normal(101)
        a = Signal(np.concatenate([np.zeros(10), base[: n_self - 10]]), sr)
        b = Signal(base[:n_other], sr)
        corr = a.correlate(b, mode=mode)
        np.testing.assert_array_equal(
            corr.values, scipy_signal.correlate(a.data, b.data, mode=mode)
        )
        full = scipy_signal.correlate(a.data, b.data, mode="full")
        for lag, value in zip(corr.lags, corr.values, strict=True):
            assert value == full[round(lag * sr) + n_other - 1]
        assert corr.peak_lag == 10 / sr

    def test_time_delay_survives_polarity_inversion(self):
        """An inverted echo still gives the right delay.

        0.2.1 took the plain maximum of the correlation and returned 0.339 s
        for this input.
        """
        a = Signal(np.random.default_rng(0).standard_normal(1000), 1000)
        b = Signal(-np.concatenate([np.zeros(100), a.data[:-100]]), 1000)
        assert b.time_delay(a) == pytest.approx(0.1)
        assert b.correlate(a).peak_value < 0

    def test_time_delay_of_a_steady_tone_can_match_an_inverted_copy(self):
        """By default, a 10 Hz tone delayed by 0.03 s matches an inverted copy at -0.02 s."""
        t = np.arange(1000) / 1000
        tone = Signal(np.sin(2 * np.pi * 10 * t), 1000)
        delayed = Signal(np.sin(2 * np.pi * 10 * (t - 0.03)), 1000)
        assert delayed.time_delay(tone) == pytest.approx(-0.02)
        assert delayed.time_delay(tone, allow_inverted=False) == pytest.approx(0.03)

    @pytest.mark.parametrize("delay", [10, 30, 45, -10, -30, -45])
    def test_max_delay_finds_the_right_match_of_a_repeating_signal(self, delay):
        """Without the limit, a 10 Hz tone with harmonics can match a whole period away."""

        def wave(samples, phase):
            angle = 2 * np.pi * samples / 100 + phase
            return sum(np.sin(k * angle) / k for k in (1, 2, 3, 4))

        n = np.arange(1000)
        for phase in np.linspace(0.01, 2 * np.pi, 24, endpoint=False):
            tone, delayed = Signal(wave(n, phase), 1000), Signal(wave(n - delay, phase), 1000)
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                found = delayed.time_delay(tone, max_delay=0.049, allow_inverted=False)
            assert found == pytest.approx(delay / 1000, abs=0.0011)  # within one sample

    def test_max_delay_is_inclusive_in_both_directions(self):
        """0.29 s at 100 Hz is 28.999999999999996 samples, and must still reach lag 29."""
        base = np.random.default_rng(0).standard_normal(200)
        sent = Signal(base, 100)
        received = Signal(np.concatenate([np.zeros(29), base[:-29]]), 100)
        assert received.time_delay(sent, max_delay=0.29) == pytest.approx(0.29)
        assert sent.time_delay(received, max_delay=0.29) == pytest.approx(-0.29)

    def test_max_delay_with_signals_of_different_lengths(self):
        pulse = np.random.default_rng(0).standard_normal(50)
        recording = np.zeros(1000)
        recording[200:250] = pulse
        long, short = Signal(recording, 1000), Signal(pulse, 1000)
        assert long.time_delay(short, max_delay=0.25) == pytest.approx(0.2)
        assert short.time_delay(long, max_delay=0.25) == pytest.approx(-0.2)
        assert long.time_delay(short, max_delay=100) == pytest.approx(0.2)

    @pytest.mark.parametrize("delay", [30, -30])
    def test_max_delay_below_the_real_delay_raises_if_the_peak_is_cut_off(self, delay):
        n = np.arange(1000)
        tone = Signal(np.sin(2 * np.pi * n / 100), 1000)
        delayed = Signal(np.sin(2 * np.pi * (n - delay) / 100), 1000)
        with pytest.raises(ValueError, match=r"still rising at max_delay=0\.01 s"):
            delayed.time_delay(tone, max_delay=0.01, allow_inverted=False)

    @pytest.mark.parametrize("sign", [1, -1])
    def test_max_delay_below_the_real_delay_warns_of_a_stronger_match(self, sign):
        base = np.random.default_rng(0).standard_normal(1000)
        sent = Signal(base, 1000)
        received = Signal(sign * np.concatenate([np.zeros(200), base[:-200]]), 1000)
        with pytest.warns(UserWarning, match=r"beyond max_delay=0\.1 s") as caught:
            received.time_delay(sent, max_delay=0.1)
        assert caught[0].filename == __file__  # points at the caller, not the library
        with pytest.warns(UserWarning, match="much stronger match"):
            sent.time_delay(received, max_delay=0.1)

    @pytest.mark.parametrize("max_delay", [0, -0.1, 0.0005, np.nan, np.inf])
    def test_invalid_max_delay_raises(self, max_delay):
        sig = Signal.noise(duration=0.1, sample_rate=1000, seed=0)
        with pytest.raises(ValueError, match=r"at least one sample \(0\.001 s\)"):
            sig.time_delay(sig, max_delay=max_delay)

    def test_time_delay_does_not_mistake_rounding_error_for_a_positive_match(self):
        """SciPy correlates long signals by FFT, which leaves tiny rounding errors instead of 0."""
        sent, received = np.zeros(5000), np.zeros(5000)
        sent[100:400] = np.hanning(300)
        received[2500:2800] = -np.hanning(300)
        with pytest.raises(ValueError, match="No match"):
            Signal(received, 1000).time_delay(Signal(sent, 1000), allow_inverted=False)

    def test_time_delay_of_a_silent_signal_raises(self):
        silence = Signal(np.zeros(100), 1000)
        noise = Signal.noise(duration=0.1, sample_rate=1000, seed=0)
        with pytest.raises(ValueError, match="neither signal is silent"):
            noise.time_delay(silence)

    def test_time_delay_positive_when_self_lags(self):
        sr = 1000
        rng = np.random.default_rng(0)
        base = rng.standard_normal(500)
        delayed = np.concatenate([np.zeros(100), base[:-100]])  # 0.1 s later
        a = Signal(delayed, sample_rate=sr)
        b = Signal(base, sample_rate=sr)
        assert a.time_delay(b) == pytest.approx(0.1, abs=1e-6)

    def test_time_delay_sign_is_antisymmetric(self):
        sr = 1000
        rng = np.random.default_rng(1)
        base = rng.standard_normal(500)
        delayed = np.concatenate([np.zeros(50), base[:-50]])
        a = Signal(delayed, sample_rate=sr)
        b = Signal(base, sample_rate=sr)
        assert a.time_delay(b) == pytest.approx(-b.time_delay(a))

    def test_time_delay_identical_signals_is_zero(self):
        sig = Signal.noise(duration=0.5, sample_rate=1000, seed=7)
        assert sig.time_delay(sig) == pytest.approx(0.0)

    def test_time_delay_accepts_array(self):
        sr = 1000
        rng = np.random.default_rng(2)
        base = rng.standard_normal(300)
        a = Signal(np.concatenate([np.zeros(30), base[:-30]]), sample_rate=sr)
        assert a.time_delay(base) == pytest.approx(0.03, abs=1e-6)

    def test_time_delay_finds_delays_longer_than_half_the_signal(self):
        """Every lag is searched, not just those within half a signal of zero."""
        sr = 1000
        base = np.random.default_rng(3).standard_normal(1000)
        a = Signal(np.concatenate([np.zeros(700), base[:300]]), sample_rate=sr)
        b = Signal(base, sample_rate=sr)
        assert a.time_delay(b) == pytest.approx(0.7)
        assert b.time_delay(a) == pytest.approx(-0.7)

    def test_mismatched_sample_rate_raises(self):
        a = Signal(np.ones(5), sample_rate=8000)
        b = Signal(np.ones(3), sample_rate=44100)
        with pytest.raises(ValueError, match="sample rate"):
            a.time_delay(b)


class TestFindPeaks:
    def test_finds_peak_times(self):
        # Three pulses at 0.1 s, 0.3 s and 0.6 s
        sr = 1000
        data = np.zeros(1000)
        data[[100, 300, 600]] = 1.0
        sig = Signal(data, sample_rate=sr)
        peaks = sig.find_peaks()
        np.testing.assert_allclose(peaks.times, [0.1, 0.3, 0.6])

    def test_reports_peak_heights(self):
        sr = 1000
        data = np.zeros(500)
        data[100] = 0.8
        data[300] = 0.4
        sig = Signal(data, sample_rate=sr)
        peaks = sig.find_peaks()
        np.testing.assert_allclose(peaks.times, [0.1, 0.3])
        np.testing.assert_allclose(peaks.heights, [0.8, 0.4])

    def test_result_unpacks_and_has_length(self):
        sr = 1000
        data = np.zeros(500)
        data[[100, 300]] = 1.0
        sig = Signal(data, sample_rate=sr)
        result = sig.find_peaks()
        assert len(result) == 2
        times, heights = result
        np.testing.assert_allclose(times, [0.1, 0.3])
        np.testing.assert_allclose(heights, [1.0, 1.0])

    def test_min_height_filters_small_peaks(self):
        sr = 1000
        data = np.zeros(500)
        data[100] = 1.0
        data[300] = 0.2  # below threshold
        sig = Signal(data, sample_rate=sr)
        peaks = sig.find_peaks(min_height=0.5)
        np.testing.assert_allclose(peaks.times, [0.1])

    def test_min_distance_merges_close_peaks(self):
        sr = 1000
        data = np.zeros(500)
        data[100] = 1.0
        data[110] = 0.9  # 0.01 s after the first, lower
        sig = Signal(data, sample_rate=sr)
        # Without a distance constraint, both are returned.
        assert len(sig.find_peaks()) == 2
        # With a 0.05 s minimum spacing, only the taller one survives.
        peaks = sig.find_peaks(min_distance=0.05)
        np.testing.assert_allclose(peaks.times, [0.1])

    def test_returns_empty_for_flat_signal(self):
        sig = Signal(np.zeros(100), sample_rate=100)
        peaks = sig.find_peaks()
        assert len(peaks) == 0
        assert len(peaks.times) == 0
        assert len(peaks.heights) == 0

    def test_negative_min_distance_raises(self):
        sig = Signal(np.zeros(100), sample_rate=100)
        with pytest.raises(ValueError, match="non-negative"):
            sig.find_peaks(min_distance=-0.1)
