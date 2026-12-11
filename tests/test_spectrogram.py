"""Tests for Signal.spectrogram() and the Spectrogram class."""

import numpy as np
import pytest

from convolinear import Signal, Spectrogram


class TestSpectrogram:
    """Tests for Signal.spectrogram() and the Spectrogram class."""

    def test_returns_spectrogram(self):
        sig = Signal.sine(1000, duration=1.0, sample_rate=8000)
        spec = sig.spectrogram()
        assert isinstance(spec, Spectrogram)
        assert spec.magnitudes.shape == (len(spec.frequencies), len(spec.times))
        assert spec.frequencies[0] == 0
        assert spec.frequencies[-1] == pytest.approx(8000 / 2)

    def test_rejects_zero_frequency_bins(self):
        with pytest.raises(ValueError, match="at least one frequency bin"):
            Spectrogram(np.array([]), np.array([0.0, 1.0]), np.empty((0, 2)))

    def test_rejects_zero_time_frames(self):
        with pytest.raises(ValueError, match="one time frame"):
            Spectrogram(np.array([0.0, 1.0]), np.array([]), np.empty((2, 0)))

    def test_shape_consistency(self):
        sig = Signal.sine(1000, duration=1.0, sample_rate=8000)
        spec = sig.spectrogram(segment_length=256)
        assert spec.magnitudes.shape == (len(spec.frequencies), len(spec.times))
        assert spec.shape == spec.magnitudes.shape
        assert len(spec) == len(spec.times)

    def test_magnitudes_are_read_only(self):
        sig = Signal.sine(1000, duration=1.0, sample_rate=8000)
        spec = sig.spectrogram(segment_length=256)
        with pytest.raises(ValueError):
            spec.magnitudes[0, 0] = 1.0

    def test_construction_does_not_freeze_callers_array(self):
        mags = np.ones((2, 2))
        spec = Spectrogram(np.array([0.0, 1.0]), np.array([0.0, 1.0]), mags)
        mags[0, 0] = 5.0  # caller still owns their array
        assert spec.magnitudes[0, 0] == 1.0

    def test_frequency_axis_spans_to_nyquist(self):
        sig = Signal.sine(1000, duration=1.0, sample_rate=8000)
        spec = sig.spectrogram()
        assert spec.frequencies[0] == pytest.approx(0.0)
        assert spec.frequencies[-1] == pytest.approx(4000.0)

    def test_detects_tone_frequency(self):
        sig = Signal.sine(1000, duration=1.0, sample_rate=8000)
        spec = sig.spectrogram(segment_length=512)
        dominant = np.median(spec.peak_frequency_over_time())
        assert dominant == pytest.approx(1000, abs=20)

    def test_magnitude_scaling_matches_fft_convention(self):
        """A unit-amplitude sine should read magnitude ~1 (like Signal.fft)."""
        sig = Signal.sine(1000, duration=1.0, sample_rate=8000, amplitude=1.0)
        spec = sig.spectrogram(segment_length=512)
        assert float(spec.magnitudes.max()) == pytest.approx(1.0, abs=0.1)

    def test_tracks_chirp_upward(self):
        """A rising chirp's dominant frequency should increase over time."""
        sig = Signal.from_function(
            lambda t: np.sin(2 * np.pi * (200 + 800 * t) * t),
            duration=2.0,
            sample_rate=8000,
        )
        pf = sig.spectrogram(segment_length=256).peak_frequency_over_time()
        # Compare the average of the first quarter to the last quarter
        q = len(pf) // 4
        assert pf[:q].mean() < pf[-q:].mean()

    def test_segment_longer_than_signal_is_clamped(self):
        sig = Signal.sine(1000, duration=0.01, sample_rate=8000)  # 80 samples
        spec = sig.spectrogram(segment_length=1024)
        # Clamped to one 80-sample segment: 80 // 2 + 1 bins in a single frame.
        assert spec.magnitudes.shape == (len(spec.frequencies), len(spec.times)) == (41, 1)
        assert spec.frequencies[0] == 0
        assert spec.frequencies[-1] == pytest.approx(8000 / 2)

    def test_unknown_window_raises(self):
        sig = Signal.sine(1000, duration=0.1, sample_rate=8000)
        with pytest.raises(ValueError, match="Unknown window"):
            sig.spectrogram(window="kaiser")

    @pytest.mark.parametrize("bad_overlap", [-0.1, 1.0, 1.5])
    def test_invalid_overlap_raises(self, bad_overlap):
        sig = Signal.sine(1000, duration=0.1, sample_rate=8000)
        with pytest.raises(ValueError, match="overlap"):
            sig.spectrogram(overlap=bad_overlap)

    def test_shape_mismatch_raises(self):
        with pytest.raises(ValueError, match="shape"):
            Spectrogram(
                frequencies=np.array([0.0, 1.0]),
                times=np.array([0.0, 1.0, 2.0]),
                magnitudes=np.zeros((2, 2)),  # wrong: should be (2, 3)
            )

    def test_rejects_non_finite_magnitudes(self):
        magnitudes = np.ones((3, 4))
        magnitudes[1, 2] = np.inf
        with pytest.raises(ValueError, match="non-finite") as excinfo:
            Spectrogram(np.arange(3.0), np.arange(4.0), magnitudes)
        assert "index (1, 2)" in str(excinfo.value)

    def test_repr(self):
        sig = Signal.sine(1000, duration=1.0, sample_rate=8000)
        text = repr(sig.spectrogram())
        assert "Spectrogram" in text and "Hz" in text
