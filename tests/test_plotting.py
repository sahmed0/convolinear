"""Smoke tests for the plotting methods (matplotlib Agg backend via conftest)."""

import inspect

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.axes import Axes

from convolinear import Signal, Spectrogram


class TestSignalPlot:
    def test_returns_axes(self):
        sig = Signal.sine(440, 0.1, 8000)
        ax = sig.plot()
        assert isinstance(ax, Axes)
        line = ax.lines[0]
        np.testing.assert_array_equal(line.get_xdata(), sig.time_axis)
        np.testing.assert_array_equal(line.get_ydata(), sig.data)

    def test_title_and_xlabel_applied(self):
        ax = Signal.sine(440, 0.1, 8000).plot(title="My signal", xlabel="seconds")
        assert ax.get_title() == "My signal"
        assert ax.get_xlabel() == "seconds"

    def test_draws_on_supplied_axes(self):
        _, ax = plt.subplots()
        returned = Signal.sine(440, 0.1, 8000).plot(ax=ax)
        assert returned is ax


class TestSpectrumPlot:
    def test_returns_axes(self):
        spec = Signal.sine(440, 0.1, 8000).fft()
        ax = spec.plot(max_freq=1000, log_scale=True)
        assert isinstance(ax, Axes)
        keep = spec.frequencies <= 1000
        line = ax.lines[0]
        np.testing.assert_array_equal(line.get_xdata(), spec.frequencies[keep])
        np.testing.assert_array_equal(line.get_ydata(), spec.magnitudes[keep])
        assert ax.get_yscale() == "log"

    def test_draws_on_supplied_axes(self):
        _, ax = plt.subplots()
        returned = Signal.sine(440, 0.1, 8000).fft().plot(ax=ax)
        assert returned is ax


class TestSpectrogramPlot:
    def test_returns_axes_db_scale(self):
        spec = Signal.sine(440, 0.5, 8000).spectrogram()
        ax = spec.plot(db_scale=True)
        assert isinstance(ax, Axes)
        plotted = np.asarray(ax.collections[0].get_array())
        assert plotted.shape == spec.shape
        # Zeros are raised to a small floor so the log never gives -inf.
        # The floor doesn't affect the loudest cell.
        assert np.isfinite(plotted).all()
        assert plotted.max() == pytest.approx(20 * np.log10(spec.magnitudes.max()))

    def test_returns_axes_linear_scale(self):
        spec = Signal.sine(440, 0.5, 8000).spectrogram()
        ax = spec.plot(db_scale=False)
        assert isinstance(ax, Axes)
        plotted = np.asarray(ax.collections[0].get_array())
        np.testing.assert_array_equal(plotted, spec.magnitudes)

    def test_draws_on_supplied_axes(self):
        _, ax = plt.subplots()
        returned = Signal.sine(440, 0.5, 8000).spectrogram().plot(ax=ax)
        assert returned is ax

    def test_axes_are_in_seconds_and_hz(self):
        """Each cell is centred on its frame time and bin frequency."""
        spec = Signal.sine(100, 1.0, 1000).spectrogram(segment_length=100)
        ax = spec.plot()
        dt = spec.times[1] - spec.times[0]
        df = spec.frequencies[1] - spec.frequencies[0]
        assert ax.get_xlim() == pytest.approx((spec.times[0] - dt / 2, spec.times[-1] + dt / 2))
        assert ax.get_ylim() == pytest.approx(
            (spec.frequencies[0] - df / 2, spec.frequencies[-1] + df / 2)
        )

    def test_max_freq_masks_frequency_rows_not_time_columns(self):
        """max_freq selects rows (axis 0); the time axis must survive intact.

        A Spectrogram's values are 2-D (frequency x time), so masking the wrong
        axis would trim time instead - or raise, when the two axes differ in
        length. Comparing against the expected slice also pins the direction of
        the mask, which a shape-only assertion would not.
        """
        spec = Signal.sine(100.0, duration=1.0, sample_rate=1000.0).spectrogram(segment_length=64)
        max_freq = 200.0

        ax = spec.plot(max_freq=max_freq, db_scale=False)

        plotted = np.asarray(ax.collections[0].get_array())
        expected = spec.magnitudes[spec.frequencies <= max_freq]
        assert 0 < expected.shape[0] < spec.shape[0]  # the mask really trims
        assert plotted.shape == expected.shape
        assert plotted.shape[1] == len(spec.times)
        np.testing.assert_allclose(plotted, expected)

    def test_without_max_freq_every_bin_is_plotted(self):
        """The max_freq=None path must pass both arrays through untouched."""
        spec = Signal.sine(100.0, duration=1.0, sample_rate=1000.0).spectrogram(segment_length=64)

        plotted = np.asarray(spec.plot(db_scale=False).collections[0].get_array())

        assert plotted.shape == spec.shape
        np.testing.assert_allclose(plotted, spec.magnitudes)

    def test_db_scale_floors_at_120_db_below_the_peak(self):
        """A silent cell is drawn at the floor, so the floor's depth is visible."""
        mags = np.ones((4, 5))
        mags[1, 1] = 0.0
        spec = Spectrogram(np.arange(4.0), np.arange(5.0), mags)

        drawn = spec.plot().collections[0].get_array()

        assert np.min(drawn) == pytest.approx(-120)


class TestSpectrogramDynamicRange:
    def test_colour_range_is_the_top_n_db_below_the_loudest_point(self):
        spec = Signal.noise(0.5, 8000, seed=0).spectrogram()
        mesh = spec.plot(dynamic_range=60).collections[0]
        low, high = mesh.get_clim()
        assert high == pytest.approx(float(np.max(mesh.get_array())))
        assert high - low == pytest.approx(60)

    def test_leaving_it_out_keeps_the_automatic_range(self):
        """Without dynamic_range the colours span exactly the values drawn.

        The values span only 20 dB, so none of them reach the 120 dB floor. If
        the plot ever cropped the colours to 120 dB by default, the span would
        be 120 dB instead of 20.
        """
        mags = np.logspace(0, 1, 20).reshape(4, 5)
        spec = Spectrogram(np.arange(4.0), np.arange(5.0), mags)
        mesh = spec.plot().collections[0]
        low, high = mesh.get_clim()
        drawn = mesh.get_array()
        assert low == pytest.approx(float(np.min(drawn)))
        assert high == pytest.approx(float(np.max(drawn)))
        assert high - low == pytest.approx(20)

    def test_is_keyword_only_and_earlier_parameters_stay_positional(self):
        """dynamic_range must be passed by name, so its position is not part of the API.

        The parameters before it keep their positions, so existing positional
        calls such as plot(..., ax) still work.
        """
        params = inspect.signature(Spectrogram.plot).parameters
        assert params["dynamic_range"].kind is inspect.Parameter.KEYWORD_ONLY
        positional = [
            name for name, p in params.items() if p.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
        ]
        assert positional == [
            "self",
            "title",
            "xlabel",
            "ylabel",
            "max_freq",
            "db_scale",
            "colorbar",
            "cmap",
            "ax",
        ]

    def test_rejects_linear_scale(self):
        spec = Signal.sine(440, 0.5, 8000).spectrogram()
        with pytest.raises(ValueError, match="needs db_scale=True"):
            spec.plot(db_scale=False, dynamic_range=60)

    @pytest.mark.parametrize("bad", [0, -10, float("nan"), float("inf")])
    def test_rejects_non_positive_or_non_finite(self, bad):
        spec = Signal.sine(440, 0.5, 8000).spectrogram()
        with pytest.raises(ValueError, match="must be a finite positive number of dB"):
            spec.plot(dynamic_range=bad)

    def test_range_wider_than_120_db_shows_real_values(self):
        """Values are normally raised to a floor 120 dB below the peak.

        A wider range moves the floor down, so the bottom colour shows real
        values, not floored ones.
        """
        spec = Signal.sine(440, 0.5, 8000).spectrogram()
        mesh = spec.plot(dynamic_range=200).collections[0]
        low, high = mesh.get_clim()
        assert np.min(mesh.get_array()) == pytest.approx(low)
        assert high - low == pytest.approx(200)

    def test_huge_range_still_colours_zero_values(self):
        """At 1e6 dB the floor would round to zero, and log10(0) is -inf.

        matplotlib hides a -inf cell, leaving a blank hole in the picture.
        """
        mags = np.ones((4, 5))
        mags[1, 1] = 0.0
        spec = Spectrogram(np.arange(4.0), np.arange(5.0), mags)
        drawn = spec.plot(dynamic_range=1e6).collections[0].get_array()
        assert not np.ma.is_masked(drawn)
        assert np.isfinite(np.ma.getdata(drawn)).all()

    def test_range_within_120_db_keeps_the_usual_floor(self):
        spec = Signal.sine(440, 0.5, 8000).spectrogram()
        usual = np.min(spec.plot().collections[0].get_array())
        with_range = np.min(spec.plot(dynamic_range=60).collections[0].get_array())
        assert with_range == pytest.approx(usual)

    def test_loudest_point_is_found_within_max_freq(self):
        """The top of the colour range is the loudest point left after cropping.

        Cropping at 150 Hz cuts off a 200 Hz tone, so the top of the range drops
        to the faint spill-over from the tone that is still shown.
        """
        spec = Signal.sine(200, 1.0, 8000).spectrogram()

        full_high = spec.plot(dynamic_range=40).collections[0].get_clim()[1]
        mesh = spec.plot(dynamic_range=40, max_freq=150).collections[0]
        band_low, band_high = mesh.get_clim()

        assert band_high == pytest.approx(float(np.max(mesh.get_array())))
        # The spill-over is about 26 dB quieter than the tone, so a drop of
        # more than 20 dB shows the top of the range really moved.
        assert band_high < full_high - 20
        assert band_high - band_low == pytest.approx(40)


class TestPowerSpectrumPlot:
    def test_returns_axes(self):
        psd = Signal.sine(50.0, 4.0, 1000.0).psd()
        ax = psd.plot()
        assert isinstance(ax, Axes)
        assert len(ax.lines) == 1
        np.testing.assert_array_equal(ax.lines[0].get_ydata(), psd.power)
        assert ax.get_yscale() == "log"

    def test_max_freq_limits_both_axes_together(self):
        """The frequency axis and the power values must be trimmed in step."""
        psd = Signal.sine(50.0, duration=4.0, sample_rate=1000.0).psd(segment_length=256)
        max_freq = 100.0

        ax = psd.plot(max_freq=max_freq, log_scale=False)

        keep = psd.frequencies <= max_freq
        assert 0 < keep.sum() < len(psd)  # the mask really trims
        line = ax.lines[0]
        np.testing.assert_allclose(line.get_xdata(), psd.frequencies[keep])
        np.testing.assert_allclose(line.get_ydata(), psd.power[keep])


class TestCorrelationPlot:
    def test_draws_on_supplied_axes(self):
        corr = Signal.noise(0.1, 1000, seed=0).correlate(Signal.noise(0.05, 1000, seed=1))
        _, ax = plt.subplots()
        assert corr.plot(ax=ax) is ax

    def test_line_is_values_against_lags(self):
        corr = Signal.noise(0.1, 1000, seed=0).correlate(Signal.noise(0.05, 1000, seed=1))
        line = corr.plot().lines[0]
        np.testing.assert_array_equal(line.get_xdata(), corr.lags)
        np.testing.assert_array_equal(line.get_ydata(), corr.values)

    def test_default_xlabel_is_lag(self):
        sig = Signal.noise(0.1, 1000, seed=0)
        assert sig.correlate(sig).plot().get_xlabel() == "Lag (s)"
