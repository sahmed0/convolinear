"""Tests for the Correlation class (construction, properties, peak and repr)."""

import re

import numpy as np
import pytest

from convolinear import Correlation


class TestCorrelationConstruction:
    def test_rejects_non_1d_values(self):
        with pytest.raises(ValueError, match=re.escape("values must be 1-D, got shape (2, 2).")):
            Correlation(np.zeros((2, 2)), np.zeros((2, 2)), 10)

    def test_rejects_shape_mismatch(self):
        with pytest.raises(
            ValueError,
            match=re.escape("lags and values must have the same shape, got (4,) and (3,)."),
        ):
            Correlation(np.arange(4.0), np.arange(3.0), 10)

    def test_rejects_empty(self):
        with pytest.raises(
            ValueError, match=re.escape("Correlation must contain at least one lag.")
        ):
            Correlation([], [], 10)

    def test_rejects_non_finite_lags(self):
        with pytest.raises(ValueError, match="Correlation lags contains 1 non-finite"):
            Correlation([0.0, np.inf], [1.0, 2.0], 10)

    def test_rejects_non_finite_values(self):
        with pytest.raises(ValueError, match="Correlation values contains 1 non-finite"):
            Correlation([0.0, 0.1], [np.nan, 2.0], 10)

    @pytest.mark.parametrize("rate", [0, -5.0, float("nan"), float("inf")])
    def test_rejects_bad_sample_rate(self, rate):
        with pytest.raises(
            ValueError,
            match=re.escape(f"sample_rate must be a finite positive number, got {rate}."),
        ):
            Correlation([0.0, 0.1], [1.0, 2.0], rate)

    def test_lags_and_values_are_read_only(self):
        corr = Correlation(np.arange(3.0), np.arange(3.0), 10)
        with pytest.raises(ValueError):
            corr.lags[0] = 1.0
        with pytest.raises(ValueError):
            corr.values[0] = 1.0

    def test_does_not_freeze_callers_array(self):
        lags = np.arange(3.0)
        values = np.ones(3)
        Correlation(lags, values, 10)
        values[0] = 5.0  # caller still owns its array
        assert values[0] == 5.0


class TestCorrelationProperties:
    def test_len_is_number_of_lags(self):
        # test_correlate_full_length in test_signal.py also checks len(). This
        # one stays so that someone reading only this file can see len() is tested.
        assert len(Correlation(np.arange(7.0), np.ones(7), 10)) == 7

    def test_repr(self):
        corr = Correlation([-0.2, -0.1, 0.0, 0.1], [0.5, 3.0, 1.0, -0.5], 10)
        assert repr(corr) == "Correlation(lags=4, lag_range=(-0.2, 0.1) s, peak_lag=-0.1 s)"

    def test_sample_rate_is_float(self):
        corr = Correlation([0.0], [1.0], 8000)
        assert corr.sample_rate == 8000.0
        assert isinstance(corr.sample_rate, float)

    def test_peak_is_first_value_furthest_from_zero_and_keeps_sign(self):
        """-5 and 5 are both furthest from zero: the first one wins and keeps its minus sign."""
        corr = Correlation([-0.1, 0.0, 0.1, 0.2], [2.0, -5.0, 4.0, 5.0], 10)
        assert corr.peak_lag == 0.0
        assert corr.peak_value == -5.0
