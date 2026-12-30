"""convolinear - Fluent signal processing for Python, one line at a time."""

from .correlation import Correlation
from .power_spectrum import PowerSpectrum
from .signal import PeakResult, Signal
from .spectrogram import Spectrogram
from .spectrum import Spectrum

__version__ = "0.3.0rc1"
__all__ = ["Correlation", "PeakResult", "PowerSpectrum", "Signal", "Spectrogram", "Spectrum"]
