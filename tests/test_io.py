"""Tests for Signal file round-trips and pandas/numpy import-export."""

import io

import numpy as np
import pytest

from convolinear import Signal


def _stream_after_prefix(payload: bytes) -> io.BytesIO:
    """A stream holding ``payload`` after 64 other bytes, positioned at ``payload``.

    Without buffering, SciPy's WAV and MAT readers, pyarrow and libsndfile (for
    FLAC) all fail on this stream. The prefix is 64 bytes because SciPy's WAV
    reader only fails when the offset is at least the size of the sample data
    plus 8 bytes. NumPy reads .npy and .npz at any offset, so the
    ``from_numpy()`` tests only check the documented behaviour.
    """
    prefix = bytes(64)
    buf = io.BytesIO(prefix + payload)
    buf.seek(len(prefix))
    return buf


class _UnseekableSource(io.RawIOBase):
    """A read-only stream that cannot seek, like a socket or an HTTP body."""

    def __init__(self, payload: bytes):
        self._buf = io.BytesIO(payload)

    def readable(self):
        return True

    def readinto(self, b):
        return self._buf.readinto(b)


class _UnseekableSink(io.RawIOBase):
    """A write-only stream that cannot seek, like a socket or a zip entry."""

    def __init__(self):
        self.received = bytearray()

    def writable(self):
        return True

    def write(self, b):
        self.received += b
        return len(b)


class TestFromCSV:
    def _write_csv(self, tmp_path, rows: str) -> str:
        p = tmp_path / "test.csv"
        p.write_text(rows)
        return str(p)

    def test_explicit_sample_rate(self, tmp_path):
        path = self._write_csv(tmp_path, "value\n1.0\n2.0\n3.0\n4.0\n")
        sig = Signal.from_csv(path, value_column="value", sample_rate=100)
        assert len(sig) == 4
        assert sig.sample_rate == 100
        np.testing.assert_array_almost_equal(sig.data, [1.0, 2.0, 3.0, 4.0])

    def test_infer_rate_from_numeric_time_column(self, tmp_path):
        path = self._write_csv(tmp_path, "t,value\n0.0,1.0\n0.01,2.0\n0.02,3.0\n0.03,4.0\n")
        sig = Signal.from_csv(path, value_column="value", time_column="t")
        assert sig.sample_rate == 100

    def test_infer_rate_from_datetime_column(self, tmp_path):
        path = self._write_csv(
            tmp_path,
            "ts,value\n"
            "2024-01-01 00:00:00.000,1.0\n"
            "2024-01-01 00:00:00.010,2.0\n"
            "2024-01-01 00:00:00.020,3.0\n"
            "2024-01-01 00:00:00.030,4.0\n",
        )
        sig = Signal.from_csv(path, value_column="value", time_column="ts")
        assert sig.sample_rate == 100

    def test_missing_value_column_raises(self, tmp_path):
        path = self._write_csv(tmp_path, "v\n1.0\n2.0\n")
        with pytest.raises(ValueError, match="not found"):
            Signal.from_csv(path, value_column="nonexistent", sample_rate=10)

    def test_no_rate_and_no_time_column_raises(self, tmp_path):
        path = self._write_csv(tmp_path, "value\n1.0\n2.0\n")
        with pytest.raises(ValueError, match="sample_rate"):
            Signal.from_csv(path, value_column="value")

    def test_blank_value_cell_raises(self, tmp_path):
        """A blank cell loads as NaN and is rejected at construction.

        Two columns, because pandas skips a blank *line*: a single-column file
        would never produce the NaN.
        """
        path = self._write_csv(tmp_path, "a,value\n0,1.0\n1,\n2,3.0\n")
        with pytest.raises(ValueError, match="non-finite"):
            Signal.from_csv(path, value_column="value", sample_rate=100)

    def test_reads_binary_file_object(self):
        buf = io.BytesIO(b"t,value\n0.0,1.0\n0.01,2.0\n0.02,3.0\n0.03,4.0\n")
        sig = Signal.from_csv(buf, value_column="value", time_column="t")
        assert sig.sample_rate == 100
        np.testing.assert_array_equal(sig.data, [1.0, 2.0, 3.0, 4.0])

    def test_reads_text_file_object(self):
        buf = io.StringIO("value\n1.0\n2.0\n")
        sig = Signal.from_csv(buf, value_column="value", sample_rate=10)
        np.testing.assert_array_equal(sig.data, [1.0, 2.0])


class TestFromNumpy:
    def test_from_array(self):
        arr = np.array([1.0, 2.0, 3.0])
        sig = Signal.from_numpy(arr, sample_rate=10)
        np.testing.assert_array_almost_equal(sig.data, arr)
        assert sig.sample_rate == 10

    def test_from_npy_file(self, tmp_path):
        arr = np.array([0.5, -0.5, 1.0, -1.0])
        path = str(tmp_path / "data.npy")
        np.save(path, arr)
        sig = Signal.from_numpy(path, sample_rate=50)
        np.testing.assert_array_almost_equal(sig.data, arr)

    def test_from_npz_file(self, tmp_path):
        arr = np.array([1.0, 2.0, 3.0])
        path = str(tmp_path / "data.npz")
        np.savez(path, signal=arr)
        sig = Signal.from_numpy(path, sample_rate=50)
        np.testing.assert_array_almost_equal(sig.data, arr)

    def test_2d_array_selects_column(self):
        arr = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]])
        sig = Signal.from_numpy(arr, sample_rate=10, column=1)
        np.testing.assert_array_almost_equal(sig.data, [10.0, 20.0, 30.0])

    def test_2d_array_out_of_range_raises(self):
        arr = np.array([[1.0, 2.0], [3.0, 4.0]])
        with pytest.raises(ValueError, match="out of range"):
            Signal.from_numpy(arr, sample_rate=10, column=5)

    def test_reads_npy_file_object_from_current_position(self):
        arr = np.array([[1.0, 10.0], [2.0, 20.0]])
        npy = io.BytesIO()
        np.save(npy, arr)
        buf = _stream_after_prefix(npy.getvalue())
        sig = Signal.from_numpy(buf, sample_rate=50, column=1)
        np.testing.assert_array_equal(sig.data, [10.0, 20.0])
        assert not buf.closed

    def test_reads_npz_file_object_first_array(self):
        npz = io.BytesIO()
        np.savez(npz, first=np.array([1.0, 2.0]), second=np.array([3.0]))
        sig = Signal.from_numpy(_stream_after_prefix(npz.getvalue()), sample_rate=50)
        np.testing.assert_array_equal(sig.data, [1.0, 2.0])

    def test_empty_npz_file_object_raises(self):
        npz = io.BytesIO()
        np.savez(npz)
        with pytest.raises(ValueError, match="contains no arrays"):
            Signal.from_numpy(io.BytesIO(npz.getvalue()), sample_rate=50)

    def test_reads_unseekable_file_object(self):
        npy = io.BytesIO()
        np.save(npy, np.array([1.0, 2.0]))
        sig = Signal.from_numpy(_UnseekableSource(npy.getvalue()), sample_rate=50)
        np.testing.assert_array_equal(sig.data, [1.0, 2.0])

    def test_pandas_label_named_read_is_still_an_array(self):
        import pandas as pd

        # pandas exposes a column or index label as an attribute, so these have a
        # `read` attribute. They also have __array__, so they must load as arrays,
        # not be taken for file objects.
        series = pd.Series([1.0, 2.0], index=["read", "b"])
        frame = pd.DataFrame({"read": [1.0, 2.0], "x": [3.0, 4.0]})
        np.testing.assert_array_equal(Signal.from_numpy(series, sample_rate=10).data, [1.0, 2.0])
        sig = Signal.from_numpy(frame, sample_rate=10, column=1)
        np.testing.assert_array_equal(sig.data, [3.0, 4.0])


class TestFromPandas:
    def test_from_series_explicit_rate(self):
        import pandas as pd

        series = pd.Series([1.0, 2.0, 3.0, 4.0])
        sig = Signal.from_pandas(series, sample_rate=100)
        assert sig.sample_rate == 100
        np.testing.assert_array_almost_equal(sig.data, [1.0, 2.0, 3.0, 4.0])

    def test_from_dataframe_with_column(self):
        import pandas as pd

        df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]})
        sig = Signal.from_pandas(df, column="b", sample_rate=10)
        np.testing.assert_array_almost_equal(sig.data, [4.0, 5.0, 6.0])

    def test_dataframe_without_column_raises(self):
        import pandas as pd

        df = pd.DataFrame({"a": [1.0, 2.0]})
        with pytest.raises(ValueError, match="column"):
            Signal.from_pandas(df, sample_rate=10)

    def test_infer_rate_from_datetime_index(self):
        import pandas as pd

        index = pd.date_range("2024-01-01", periods=4, freq="10ms")
        series = pd.Series([1.0, 2.0, 3.0, 4.0], index=index)
        sig = Signal.from_pandas(series)
        assert sig.sample_rate == pytest.approx(100)

    def test_infer_rate_from_numeric_index(self):
        import pandas as pd

        series = pd.Series([1.0, 2.0, 3.0, 4.0], index=[0.0, 0.01, 0.02, 0.03])
        sig = Signal.from_pandas(series)
        assert sig.sample_rate == pytest.approx(100)

    def test_wrong_type_raises(self):
        with pytest.raises(TypeError, match="Series or DataFrame"):
            Signal.from_pandas([1.0, 2.0, 3.0], sample_rate=10)


class TestFromMatlab:
    def _make_mat(self, tmp_path, data: dict) -> str:
        from scipy.io import savemat

        path = str(tmp_path / "test.mat")
        savemat(path, data)
        return path

    def test_explicit_variable_and_rate(self, tmp_path):
        path = self._make_mat(tmp_path, {"sig": np.array([1.0, 2.0, 3.0])})
        s = Signal.from_matlab(path, variable="sig", sample_rate=100)
        np.testing.assert_array_almost_equal(s.data, [1.0, 2.0, 3.0])
        assert s.sample_rate == 100

    def test_sample_rate_from_variable(self, tmp_path):
        path = self._make_mat(tmp_path, {"sig": np.array([1.0, 2.0, 3.0]), "Fs": 500})
        s = Signal.from_matlab(path, variable="sig", sample_rate_variable="Fs")
        assert s.sample_rate == 500

    def test_auto_detect_single_variable(self, tmp_path):
        path = self._make_mat(tmp_path, {"my_signal": np.array([1.0, 2.0, 3.0])})
        s = Signal.from_matlab(path, sample_rate=100)
        np.testing.assert_array_almost_equal(s.data, [1.0, 2.0, 3.0])

    def test_ambiguous_variables_raises(self, tmp_path):
        path = self._make_mat(
            tmp_path, {"sig1": np.array([1.0, 2.0]), "sig2": np.array([3.0, 4.0])}
        )
        with pytest.raises(ValueError, match="Multiple"):
            Signal.from_matlab(path, sample_rate=100)

    def test_missing_variable_raises(self, tmp_path):
        path = self._make_mat(tmp_path, {"sig": np.array([1.0, 2.0])})
        with pytest.raises(ValueError, match="not found"):
            Signal.from_matlab(path, variable="nonexistent", sample_rate=100)

    def test_no_sample_rate_raises(self, tmp_path):
        path = self._make_mat(tmp_path, {"sig": np.array([1.0, 2.0])})
        with pytest.raises(ValueError, match="sample_rate"):
            Signal.from_matlab(path, variable="sig")

    def test_multichannel_selects_column(self, tmp_path):
        arr = np.column_stack([np.array([1.0, 2.0, 3.0]), np.array([10.0, 20.0, 30.0])])
        path = self._make_mat(tmp_path, {"data": arr})
        s = Signal.from_matlab(path, variable="data", sample_rate=100, column=1)
        np.testing.assert_array_almost_equal(s.data, [10.0, 20.0, 30.0])

    def test_reads_file_object_from_current_position(self):
        from scipy.io import savemat

        mat = io.BytesIO()
        savemat(mat, {"sig": np.array([1.0, 2.0, 3.0]), "Fs": 500})
        buf = _stream_after_prefix(mat.getvalue())
        s = Signal.from_matlab(buf, variable="sig", sample_rate_variable="Fs")
        np.testing.assert_array_equal(s.data, [1.0, 2.0, 3.0])
        assert s.sample_rate == 500
        assert not buf.closed


class TestRateFromDataframe:
    def test_explicit_sample_rate_takes_precedence(self):
        import pandas as pd

        df = pd.DataFrame({"t": [0.0, 0.01, 0.02, 0.03], "v": [1.0, 2.0, 3.0, 4.0]})
        rate = Signal._rate_from_dataframe(df, time_column="t", sample_rate=500)
        assert rate == 500

    def test_infer_from_numeric_time_column(self):
        import pandas as pd

        df = pd.DataFrame({"t": [0.0, 0.01, 0.02, 0.03], "v": [1.0, 2.0, 3.0, 4.0]})
        rate = Signal._rate_from_dataframe(df, time_column="t", sample_rate=None)
        assert rate == pytest.approx(100)

    def test_infer_from_datetime_string_column(self):
        import pandas as pd

        df = pd.DataFrame(
            {
                "ts": [
                    "2024-01-01 00:00:00.000",
                    "2024-01-01 00:00:00.010",
                    "2024-01-01 00:00:00.020",
                    "2024-01-01 00:00:00.030",
                ],
                "v": [1.0, 2.0, 3.0, 4.0],
            }
        )
        rate = Signal._rate_from_dataframe(df, time_column="ts", sample_rate=None)
        assert rate == pytest.approx(100)

    def test_missing_time_column_raises(self):
        import pandas as pd

        df = pd.DataFrame({"v": [1.0, 2.0, 3.0]})
        with pytest.raises(ValueError, match="not found"):
            Signal._rate_from_dataframe(df, time_column="nonexistent", sample_rate=None)

    def test_no_rate_no_time_column_raises(self):
        import pandas as pd

        df = pd.DataFrame({"v": [1.0, 2.0, 3.0]})
        with pytest.raises(ValueError, match="sample_rate"):
            Signal._rate_from_dataframe(df, time_column=None, sample_rate=None)

    def test_single_row_raises(self):
        import pandas as pd

        df = pd.DataFrame({"t": [0.0], "v": [1.0]})
        with pytest.raises(ValueError):
            Signal._rate_from_dataframe(df, time_column="t", sample_rate=None)

    def test_non_increasing_timestamps_raises(self):
        import pandas as pd

        df = pd.DataFrame({"t": [0.0, 0.02, 0.01, 0.03], "v": [1.0, 2.0, 3.0, 4.0]})
        with pytest.raises(ValueError, match="increasing"):
            Signal._rate_from_dataframe(df, time_column="t", sample_rate=None)


class TestFromAudio:
    def _write_audio(self, tmp_path, data: np.ndarray, sample_rate: int, filename: str) -> str:
        import soundfile as sf

        path = str(tmp_path / filename)
        # Use FLOAT subtype for WAV to avoid 16-bit PCM quantization error
        fmt = "WAV" if filename.endswith(".wav") else None
        subtype = "FLOAT" if filename.endswith(".wav") else None
        sf.write(path, data, sample_rate, format=fmt, subtype=subtype)
        return path

    def test_loads_mono_wav(self, tmp_path):
        data = np.array([0.5, -0.5, 1.0, -1.0])
        path = self._write_audio(tmp_path, data, 8000, "mono.wav")
        sig = Signal.from_audio(path)
        assert sig.sample_rate == 8000
        np.testing.assert_array_almost_equal(sig.data, data)

    def test_stereo_to_mono(self, tmp_path):
        ch1 = np.array([1.0, 0.0, -1.0, 0.0])
        ch2 = np.array([0.0, 1.0, 0.0, -1.0])
        stereo = np.column_stack([ch1, ch2])
        path = self._write_audio(tmp_path, stereo, 8000, "stereo.wav")
        sig = Signal.from_audio(path)
        expected = (ch1 + ch2) / 2
        np.testing.assert_array_almost_equal(sig.data, expected)

    def test_loads_flac_file(self, tmp_path):
        data = np.array([0.1, 0.2, 0.3, -0.1])
        path = self._write_audio(tmp_path, data, 44100, "test.flac")
        sig = Signal.from_audio(path)
        assert sig.sample_rate == 44100
        np.testing.assert_array_almost_equal(sig.data, data, decimal=5)

    def test_returns_signal_instance(self, tmp_path):
        data = np.linspace(-0.5, 0.5, 100)
        path = self._write_audio(tmp_path, data, 1000, "ramp.wav")
        sig = Signal.from_audio(path)
        assert isinstance(sig, Signal)
        assert sig.sample_rate == 1000
        np.testing.assert_array_almost_equal(sig.data, data)

    def test_double_precision_wav_keeps_full_precision(self, tmp_path):
        """A 64-bit float file loads exactly, not rounded to 32-bit floats."""
        import soundfile as sf

        data = np.array([0.1, -0.3, 1 / 3])
        path = str(tmp_path / "double.wav")
        sf.write(path, data, 8000, subtype="DOUBLE")
        np.testing.assert_array_equal(Signal.from_audio(path).data, data)

    def test_reads_flac_file_object_from_current_position(self):
        import soundfile as sf

        # FLAC rather than WAV: libsndfile happens to read a WAV stream that is
        # not at position 0, but fails on a FLAC one ("flac decoder lost sync").
        data = np.array([0.1, 0.2, 0.3, -0.1])
        flac = io.BytesIO()
        sf.write(flac, data, 44100, format="FLAC")
        buf = _stream_after_prefix(flac.getvalue())
        sig = Signal.from_audio(buf)
        assert sig.sample_rate == 44100
        np.testing.assert_array_almost_equal(sig.data, data, decimal=4)
        assert not buf.closed


class TestFromParquet:
    def _write_parquet(self, tmp_path, df) -> str:
        path = str(tmp_path / "test.parquet")
        df.to_parquet(path)
        return path

    def test_explicit_sample_rate(self, tmp_path):
        import pandas as pd

        df = pd.DataFrame({"value": [1.0, 2.0, 3.0, 4.0]})
        path = self._write_parquet(tmp_path, df)
        sig = Signal.from_parquet(path, value_column="value", sample_rate=100)
        assert sig.sample_rate == 100
        np.testing.assert_array_almost_equal(sig.data, [1.0, 2.0, 3.0, 4.0])

    def test_infer_rate_from_numeric_time_column(self, tmp_path):
        import pandas as pd

        df = pd.DataFrame({"t": [0.0, 0.01, 0.02, 0.03], "value": [1.0, 2.0, 3.0, 4.0]})
        path = self._write_parquet(tmp_path, df)
        sig = Signal.from_parquet(path, value_column="value", time_column="t")
        assert sig.sample_rate == 100

    def test_infer_rate_from_datetime_column(self, tmp_path):
        import pandas as pd

        df = pd.DataFrame(
            {
                "ts": [
                    "2024-01-01 00:00:00.000",
                    "2024-01-01 00:00:00.010",
                    "2024-01-01 00:00:00.020",
                    "2024-01-01 00:00:00.030",
                ],
                "value": [1.0, 2.0, 3.0, 4.0],
            }
        )
        path = self._write_parquet(tmp_path, df)
        sig = Signal.from_parquet(path, value_column="value", time_column="ts")
        assert sig.sample_rate == 100

    def test_missing_value_column_raises(self, tmp_path):
        import pandas as pd

        df = pd.DataFrame({"value": [1.0, 2.0]})
        path = self._write_parquet(tmp_path, df)
        with pytest.raises(ValueError, match="not found"):
            Signal.from_parquet(path, value_column="nonexistent", sample_rate=10)

    def test_no_rate_no_time_column_raises(self, tmp_path):
        import pandas as pd

        df = pd.DataFrame({"value": [1.0, 2.0]})
        path = self._write_parquet(tmp_path, df)
        with pytest.raises(ValueError, match="sample_rate"):
            Signal.from_parquet(path, value_column="value")

    def test_reads_file_object_from_current_position(self):
        import pandas as pd

        parquet = io.BytesIO()
        pd.DataFrame({"t": [0.0, 0.01, 0.02, 0.03], "value": [1.0, 2.0, 3.0, 4.0]}).to_parquet(
            parquet
        )
        buf = _stream_after_prefix(parquet.getvalue())
        sig = Signal.from_parquet(buf, value_column="value", time_column="t")
        assert sig.sample_rate == 100
        np.testing.assert_array_equal(sig.data, [1.0, 2.0, 3.0, 4.0])
        assert not buf.closed


class TestFromWav:
    def test_loads_mono_wav(self, tmp_path):
        from scipy.io import wavfile

        data = np.array([0.5, -0.5, 0.25, -0.25], dtype=np.float32)
        path = str(tmp_path / "mono.wav")
        wavfile.write(path, 8000, data)
        sig = Signal.from_wav(path)
        assert sig.sample_rate == 8000
        np.testing.assert_array_almost_equal(sig.data, data, decimal=5)

    def test_stereo_to_mono(self, tmp_path):
        from scipy.io import wavfile

        ch1 = np.array([1.0, 0.0, -1.0, 0.0], dtype=np.float32)
        ch2 = np.array([0.0, 1.0, 0.0, -1.0], dtype=np.float32)
        stereo = np.column_stack([ch1, ch2])
        path = str(tmp_path / "stereo.wav")
        wavfile.write(path, 8000, stereo)
        sig = Signal.from_wav(path)
        assert len(sig) == 4
        np.testing.assert_array_almost_equal(sig.data, (ch1 + ch2) / 2, decimal=5)

    def test_integer_normalization(self, tmp_path):
        from scipy.io import wavfile

        # Signed PCM divides by |min| (32768), so -32768 maps to exactly -1.0
        # and +32767 lands just inside the range at 32767/32768.
        data = np.array([32767, -32768, 16384], dtype=np.int16)
        path = str(tmp_path / "int16.wav")
        wavfile.write(path, 44100, data)
        sig = Signal.from_wav(path)
        assert sig.data[0] == pytest.approx(32767 / 32768)
        assert sig.data[1] == -1.0

    def test_int16_wav_full_scale(self, tmp_path):
        from scipy.io import wavfile

        # Full-scale negative sample must reach exactly -1.0 (not below).
        data = np.array([-32768, 0, 32767, -16384], dtype=np.int16)
        path = str(tmp_path / "int16_full.wav")
        wavfile.write(path, 44100, data)
        sig = Signal.from_wav(path)
        assert sig.data.min() == -1.0
        assert np.all(sig.data >= -1.0)
        assert np.all(sig.data <= 1.0)

    def test_uint8_wav_decodes_offset_binary(self, tmp_path):
        from scipy.io import wavfile

        # 8-bit WAV is unsigned offset-binary (silence = 128). A sine mapped
        # into [0, 255] must decode back centred on 0, not on 0.5.
        t = np.arange(8000) / 8000
        sine = np.sin(2 * np.pi * 200 * t)
        raw = (sine * 127 + 128).astype(np.uint8)
        path = str(tmp_path / "uint8.wav")
        wavfile.write(path, 8000, raw)
        sig = Signal.from_wav(path)

        assert abs(sig.data.mean()) < 0.02
        assert np.all(sig.data >= -1.0)
        assert np.all(sig.data <= 1.0)
        # A correct decode leaves no dominant DC bin.
        spec = sig.fft()
        assert spec.peak_frequency == pytest.approx(200, abs=2)

    def test_reads_binary_file_object(self):
        from scipy.io import wavfile

        data = np.array([16384, -16384, 8192, 0], dtype=np.int16)
        buf = io.BytesIO()
        wavfile.write(buf, 8000, data)
        sig = Signal.from_wav(io.BytesIO(buf.getvalue()))
        assert sig.sample_rate == 8000
        np.testing.assert_array_equal(sig.data, data / 32768)

    def test_reads_file_object_from_current_position(self):
        from scipy.io import wavfile

        data = np.array([16384, -16384], dtype=np.int16)
        wav = io.BytesIO()
        wavfile.write(wav, 8000, data)
        buf = _stream_after_prefix(wav.getvalue())
        sig = Signal.from_wav(buf)
        np.testing.assert_array_equal(sig.data, data / 32768)
        assert not buf.closed

    def test_24bit_wav_normalises_to_full_scale(self):
        import wave

        # scipy returns 24-bit PCM in int32 shifted up 8 bits, so the scale is
        # 2**31, not 2**23. Dividing by 2**23 would make every sample 256 times
        # too large; 2**23 - 1 must come back as (2**23 - 1) / 2**23.
        samples = [2**23 - 1, -(2**23), 2**22, 0]
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(3)
            w.setframerate(8000)
            w.writeframes(b"".join(s.to_bytes(3, "little", signed=True) for s in samples))
        sig = Signal.from_wav(io.BytesIO(buf.getvalue()))
        np.testing.assert_array_equal(sig.data, np.array(samples) / 2**23)

    def test_float_wav_keeps_samples_beyond_full_scale(self, tmp_path):
        from scipy.io import wavfile

        data = np.array([1.5, -2.0, 0.5], dtype=np.float32)
        path = str(tmp_path / "hot.wav")
        wavfile.write(path, 8000, data)
        np.testing.assert_array_equal(Signal.from_wav(path).data, data)


class TestToWav:
    def test_roundtrip_sample_rate(self, tmp_path):
        from scipy.io import wavfile

        sig = Signal.sine(440, duration=0.1, sample_rate=8000)
        path = str(tmp_path / "out.wav")
        sig.to_wav(path)
        sr, _ = wavfile.read(path)
        assert sr == 8000

    def test_returns_self(self, tmp_path):
        sig = Signal.sine(440, duration=0.1, sample_rate=8000)
        path = str(tmp_path / "out.wav")
        result = sig.to_wav(path)
        assert result is sig

    def test_data_approximately_preserved(self, tmp_path):
        from scipy.io import wavfile

        sig = Signal(np.array([0.5, -0.5, 0.25, -0.25]), sample_rate=8000)
        path = str(tmp_path / "out.wav")
        sig.to_wav(path)
        _, raw = wavfile.read(path)
        recovered = raw.astype(np.float64) / 32768
        np.testing.assert_array_almost_equal(recovered, sig.data, decimal=3)

    def test_integer_valued_float_rate_writes(self, tmp_path):
        from scipy.io import wavfile

        sig = Signal(np.array([0.1, 0.2, 0.3]), sample_rate=8000.0)
        path = str(tmp_path / "out.wav")
        sig.to_wav(path)
        sr, _ = wavfile.read(path)
        assert sr == 8000

    @pytest.mark.parametrize("bad_rate", [0.5, 44100.5])
    def test_non_integer_rate_raises_with_guidance(self, tmp_path, bad_rate):
        sig = Signal(np.array([0.1, 0.2, 0.3]), sample_rate=bad_rate)
        path = str(tmp_path / "out.wav")
        with pytest.raises(ValueError, match=r"integer sample rate|Resample first"):
            sig.to_wav(path)

    def test_roundtrip_is_exact_on_16bit_levels(self):
        # Each sample is an exact multiple of 1/32768, so rounding loses nothing.
        data = np.array([0.5, -0.5, 0.25, -1.0, 1 / 32768])
        buf = io.BytesIO()
        Signal(data, sample_rate=8000).to_wav(buf)
        reloaded = Signal.from_wav(io.BytesIO(buf.getvalue()))
        np.testing.assert_array_equal(reloaded.data, data)

    def test_rounds_to_nearest_16bit_level(self, tmp_path):
        from scipy.io import wavfile

        # Truncating would pull these towards zero: [100, -100, 100].
        sig = Signal(np.array([100.7, -100.7, 100.2]) / 32768, sample_rate=8000)
        path = str(tmp_path / "out.wav")
        sig.to_wav(path)
        _, raw = wavfile.read(path)
        np.testing.assert_array_equal(raw, [101, -101, 100])

    def test_full_scale_positive_clips_to_int16_max(self, tmp_path):
        from scipy.io import wavfile

        # +1.0 * 32768 is one past int16 max; it must clip, not wrap to -32768.
        sig = Signal(np.array([1.0, 2.0, -2.0]), sample_rate=8000)
        path = str(tmp_path / "out.wav")
        sig.to_wav(path)
        _, raw = wavfile.read(path)
        np.testing.assert_array_equal(raw, [32767, 32767, -32768])

    def test_writes_to_binary_file_object(self):
        sig = Signal(np.array([0.5, -0.5, 0.25, -0.25]), sample_rate=8000)
        buf = io.BytesIO()
        sig.to_wav(buf)
        reloaded = Signal.from_wav(io.BytesIO(buf.getvalue()))
        assert reloaded.sample_rate == 8000
        np.testing.assert_allclose(reloaded.data, sig.data, atol=1 / 32767)

    def test_writes_after_existing_stream_content(self):
        # scipy alone patches the header at absolute offset 4, overwriting the prefix.
        sig = Signal(np.array([0.5, -0.5]), sample_rate=8000)
        buf = io.BytesIO()
        buf.write(b"prefix")
        sig.to_wav(buf)
        written = buf.getvalue()
        assert written[:6] == b"prefix"
        reloaded = Signal.from_wav(io.BytesIO(written[6:]))
        np.testing.assert_allclose(reloaded.data, sig.data, atol=1 / 32767)
        assert not buf.closed

    def test_writes_to_unseekable_stream(self):
        sig = Signal(np.array([0.5, -0.5]), sample_rate=8000)
        sink = _UnseekableSink()
        sig.to_wav(sink)
        reloaded = Signal.from_wav(io.BytesIO(bytes(sink.received)))
        assert reloaded.sample_rate == 8000
        np.testing.assert_allclose(reloaded.data, sig.data, atol=1 / 32767)


class TestToDataframe:
    def test_default_columns(self):
        sig = Signal(np.array([0.5, -0.5, 0.25]), sample_rate=10)
        df = sig.to_dataframe()
        assert list(df.columns) == ["time", "amplitude"]
        np.testing.assert_array_almost_equal(df["amplitude"].to_numpy(), sig.data)
        np.testing.assert_array_almost_equal(df["time"].to_numpy(), sig.time_axis)

    def test_custom_column_names(self):
        sig = Signal.sine(440, duration=0.1, sample_rate=8000)
        df = sig.to_dataframe(value_column="volts", time_column="t_s")
        assert list(df.columns) == ["t_s", "volts"]

    def test_omit_time_column(self):
        sig = Signal(np.array([1.0, 2.0, 3.0]), sample_rate=10)
        df = sig.to_dataframe(time_column=None)
        assert list(df.columns) == ["amplitude"]

    def test_row_count_matches_signal(self):
        sig = Signal.sine(440, duration=0.1, sample_rate=8000)
        assert len(sig.to_dataframe()) == len(sig)

    def test_roundtrip_through_from_pandas(self):
        sig = Signal.sine(440, duration=0.1, sample_rate=8000)
        df = sig.to_dataframe(time_index=True)
        recovered = Signal.from_pandas(df, column="amplitude")
        assert recovered.sample_rate == pytest.approx(sig.sample_rate)
        np.testing.assert_array_almost_equal(recovered.data, sig.data)

    def test_time_index_named(self):
        sig = Signal(np.array([1.0, 2.0, 3.0]), sample_rate=10)
        df = sig.to_dataframe(time_index=True)
        assert df.index.name == "time"
        np.testing.assert_array_almost_equal(df.index.to_numpy(), sig.time_axis)


class TestToNumpy:
    def test_default_returns_samples(self):
        sig = Signal(np.array([0.5, -0.5, 0.25]), sample_rate=10)
        arr = sig.to_numpy()
        assert arr.ndim == 1
        np.testing.assert_array_almost_equal(arr, sig.data)

    def test_default_is_a_copy(self):
        sig = Signal(np.array([1.0, 2.0, 3.0]), sample_rate=10)
        arr = sig.to_numpy()
        arr[0] = 999.0
        assert sig.data[0] == 1.0

    def test_copy_false_returns_view(self):
        sig = Signal(np.array([1.0, 2.0, 3.0]), sample_rate=10)
        arr = sig.to_numpy(copy=False)
        assert arr is sig.data

    def test_include_time_shape(self):
        sig = Signal(np.array([0.5, -0.5, 0.25]), sample_rate=10)
        arr = sig.to_numpy(include_time=True)
        assert arr.shape == (3, 2)
        np.testing.assert_array_almost_equal(arr[:, 0], sig.time_axis)
        np.testing.assert_array_almost_equal(arr[:, 1], sig.data)

    def test_roundtrip_through_from_numpy(self):
        sig = Signal.sine(440, duration=0.1, sample_rate=8000)
        arr = sig.to_numpy(include_time=True)
        recovered = Signal.from_numpy(arr, sample_rate=sig.sample_rate, column=1)
        np.testing.assert_array_almost_equal(recovered.data, sig.data)


class TestDailyDataRegression:
    """Loading daily-sampled data must yield
    the true sub-1 Hz rate (1/86400) instead of collapsing to zero."""

    def test_from_pandas_daily_datetime_index(self):
        import pandas as pd

        index = pd.date_range("2024-01-01", periods=30, freq="D")
        series = pd.Series(np.arange(30, dtype=np.float64), index=index)
        sig = Signal.from_pandas(series)
        assert sig.sample_rate == pytest.approx(1 / 86400)

    def test_from_csv_iso_date_time_column(self, tmp_path):
        import pandas as pd

        dates = pd.date_range("2024-01-01", periods=30, freq="D")
        rows = "date,value\n" + "\n".join(
            f"{d.date().isoformat()},{i}" for i, d in enumerate(dates)
        )
        path = tmp_path / "daily.csv"
        path.write_text(rows)
        sig = Signal.from_csv(str(path), value_column="value", time_column="date")
        assert sig.sample_rate == pytest.approx(1 / 86400)


class TestTimestampValidation:
    """Rate inference uses the mean interval and rejects gaps, for every loader."""

    def test_quantised_timestamps_infer_true_rate(self):
        """0.2.1 used the median interval: 360 Hz with ms timestamps read as 333.3 Hz."""
        import pandas as pd

        t = np.round(np.arange(3600) / 360, 3)
        sig = Signal.from_pandas(pd.Series(np.sin(2 * np.pi * 10 * t), index=t))
        assert sig.sample_rate == pytest.approx(360, rel=1e-4)
        assert sig.fft().peak_frequency == pytest.approx(10, abs=0.1)

    def test_quantised_timestamps_from_csv(self, tmp_path):
        import pandas as pd

        t = np.round(np.arange(3600) / 360, 3)
        path = tmp_path / "quantised.csv"
        pd.DataFrame({"t": t, "value": np.sin(2 * np.pi * 10 * t)}).to_csv(path, index=False)
        sig = Signal.from_csv(str(path), value_column="value", time_column="t")
        assert sig.sample_rate == pytest.approx(360, rel=1e-4)

    def test_gap_in_daily_index_raises(self):
        """0.2.1 absorbed the 7-day hole and compressed the time axis silently."""
        import pandas as pd

        index = pd.DatetimeIndex(
            ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-10", "2024-01-11"]
        )
        with pytest.raises(ValueError, match="not uniformly spaced") as excinfo:
            Signal.from_pandas(pd.Series(np.arange(5.0), index=index))
        assert "4 of 4 intervals" in str(excinfo.value)
        assert "rows 2 and 3" in str(excinfo.value)

    def test_one_missing_sample_in_100_raises(self):
        import pandas as pd

        index = np.delete(np.arange(100.0), 50)
        with pytest.raises(ValueError, match="not uniformly spaced") as excinfo:
            Signal.from_pandas(pd.Series(np.zeros(99), index=index))
        assert "1 of 98 intervals" in str(excinfo.value)
        assert "rows 49 and 50" in str(excinfo.value)

    def test_business_days_raise_and_explicit_rate_loads(self):
        import pandas as pd

        series = pd.Series(np.arange(20.0), index=pd.bdate_range("2024-01-01", periods=20))
        with pytest.raises(ValueError, match="not uniformly spaced") as excinfo:
            Signal.from_pandas(series)
        assert "sample_rate explicitly" in str(excinfo.value)
        sig = Signal.from_pandas(series, sample_rate=1 / 86400)
        assert sig.sample_rate == 1 / 86400

    def test_monthly_index_loads(self):
        """Months vary from 28 to 31 days, well within 50% of the mean interval."""
        import pandas as pd

        index = pd.date_range("2000-01-01", periods=24, freq="MS")
        sig = Signal.from_pandas(pd.Series(np.arange(24.0), index=index))
        assert sig.sample_rate == pytest.approx(1 / (30.44 * 86400), rel=0.01)

    def test_reversed_numeric_index_raises(self):
        """0.2.1 raised 'Sample rate must be a finite positive number, got -1.0.'"""
        import pandas as pd

        series = pd.Series([1.0, 2.0, 3.0, 4.0], index=[3.0, 2.0, 1.0, 0.0])
        with pytest.raises(ValueError, match="increasing"):
            Signal.from_pandas(series)

    def test_unsorted_datetime_index_raises(self):
        """0.2.1 did not check DatetimeIndex ordering at all."""
        import pandas as pd

        index = pd.DatetimeIndex(["2024-01-01", "2024-01-03", "2024-01-02", "2024-01-04"])
        with pytest.raises(ValueError, match="increasing"):
            Signal.from_pandas(pd.Series(np.arange(4.0), index=index))

    def test_duplicate_timestamps_raise(self):
        import pandas as pd

        index = pd.DatetimeIndex(["2024-01-01", "2024-01-02", "2024-01-02", "2024-01-03"])
        with pytest.raises(ValueError, match="increasing"):
            Signal.from_pandas(pd.Series(np.arange(4.0), index=index))

    def test_blank_datetime_cell_raises(self, tmp_path):
        path = tmp_path / "gappy.csv"
        path.write_text("ts,value\n2024-01-01,1.0\n,2.0\n2024-01-03,3.0\n2024-01-04,4.0\n")
        with pytest.raises(ValueError, match="missing values"):
            Signal.from_csv(str(path), value_column="value", time_column="ts")

    @pytest.mark.parametrize(
        "missing",
        [[0], [99], [0, 1, 98, 99]],
        ids=["first row", "last row", "two rows at each end"],
    )
    def test_missing_timestamps_at_the_ends_can_be_dropped(self, missing):
        """Rows missing a timestamp at the start or end can be dropped, leaving an even signal."""
        import pandas as pd

        # 100 rows, so index 99 is the last row.
        times = pd.Series(pd.date_range("2024-01-01", periods=100, freq="10ms"))
        times[missing] = pd.NaT
        series = pd.Series(np.arange(100.0), index=pd.DatetimeIndex(times))
        with pytest.raises(ValueError, match="missing values"):
            Signal.from_pandas(series)
        assert Signal.from_pandas(series[series.index.notna()]).sample_rate == 100.0

    def test_missing_timestamp_in_the_middle_cannot_be_dropped(self):
        """Dropping a row in the middle leaves a gap in the timestamps, which is rejected."""
        import pandas as pd

        times = pd.Series(pd.date_range("2024-01-01", periods=100, freq="10ms"))
        times[50] = pd.NaT  # a row in the middle
        series = pd.Series(np.arange(100.0), index=pd.DatetimeIndex(times))
        with pytest.raises(ValueError, match="missing values"):
            Signal.from_pandas(series)
        # Without that row, the timestamps skip 10 ms.
        with pytest.raises(ValueError, match="not uniformly spaced"):
            Signal.from_pandas(series[series.index.notna()])

    def test_missing_timestamp_in_the_middle_can_be_filled_in(self):
        """Interpolating the missing timestamp restores the 10 ms spacing."""
        import pandas as pd

        times = pd.Series(pd.date_range("2024-01-01", periods=100, freq="10ms"))
        times[50] = pd.NaT  # a row in the middle
        filled = pd.DatetimeIndex(times.interpolate())
        series = pd.Series(np.arange(100.0), index=filled)
        assert Signal.from_pandas(series).sample_rate == 100.0

    @pytest.mark.parametrize(
        ("freq", "rate"), [("1ms", 1000.0), ("125us", 8000.0), ("300ms", 1 / 0.3)]
    )
    def test_recordings_of_different_lengths_can_be_combined(self, freq, rate):
        """Recordings of different lengths get the same rate, so they can be combined."""
        import pandas as pd

        signals = []
        # Rounding error depends on the number of samples, so use several lengths.
        for n in (10, 100, 1234, 5000):
            index = pd.date_range("2024-01-01", periods=n, freq=freq)
            signals.append(Signal.from_pandas(pd.Series(np.ones(n), index=index)))
        assert {sig.sample_rate for sig in signals} == {rate}
        # Mixing zero-pads the shorter signal, so the result has the longer length.
        assert len(signals[0] + signals[3]) == 5000
        # Joining end-to-end adds the lengths: 10 + 1234 samples.
        assert len(signals[0].concat(signals[2])) == 1244

    def test_header_only_csv_raises_value_error(self, tmp_path):
        """0.2.1 raised IndexError from times.iloc[0] on an empty frame."""
        path = tmp_path / "empty.csv"
        path.write_text("t,value\n")
        with pytest.raises(ValueError, match="at least 2 rows"):
            Signal.from_csv(str(path), value_column="value", time_column="t")

    @pytest.mark.parametrize("n_rows", [0, 1])
    def test_short_index_raises_at_least_2_rows(self, n_rows):
        import pandas as pd

        numeric = pd.Series(np.zeros(n_rows), index=np.arange(n_rows, dtype=np.float64))
        dated = pd.Series(np.zeros(n_rows), index=pd.date_range("2024-01-01", periods=n_rows))
        for series in (numeric, dated):
            with pytest.raises(ValueError, match="at least 2 rows"):
                Signal.from_pandas(series)


class TestRateFromElapsed:
    @pytest.mark.parametrize("elapsed", [[], [0.0]])
    def test_fewer_than_2_rows_raise(self, elapsed):
        from convolinear._util import rate_from_elapsed

        with pytest.raises(ValueError, match="at least 2 rows"):
            rate_from_elapsed(np.array(elapsed))

    def test_uniform_input_returns_exact_rate(self):
        from convolinear._util import rate_from_elapsed

        assert rate_from_elapsed(np.array([0.0, 0.01, 0.02, 0.03])) == 100.0
        assert rate_from_elapsed(np.arange(30) * 86400.0) == 1 / 86400

    @pytest.mark.parametrize("start", [0.0, 1.5, 100.0])
    @pytest.mark.parametrize("rate", [7.0, 360.0, 1000.0, 1 / 0.3, 1 / 86400])
    def test_rate_does_not_depend_on_length(self, rate, start):
        """A nominal rate is returned exactly, whatever the number of samples or start time."""
        from convolinear._util import rate_from_elapsed

        # Rounding error changes with the number of samples: try 60 consecutive lengths
        # and two long recordings.
        for n in [*range(200, 260), 5000, 12345]:
            times = start + np.arange(n) / rate
            assert rate_from_elapsed(times - times[0]) == rate

    def test_nominal_rates_can_have_10_significant_digits(self):
        """1234.567891 has exactly 10 significant digits, the most a nominal rate can have."""
        from convolinear._util import rate_from_elapsed

        rate = 1234.567891
        assert {rate_from_elapsed(np.arange(n) / rate) for n in range(100, 400)} == {rate}

    def test_time_span_too_small_to_give_a_rate_raises(self):
        """A duration too short to give a finite rate is rejected by Signal's own validation."""
        import pandas as pd

        # 1 / 1e-310 s exceeds the largest float, so the rate overflows to inf.
        with pytest.raises(ValueError, match="finite positive number, got inf"):
            Signal.from_pandas(pd.Series([1.0, 1.0], index=[0.0, 1e-310]))

    def test_estimated_rate_is_not_replaced_by_a_nominal_rate(self):
        """Only floating-point rounding error is removed; an estimated rate keeps its own error."""
        from convolinear._util import rate_from_elapsed

        # Timestamps limited to 1 ms resolution give a rate near 360 Hz, but not exactly 360 Hz.
        times = np.round(np.arange(3600) / 360, 3)
        assert rate_from_elapsed(times) == 3599 / times[-1]
        assert rate_from_elapsed(times) != 360.0
        # A relative offset of 1e-10 from 1000 Hz is far larger than rounding error, so it stays.
        almost = 1000.0 * (1 + 1e-10)
        assert rate_from_elapsed(np.arange(1001) / almost) == pytest.approx(almost, rel=1e-14)

    def test_three_rows_with_a_missing_sample_do_not_raise(self):
        """With only 3 rows, a missing sample can't be told apart from jitter, so this loads."""
        from convolinear._util import rate_from_elapsed

        assert rate_from_elapsed(np.array([0.0, 1.0, 3.0])) == pytest.approx(2 / 3)

    def test_interval_exactly_50_percent_from_mean_is_accepted(self):
        """Intervals of 1 s and 3 s are exactly 50% away from the 2 s mean; only more raises."""
        from convolinear._util import rate_from_elapsed

        assert rate_from_elapsed(np.array([0.0, 1.0, 4.0])) == 0.5

    def test_reports_worst_interval_not_first(self):
        """A gap raises the mean so much that every interval fails the check.

        The error should still point at the gap.
        """
        from convolinear._util import rate_from_elapsed

        with pytest.raises(ValueError, match="not uniformly spaced") as excinfo:
            rate_from_elapsed(np.array([0.0, 1.0, 2.0, 9.0, 10.0]))
        assert "4 of 4 intervals" in str(excinfo.value)
        assert "rows 2 and 3" in str(excinfo.value)
        assert "The largest irregularity is 7 s" in str(excinfo.value)
