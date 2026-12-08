"""ctypes bridge to the compiled Rust DSP shared library (rust_dsp)."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def _find_rust_lib() -> Path | None:
    ext = ".dll" if os.name == "nt" else (".dylib" if os.uname().sysname == "Darwin" else ".so")
    candidates = [
        ROOT / "rust_dsp" / "target" / "release" / f"rust_dsp{ext}",
        ROOT / "rust_dsp" / "target" / "release" / f"librust_dsp{ext}",
    ]
    for c in candidates:
        if c.exists():
            return c
    return None


class RustDSP:
    """Wrapper exposing compiled Rust DSP functions via ctypes."""

    def __init__(self) -> None:
        self.lib_path = _find_rust_lib()
        self.available = False
        self._lib = None
        if self.lib_path is not None:
            try:
                lib = ctypes.CDLL(str(self.lib_path))
                self._bind(lib)
                self._lib = lib
                self.available = True
            except OSError:
                self.available = False

    def _bind(self, lib: ctypes.CDLL) -> None:
        c_f64_p = ctypes.POINTER(ctypes.c_double)
        c_sz = ctypes.c_size_t
        c_f64 = ctypes.c_double

        lib.dsp_median_despike.argtypes = [c_f64_p, c_sz, c_sz, c_f64, c_f64_p]
        lib.dsp_median_despike.restype = c_sz

        lib.dsp_moving_average.argtypes = [c_f64_p, c_sz, c_sz, c_f64_p]
        lib.dsp_moving_average.restype = None

        lib.dsp_fir_convolve.argtypes = [c_f64_p, c_sz, c_f64_p, c_sz, c_f64_p]
        lib.dsp_fir_convolve.restype = None

        lib.dsp_iir_biquad.argtypes = [c_f64_p, c_sz, c_f64_p, c_sz, c_f64_p]
        lib.dsp_iir_biquad.restype = None

        lib.dsp_filtfilt_biquad.argtypes = [c_f64_p, c_sz, c_f64_p, c_sz, c_sz, c_f64_p]
        lib.dsp_filtfilt_biquad.restype = None

        lib.dsp_dynamic_compensate.argtypes = [c_f64_p, c_sz, c_f64, c_f64, c_f64_p]
        lib.dsp_dynamic_compensate.restype = None

        lib.dsp_cross_correlate.argtypes = [c_f64_p, c_sz, c_f64_p, c_sz, c_f64_p]
        lib.dsp_cross_correlate.restype = None

        lib.dsp_fft_magnitude.argtypes = [c_f64_p, c_sz, c_sz, c_sz, c_f64_p]
        lib.dsp_fft_magnitude.restype = None

        lib.dsp_benchmark_pipeline.argtypes = [c_f64_p, c_sz, c_f64_p, c_sz, c_sz, c_sz, c_sz]
        lib.dsp_benchmark_pipeline.restype = c_f64

    @staticmethod
    def _ptr(arr: np.ndarray):
        return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

    def median_despike(self, x: np.ndarray, window: int = 7, z_thresh: float = 3.5) -> tuple[np.ndarray, int]:
        arr = np.ascontiguousarray(x, dtype=np.float64)
        out = np.empty_like(arr)
        count = self._lib.dsp_median_despike(self._ptr(arr), len(arr), window, float(z_thresh), self._ptr(out))
        return out, int(count)

    def moving_average(self, x: np.ndarray, window: int = 7) -> np.ndarray:
        arr = np.ascontiguousarray(x, dtype=np.float64)
        out = np.empty_like(arr)
        self._lib.dsp_moving_average(self._ptr(arr), len(arr), window, self._ptr(out))
        return out

    def fir_convolve(self, x: np.ndarray, kernel: np.ndarray) -> np.ndarray:
        arr = np.ascontiguousarray(x, dtype=np.float64)
        ker = np.ascontiguousarray(kernel, dtype=np.float64)
        out = np.empty_like(arr)
        self._lib.dsp_fir_convolve(self._ptr(arr), len(arr), self._ptr(ker), len(ker), self._ptr(out))
        return out

    @staticmethod
    def _pack_sos(sos: np.ndarray) -> np.ndarray:
        # scipy sos has shape (n_sections, 6): [b0, b1, b2, a0, a1, a2]
        # Rust expects [b0, b1, b2, a1, a2] normalized by a0
        s = np.asarray(sos, dtype=np.float64)
        a0 = s[:, 3:4]
        return np.ascontiguousarray(np.hstack([s[:, 0:3] / a0, s[:, 4:6] / a0]), dtype=np.float64)

    def iir_biquad(self, x: np.ndarray, sos: np.ndarray) -> np.ndarray:
        arr = np.ascontiguousarray(x, dtype=np.float64)
        packed = self._pack_sos(sos)
        out = np.empty_like(arr)
        self._lib.dsp_iir_biquad(self._ptr(arr), len(arr), self._ptr(packed), packed.shape[0], self._ptr(out))
        return out

    def filtfilt_biquad(self, x: np.ndarray, sos: np.ndarray, padlen: int = 18) -> np.ndarray:
        arr = np.ascontiguousarray(x, dtype=np.float64)
        packed = self._pack_sos(sos)
        out = np.empty_like(arr)
        self._lib.dsp_filtfilt_biquad(
            self._ptr(arr), len(arr), self._ptr(packed), packed.shape[0], int(padlen), self._ptr(out)
        )
        return out

    def dynamic_compensate(self, x: np.ndarray, tau_sec: float, fs_hz: float) -> np.ndarray:
        arr = np.ascontiguousarray(x, dtype=np.float64)
        out = np.empty_like(arr)
        self._lib.dsp_dynamic_compensate(self._ptr(arr), len(arr), float(tau_sec), float(fs_hz), self._ptr(out))
        return out

    def cross_correlate(self, sig: np.ndarray, tmpl: np.ndarray) -> np.ndarray:
        s = np.ascontiguousarray(sig, dtype=np.float64)
        t = np.ascontiguousarray(tmpl, dtype=np.float64)
        out = np.empty_like(s)
        self._lib.dsp_cross_correlate(self._ptr(s), len(s), self._ptr(t), len(t), self._ptr(out))
        return out

    def fft_magnitude(self, x: np.ndarray, nfft: int, window_type: int = 1) -> np.ndarray:
        arr = np.ascontiguousarray(x, dtype=np.float64)
        out = np.empty(nfft // 2 + 1, dtype=np.float64)
        self._lib.dsp_fft_magnitude(self._ptr(arr), len(arr), int(nfft), int(window_type), self._ptr(out))
        return out

    def benchmark_pipeline(
        self, x: np.ndarray, sos: np.ndarray, nfft: int, window_type: int = 1, iters: int = 40
    ) -> float:
        arr = np.ascontiguousarray(x, dtype=np.float64)
        packed = self._pack_sos(sos)
        return float(
            self._lib.dsp_benchmark_pipeline(
                self._ptr(arr), len(arr), self._ptr(packed), packed.shape[0], int(nfft), int(window_type), int(iters)
            )
        )
