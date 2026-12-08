"""Python/NumPy/SciPy DSP engine, feature extractor, diagnostics, PCA, and Python-vs-Rust benchmark."""

from __future__ import annotations

import time
import warnings
from typing import Any

import numpy as np
from scipy import signal

from backend.dsp_rust import RustDSP

WINDOW_MAP = {
    "rect": ("boxcar", 0),
    "hann": ("hann", 1),
    "hamming": ("hamming", 2),
    "blackman": ("blackman", 3),
}


def _safe_downsample_xy(x: np.ndarray, y: np.ndarray, max_points: int = 900) -> tuple[list[float], list[float]]:
    n = len(x)
    if n <= max_points:
        return [round(float(v), 5) for v in x], [round(float(v), 6) for v in y]
    idx = np.linspace(0, n - 1, max_points, dtype=int)
    return [round(float(x[i]), 5) for i in idx], [round(float(y[i]), 6) for i in idx]


def resample_uniform(t: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Resample non-uniformly sampled signal onto a uniform time grid."""
    if len(t) < 4 or t[-1] <= t[0]:
        return t.copy(), y.copy()
    t_u = np.linspace(t[0], t[-1], len(t))
    y_u = np.interp(t_u, t, y)
    return t_u, y_u


def apply_baseline(y: np.ndarray, mode: str) -> np.ndarray:
    """Apply baseline correction to 1D signal."""
    n = len(y)
    if n < 4 or mode == "none":
        return y.copy()
    if mode == "initial_mean":
        k = max(5, min(50, n // 10))
        return y - float(np.mean(y[:k]))
    if mode == "linear_detrend":
        return signal.detrend(y, type="linear")
    if mode == "poly2_drift":
        x = np.linspace(-1.0, 1.0, n)
        coeffs = np.polyfit(x, y, deg=2)
        return y - np.polyval(coeffs, x)
    return y.copy()


def python_median_despike(x: np.ndarray, window: int = 7, z_thresh: float = 3.5) -> tuple[np.ndarray, int, list[int]]:
    """Pure-Python/NumPy sliding median + MAD despiker matching Rust implementation."""
    n = len(x)
    w = max(3, int(window) | 1)
    half = w // 2
    out = x.copy()
    spike_idx: list[int] = []
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        seg = x[lo:hi]
        med = float(np.median(seg))
        mad = max(float(np.median(np.abs(seg - med))), 1e-9)
        z = 0.6745 * abs(float(x[i]) - med) / mad
        if z > z_thresh:
            out[i] = med
            spike_idx.append(i)
    return out, len(spike_idx), spike_idx


def detect_diagnostics(t: np.ndarray, x_raw: np.ndarray, dt_arr: np.ndarray) -> dict[str, Any]:
    """Compute disturbance & data-quality diagnostics on raw signal."""
    n = len(x_raw)
    _, spike_count, spike_idx = python_median_despike(x_raw, window=7, z_thresh=3.5)

    diffs = np.diff(x_raw) if n > 1 else np.array([0.0])
    hold_mask = np.abs(diffs) < 1e-7
    hold_idx = [int(i + 1) for i in np.where(hold_mask)[0]]
    hold_pct = (100.0 * len(hold_idx) / max(1, n - 1))

    # Saturation detection near global extremes with flat slope
    xmin, xmax = float(np.min(x_raw)), float(np.max(x_raw))
    span = max(xmax - xmin, 1e-12)
    near_extreme = (x_raw <= xmin + 0.005 * span) | (x_raw >= xmax - 0.005 * span)
    flat_pts = np.concatenate([[False], np.abs(diffs) < 1e-6 * span])
    sat_idx = [int(i) for i in np.where(near_extreme & flat_pts)[0]]

    # Quantization step estimation
    nz_diffs = np.abs(diffs[np.abs(diffs) > 1e-7])
    q_step = float(np.min(nz_diffs)) if len(nz_diffs) > 0 else 0.0
    unique_levels = int(len(np.unique(np.round(x_raw, 5))))

    # Histogram of step differences (20 bins)
    hist_counts, hist_edges = np.histogram(diffs, bins=20)
    hist_centers = 0.5 * (hist_edges[:-1] + hist_edges[1:])

    # Sampling interval regularity
    valid_dt = dt_arr[1:] if len(dt_arr) > 1 else np.array([1.0])
    dt_mean = float(np.mean(valid_dt))
    dt_std = float(np.std(valid_dt))
    dt_cv = float(dt_std / max(dt_mean, 1e-9))

    dt_x, dt_y = _safe_downsample_xy(np.arange(len(valid_dt), dtype=float), valid_dt, max_points=400)
    return {
        "spike_count": spike_count,
        "spike_indices": spike_idx[:120],
        "hold_count": len(hold_idx),
        "hold_pct": round(hold_pct, 2),
        "hold_indices": hold_idx[:150],
        "saturation_count": len(sat_idx),
        "saturation_indices": sat_idx[:120],
        "quantization_step": round(q_step, 6),
        "unique_levels": unique_levels,
        "diff_hist_x": [round(float(v), 5) for v in hist_centers],
        "diff_hist_y": [int(v) for v in hist_counts],
        "dt_mean_s": round(dt_mean, 4),
        "dt_std_s": round(dt_std, 4),
        "dt_cv": round(dt_cv, 4),
        "is_irregular": bool(dt_cv > 0.05),
        "dt_series_x": dt_x,
        "dt_series_y": dt_y,
    }


def design_filter(
    filter_type: str, cutoff_hz: float, fs_hz: float, order: int = 4, window_len: int = 9
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Design digital filter and return (b, a, sos, fir_kernel)."""
    nyq = max(fs_hz * 0.5, 1e-6)
    wn = float(np.clip(cutoff_hz / nyq, 0.01, 0.92))
    ord_clamped = int(np.clip(order, 1, 6))

    if filter_type == "moving_avg":
        w = max(3, int(round(max(3.0, 0.443 / max(wn * 0.5, 0.02)))) | 1)
        w = min(w, 31) if window_len <= 0 else int(np.clip(window_len, 3, 35))
        kernel = np.ones(w, dtype=np.float64) / float(w)
        # Represent as dummy 1-section SOS for Rust benchmark compatibility
        sos = signal.butter(min(ord_clamped, 4), wn, btype="low", output="sos")
        return kernel, np.array([1.0]), sos, kernel

    if filter_type == "highpass":
        sos = signal.butter(ord_clamped, wn, btype="high", output="sos")
    elif filter_type == "bandpass":
        low = float(np.clip(wn * 0.25, 0.005, 0.75))
        high = float(np.clip(max(wn, low + 0.05), 0.06, 0.95))
        sos = signal.butter(max(1, ord_clamped // 2), [low, high], btype="band", output="sos")
    else:
        sos = signal.butter(ord_clamped, wn, btype="low", output="sos")

    b, a = signal.sos2tf(sos)
    return b, a, sos, None


def compute_filter_response(b: np.ndarray, a: np.ndarray, sos: np.ndarray | None, fs_hz: float) -> dict[str, list[float]]:
    """Compute filter magnitude response (dB) and group delay (samples) safely via SOS."""
    if sos is not None and len(a) > 1:
        w, h = signal.sosfreqz(sos, worN=256, fs=fs_hz)
        gd = np.zeros_like(w)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for sec in sos:
                try:
                    _, gd_s = signal.group_delay((sec[:3], sec[3:]), w=256, fs=fs_hz)
                    gd += np.nan_to_num(gd_s, nan=0.0, posinf=0.0, neginf=0.0)
                except Exception:
                    pass
    else:
        w, h = signal.freqz(b, a, worN=256, fs=fs_hz)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                _, gd = signal.group_delay((b, a), w=256, fs=fs_hz)
                gd = np.nan_to_num(gd, nan=0.0, posinf=0.0, neginf=0.0)
            except Exception:
                gd = np.zeros_like(w)
    mag_db = 20.0 * np.log10(np.maximum(np.abs(h), 1e-8))
    gd = np.clip(gd, -50.0, 100.0)
    return {
        "freqs_hz": [round(float(v), 6) for v in w],
        "mag_db": [round(float(v), 3) for v in mag_db],
        "group_delay_samples": [round(float(v), 3) for v in gd],
    }


def python_dynamic_compensate(x: np.ndarray, tau_sec: float, fs_hz: float) -> np.ndarray:
    """First-order dynamic inverse sensor filter: y = x + tau * dx/dt."""
    if len(x) < 3:
        return x.copy()
    dx = np.gradient(x, 1.0 / max(fs_hz, 1e-6))
    return x + tau_sec * dx


def compute_spectrum(x: np.ndarray, fs_hz: float, window_name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute single-sided FFT magnitude (dB) and Welch PSD (dB)."""
    n = len(x)
    nfft = 1 << int(np.ceil(np.log2(max(n, 64))))
    scipy_win, _ = WINDOW_MAP.get(window_name, ("hann", 1))
    win = signal.get_window(scipy_win, n, fftbins=True)
    x_ac = x - np.mean(x)
    xw = x_ac * win
    scale = 2.0 / max(float(np.sum(win)), 1e-12)
    spec = np.abs(np.fft.rfft(xw, n=nfft)) * scale
    spec[0] *= 0.5
    if nfft % 2 == 0:
        spec[-1] *= 0.5
    freqs = np.fft.rfftfreq(nfft, d=1.0 / max(fs_hz, 1e-6))
    mag_db = 20.0 * np.log10(np.maximum(spec, 1e-9))

    nperseg = min(max(32, n // 4), 256)
    if nperseg > n:
        nperseg = n
    f_psd, pxx = signal.welch(x_ac, fs=fs_hz, window=scipy_win, nperseg=nperseg)
    psd_db = 10.0 * np.log10(np.maximum(pxx, 1e-12))
    return freqs, mag_db, f_psd, psd_db


def compute_stft_matrix(y: np.ndarray, fs_hz: float, window_name: str) -> dict[str, Any]:
    """Compute STFT spectrogram in dB, downsampled smoothly for canvas heatmap."""
    n = len(y)
    scipy_win, _ = WINDOW_MAP.get(window_name, ("hann", 1))
    nperseg = int(np.clip(n // 12, 16, 128))
    if nperseg > n:
        nperseg = max(8, n)
    noverlap = int(nperseg * 0.75)
    y_ac = y - np.mean(y)
    f, t_stft, zxx = signal.stft(y_ac, fs=fs_hz, window=scipy_win, nperseg=nperseg, noverlap=noverlap)
    mag_db = 20.0 * np.log10(np.maximum(np.abs(zxx), 1e-8))
    # Cap frequency bins to <= 64 and time frames to <= 96 for responsive JSON transfer
    if mag_db.shape[0] > 64:
        idx_f = np.linspace(0, mag_db.shape[0] - 1, 64, dtype=int)
        mag_db = mag_db[idx_f, :]
        f = f[idx_f]
    if mag_db.shape[1] > 96:
        idx_t = np.linspace(0, mag_db.shape[1] - 1, 96, dtype=int)
        mag_db = mag_db[:, idx_t]
        t_stft = t_stft[idx_t]
    return {
        "freqs_hz": [round(float(v), 6) for v in f],
        "times_s": [round(float(v), 3) for v in t_stft],
        "z_db": [[round(float(v), 2) for v in row] for row in mag_db],
        "z_min": round(float(np.min(mag_db)), 2),
        "z_max": round(float(np.max(mag_db)), 2),
    }


def extract_signal_features(t: np.ndarray, x_raw: np.ndarray, y_proc: np.ndarray) -> dict[str, float]:
    """Compute quantitative time/energy/SNR features for a signal."""
    n = len(y_proc)
    if n < 3:
        return {"peak": 0.0, "time_to_peak_s": 0.0, "auc": 0.0, "max_slope": 0.0, "energy": 0.0, "rms": 0.0, "snr_db": 0.0}

    peak_idx = int(np.argmax(np.abs(y_proc)))
    peak = float(y_proc[peak_idx])
    time_to_peak = float(t[peak_idx] - t[0])
    auc = float(np.trapezoid(np.abs(y_proc), t)) if hasattr(np, "trapezoid") else float(np.trapz(np.abs(y_proc), t))
    dt_safe = np.maximum(np.diff(t), 1e-6)
    slopes = np.abs(np.diff(y_proc) / dt_safe)
    max_slope = float(np.max(slopes)) if len(slopes) > 0 else 0.0
    energy = float(np.sum(y_proc ** 2))
    rms = float(np.sqrt(np.mean(y_proc ** 2)))

    # Estimate SNR from signal power vs high-frequency residual (raw - smoothed)
    resid = (x_raw - np.mean(x_raw)) - (y_proc - np.mean(y_proc))
    sig_pow = max(float(np.var(y_proc)), 1e-12)
    noise_pow = max(float(np.var(resid)), 1e-12)
    snr_db = float(10.0 * np.log10(sig_pow / noise_pow))

    return {
        "peak": round(peak, 4),
        "time_to_peak_s": round(time_to_peak, 3),
        "auc": round(auc, 4),
        "max_slope": round(max_slope, 5),
        "energy": round(energy, 4),
        "rms": round(rms, 4),
        "snr_db": round(snr_db, 2),
    }


def compute_onset_and_matched(t: np.ndarray, y_proc: np.ndarray, fs_hz: float, rust_dsp: RustDSP) -> dict[str, Any]:
    """Compute derivative dx/dt, matched-filter cross-correlation, and onset index."""
    n = len(y_proc)
    deriv = np.gradient(y_proc, 1.0 / max(fs_hz, 1e-6))

    # Build normalized ideal step-rise gas exposure template (15% of signal length, bounded [12, 60])
    tlen = int(np.clip(n // 8, 12, 60))
    tau_k = max(tlen / 4.0, 2.0)
    k_idx = np.arange(tlen, dtype=np.float64)
    tmpl = 1.0 - np.exp(-k_idx / tau_k)
    tmpl[: max(2, tlen // 6)] = 0.0

    if rust_dsp.available:
        corr = rust_dsp.cross_correlate(y_proc, tmpl)
    else:
        t_c = tmpl - np.mean(tmpl)
        t_norm = max(float(np.linalg.norm(t_c)), 1e-12)
        corr = np.zeros(n, dtype=np.float64)
        half = tlen // 2
        for i in range(n):
            idx = np.clip(np.arange(i - half, i - half + tlen), 0, n - 1)
            seg = y_proc[idx]
            s_c = seg - np.mean(seg)
            corr[i] = float(np.dot(s_c, t_c) / max(float(np.linalg.norm(s_c)) * t_norm, 1e-12))

    # Onset: first index where signal deviates > 3*std of first 10% baseline (fallback to max derivative)
    k_base = max(5, min(40, n // 10))
    base_mean = float(np.mean(y_proc[:k_base]))
    base_std = max(float(np.std(y_proc[:k_base])), 1e-6 * max(float(np.ptp(y_proc)), 1.0))
    thresh = base_mean + 3.0 * base_std
    above = np.where(np.abs(y_proc - base_mean) > 3.0 * base_std)[0]
    above = above[above >= max(2, k_base // 2)]
    onset_idx = int(above[0]) if len(above) > 0 else int(np.argmax(np.abs(deriv)))

    tx, dy = _safe_downsample_xy(t, deriv, max_points=600)
    _, cy = _safe_downsample_xy(t, corr, max_points=600)
    return {
        "times_s": tx,
        "derivative": dy,
        "matched_corr": cy,
        "onset_time_s": round(float(t[onset_idx]), 3),
        "max_deriv_time_s": round(float(t[int(np.argmax(np.abs(deriv)))]), 3),
        "max_corr": round(float(np.max(corr)), 4),
    }


def benchmark_python_vs_rust(
    x_bc: np.ndarray, sos: np.ndarray, fs_hz: float, window_name: str, rust_dsp: RustDSP, iters: int = 30
) -> dict[str, Any]:
    """Measure identical DSP pipeline execution time in Python/SciPy vs compiled Rust."""
    n = len(x_bc)
    nfft = 1 << int(np.ceil(np.log2(max(n, 64))))
    scipy_win, rust_win_id = WINDOW_MAP.get(window_name, ("hann", 1))
    win = signal.get_window(scipy_win, n, fftbins=True)
    padlen = min(18, max(0, n - 1))
    tau_sec = 0.35 / max(fs_hz, 0.01)

    # Individual stage timings in Python
    t0 = time.perf_counter()
    py_despiked = x_bc
    for _ in range(iters):
        py_despiked, _, _ = python_median_despike(x_bc, 7, 3.5)
    py_despike_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    py_filt = py_despiked
    for _ in range(iters):
        py_filt = signal.sosfiltfilt(sos, py_despiked, padlen=padlen) if n > padlen + 3 else py_despiked.copy()
    py_filt_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    py_dyn = py_filt
    for _ in range(iters):
        py_dyn = python_dynamic_compensate(py_filt, tau_sec, fs_hz)
    py_dyn_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    py_mag = None
    for _ in range(iters):
        py_mag = np.abs(np.fft.rfft(py_dyn * win, n=nfft)) * (2.0 / max(float(np.sum(win)), 1e-12))
    py_fft_ms = (time.perf_counter() - t0) * 1000.0

    py_total_ms = py_despike_ms + py_filt_ms + py_dyn_ms + py_fft_ms

    if not rust_dsp.available:
        return {
            "rust_available": False,
            "iters": iters,
            "samples": n,
            "python_total_ms": round(py_total_ms, 3),
            "rust_total_ms": None,
            "speedup": None,
            "max_abs_diff": None,
            "stages": [
                {"name": "Despike (MAD)", "python_ms": round(py_despike_ms, 3), "rust_ms": None},
                {"name": "Filtfilt Biquad", "python_ms": round(py_filt_ms, 3), "rust_ms": None},
                {"name": "Dynamic Comp", "python_ms": round(py_dyn_ms, 3), "rust_ms": None},
                {"name": "Radix-2 FFT", "python_ms": round(py_fft_ms, 3), "rust_ms": None},
            ],
        }

    # Measure individual stages + full pipeline in Rust
    t0 = time.perf_counter()
    r_despiked = x_bc
    for _ in range(iters):
        r_despiked, _ = rust_dsp.median_despike(x_bc, 7, 3.5)
    r_despike_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    r_filt = r_despiked
    for _ in range(iters):
        r_filt = rust_dsp.filtfilt_biquad(r_despiked, sos, padlen=padlen)
    r_filt_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    r_dyn = r_filt
    for _ in range(iters):
        r_dyn = rust_dsp.dynamic_compensate(r_filt, tau_sec, fs_hz)
    r_dyn_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    r_mag = None
    for _ in range(iters):
        r_mag = rust_dsp.fft_magnitude(r_dyn, nfft, rust_win_id)
    r_fft_ms = (time.perf_counter() - t0) * 1000.0

    # Pure internal Rust loop (no ctypes call overhead per iteration)
    rust_native_ms = rust_dsp.benchmark_pipeline(x_bc, sos, nfft, rust_win_id, iters)
    rust_total_ms = max(rust_native_ms, 1e-4)
    diff = float(np.max(np.abs(py_filt - r_filt)))

    return {
        "rust_available": True,
        "iters": iters,
        "samples": n,
        "python_total_ms": round(py_total_ms, 3),
        "rust_total_ms": round(rust_total_ms, 3),
        "rust_ctypes_ms": round(r_despike_ms + r_filt_ms + r_dyn_ms + r_fft_ms, 3),
        "speedup": round(py_total_ms / rust_total_ms, 2),
        "max_abs_diff": float(f"{diff:.3e}"),
        "stages": [
            {"name": "Despike (MAD)", "python_ms": round(py_despike_ms, 3), "rust_ms": round(r_despike_ms, 3)},
            {"name": "Filtfilt Biquad", "python_ms": round(py_filt_ms, 3), "rust_ms": round(r_filt_ms, 3)},
            {"name": "Dynamic Comp", "python_ms": round(py_dyn_ms, 3), "rust_ms": round(r_dyn_ms, 3)},
            {"name": "Radix-2 FFT", "python_ms": round(py_fft_ms, 3), "rust_ms": round(r_fft_ms, 3)},
        ],
    }


def _extract_trial_feature_vector(
    trial_obj: dict[str, Any], channels: list[str], apply_bc: bool, fs_hz: float, sos: np.ndarray | None
) -> np.ndarray:
    """Build compact feature vector across channels for PCA/regression/classification."""
    feats: list[float] = []
    for ch in channels:
        x = trial_obj["channels"][ch]
        if apply_bc:
            x = apply_baseline(x, "initial_mean")
        if sos is not None and len(x) > 20:
            x = signal.sosfiltfilt(sos, x, padlen=min(15, len(x) - 2))
        dx = np.gradient(x)
        feats.extend([
            float(np.mean(x)),
            float(np.std(x)),
            float(np.max(x) - np.min(x)),
            float(np.max(np.abs(dx))),
            float(np.sqrt(np.mean(x ** 2))),
        ])
    return np.asarray(feats, dtype=np.float64)


def _loo_knn_accuracy(X: np.ndarray, y: list[str], k: int = 3) -> float:
    n = len(y)
    if n < 3 or len(set(y)) < 2:
        return 100.0
    mu = np.mean(X, axis=0)
    sd = np.maximum(np.std(X, axis=0), 1e-8)
    Z = (X - mu) / sd
    correct = 0
    for i in range(n):
        dists = np.linalg.norm(Z - Z[i], axis=1)
        dists[i] = np.inf
        nn_idx = np.argsort(dists)[: min(k, n - 1)]
        votes: dict[str, int] = {}
        for j in nn_idx:
            votes[y[j]] = votes.get(y[j], 0) + 1
        pred = max(votes.items(), key=lambda kv: kv[1])[0]
        if pred == y[i]:
            correct += 1
    return round(100.0 * correct / n, 2)


def _loo_ridge_regression(X: np.ndarray, y: np.ndarray, alpha: float = 1.0) -> tuple[np.ndarray, float, float]:
    n = len(y)
    mu = np.mean(X, axis=0)
    sd = np.maximum(np.std(X, axis=0), 1e-8)
    Z = (X - mu) / sd
    Z = np.hstack([np.ones((n, 1)), Z])
    preds = np.zeros(n, dtype=np.float64)
    eye = np.eye(Z.shape[1])
    eye[0, 0] = 0.0
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        Zm, ym = Z[mask], y[mask]
        w = np.linalg.solve(Zm.T @ Zm + alpha * eye, Zm.T @ ym)
        preds[i] = float(Z[i] @ w)
    rmse = float(np.sqrt(np.mean((y - preds) ** 2)))
    ss_res = float(np.sum((y - preds) ** 2))
    ss_tot = max(float(np.sum((y - np.mean(y)) ** 2)), 1e-12)
    r2 = float(1.0 - ss_res / ss_tot)
    return preds, round(r2, 4), round(rmse, 4)


def _silhouette_score(Z: np.ndarray, labels: list[str]) -> float:
    n = len(labels)
    if n < 4 or len(set(labels)) < 2:
        return 0.0
    scores = []
    for i in range(n):
        same = [j for j in range(n) if j != i and labels[j] == labels[i]]
        if not same:
            continue
        a = float(np.mean(np.linalg.norm(Z[same] - Z[i], axis=1)))
        b = np.inf
        for lbl in set(labels):
            if lbl == labels[i]:
                continue
            other = [j for j in range(n) if labels[j] == lbl]
            b = min(b, float(np.mean(np.linalg.norm(Z[other] - Z[i], axis=1))))
        scores.append((b - a) / max(a, b, 1e-12))
    return round(float(np.mean(scores)) if scores else 0.0, 4)


def compute_dataset_analytics(bundle: dict[str, Any], sos: np.ndarray | None) -> dict[str, Any]:
    """Compute 2D PCA projection & dataset-specific regression/classification/drift analytics."""
    meta = bundle["meta"]
    ds_id = meta["id"]
    channels = meta["channels"]
    fs_hz = float(meta["fs_hz"])
    trials_data = bundle["data"]
    trials = bundle["trials"]

    # Sample-level splitting for datasets with very few trials but multiple classes inside each trial
    if ds_id in ("01_beef_cuts", "08_fruit_vegetable"):
        records = []
        for tname in trials:
            tobj = trials_data[tname]
            lbls = tobj["labels_series"]
            tgts = tobj["targets_series"]
            n_pts = len(tobj["time_s"])
            # Windowed segments (8 segments per trial) for rich PCA & modeling
            n_seg = 6 if ds_id == "01_beef_cuts" else 4
            seg_len = max(12, n_pts // n_seg)
            for s in range(n_seg):
                i0 = s * seg_len
                i1 = min(n_pts, (s + 1) * seg_len)
                if i1 - i0 < 6:
                    continue
                seg_obj = {
                    "channels": {ch: tobj["channels"][ch][i0:i1] for ch in channels},
                }
                lbl = lbls[(i0 + i1) // 2] if lbls else tobj["label"]
                tgt = float(np.mean(tgts[i0:i1])) if tgts is not None else None
                records.append((f"{tname}#{s+1}", str(lbl), tobj["batch"], tgt, seg_obj))
    else:
        records = [
            (tname, str(trials_data[tname]["label"]), trials_data[tname]["batch"], trials_data[tname]["target"], trials_data[tname])
            for tname in trials[:80]
        ]

    X_raw = np.vstack([_extract_trial_feature_vector(rec[4], channels, False, fs_hz, None) for rec in records])
    X_dsp = np.vstack([_extract_trial_feature_vector(rec[4], channels, True, fs_hz, sos) for rec in records])

    # 2D PCA on DSP-processed standardized features
    mu = np.mean(X_dsp, axis=0)
    sd = np.maximum(np.std(X_dsp, axis=0), 1e-8)
    Z = (X_dsp - mu) / sd
    _, svals, vt = np.linalg.svd(Z, full_matrices=False)
    coords = Z @ vt[:2].T
    var_ratio = (svals ** 2) / max(float(np.sum(svals ** 2)), 1e-12)
    pca_points = [
        {
            "trial": rec[0],
            "label": rec[1],
            "batch": rec[2],
            "target": rec[3],
            "pc1": round(float(coords[i, 0]), 4),
            "pc2": round(float(coords[i, 1]), 4) if coords.shape[1] > 1 else 0.0,
        }
        for i, rec in enumerate(records)
    ]

    labels = [rec[1] for rec in records]
    targets = [rec[3] for rec in records]
    batches = [rec[2] for rec in records]

    # Dataset-specific decision mode
    decision: dict[str, Any]
    if all(t is not None for t in targets) and len(set(targets)) >= 4:
        y_tgt = np.asarray(targets, dtype=np.float64)
        preds_raw, r2_raw, rmse_raw = _loo_ridge_regression(X_raw, y_tgt)
        preds_dsp, r2_dsp, rmse_dsp = _loo_ridge_regression(X_dsp, y_tgt)
        decision = {
            "mode": "regression",
            "target_name": meta.get("target_name", "Target"),
            "r2_raw": r2_raw,
            "r2_dsp": r2_dsp,
            "rmse_raw": rmse_raw,
            "rmse_dsp": rmse_dsp,
            "actual": [round(float(v), 4) for v in y_tgt],
            "predicted_raw": [round(float(v), 4) for v in preds_raw],
            "predicted_dsp": [round(float(v), 4) for v in preds_dsp],
            "labels": labels,
        }
    elif ds_id == "08_fruit_vegetable":
        gas_chs = [c for c in channels if "Gas" in c]
        X_gas = np.vstack([_extract_trial_feature_vector(rec[4], gas_chs, True, fs_hz, sos) for rec in records])
        acc_gas = _loo_knn_accuracy(X_gas, labels, k=3)
        acc_fusion = _loo_knn_accuracy(X_dsp, labels, k=3)
        acc_raw = _loo_knn_accuracy(X_raw, labels, k=3)
        decision = {
            "mode": "multimodal_bars",
            "title": "Gas-only vs Gas + NIR Fusion Accuracy (%)",
            "bars": [
                {"name": "Gas Raw", "value": acc_raw},
                {"name": "Gas (Resampled+DSP)", "value": acc_gas},
                {"name": "Gas + NIR Fusion (DSP)", "value": acc_fusion},
            ],
        }
    elif ds_id == "07_calibration_chemicals" and any(b is not None for b in batches):
        Z_raw = (X_raw - np.mean(X_raw, axis=0)) / np.maximum(np.std(X_raw, axis=0), 1e-8)
        sil_raw = _silhouette_score(Z_raw, labels)
        sil_dsp = _silhouette_score(Z, labels)
        acc_raw = _loo_knn_accuracy(X_raw, labels, k=3)
        acc_dsp = _loo_knn_accuracy(X_dsp, labels, k=3)
        b1 = [i for i, b in enumerate(batches) if b == "Batch1_2021"]
        b2 = [i for i, b in enumerate(batches) if b == "Batch2_2022"]
        drift_raw = float(np.linalg.norm(np.mean(Z_raw[b1], axis=0) - np.mean(Z_raw[b2], axis=0))) if b1 and b2 else 0.0
        drift_dsp = float(np.linalg.norm(np.mean(Z[b1], axis=0) - np.mean(Z[b2], axis=0))) if b1 and b2 else 0.0
        decision = {
            "mode": "drift_bars",
            "title": "Batch Drift Mitigation & Chemical Classification",
            "bars": [
                {"name": "Raw Acc (%)", "value": acc_raw},
                {"name": "DSP Acc (%)", "value": acc_dsp},
                {"name": "Silhouette Raw×100", "value": round(sil_raw * 100.0, 2)},
                {"name": "Silhouette DSP×100", "value": round(sil_dsp * 100.0, 2)},
            ],
            "drift_raw": round(drift_raw, 3),
            "drift_dsp": round(drift_dsp, 3),
        }
    else:
        acc_raw = _loo_knn_accuracy(X_raw, labels, k=3)
        acc_dsp = _loo_knn_accuracy(X_dsp, labels, k=3)
        Z_raw = (X_raw - np.mean(X_raw, axis=0)) / np.maximum(np.std(X_raw, axis=0), 1e-8)
        sil_raw = _silhouette_score(Z_raw, labels)
        sil_dsp = _silhouette_score(Z, labels)
        decision = {
            "mode": "classification_bars",
            "title": "Raw vs DSP-Processed Separability & Accuracy",
            "bars": [
                {"name": "Raw Accuracy (%)", "value": acc_raw},
                {"name": "DSP Accuracy (%)", "value": acc_dsp},
                {"name": "Silhouette Raw×100", "value": round(sil_raw * 100.0, 2)},
                {"name": "Silhouette DSP×100", "value": round(sil_dsp * 100.0, 2)},
            ],
        }

    return {
        "pca": {
            "points": pca_points,
            "explained_var": [round(float(var_ratio[0] * 100.0), 2), round(float(var_ratio[1] * 100.0), 2) if len(var_ratio) > 1 else 0.0],
        },
        "decision": decision,
    }


def process_signal_request(
    bundle: dict[str, Any],
    trial: str,
    channel: str,
    params: dict[str, Any],
    rust_dsp: RustDSP,
    analytics_cache: dict[tuple[Any, ...], dict[str, Any]],
) -> dict[str, Any]:
    """Run full end-to-end DSP pipeline on the selected dataset trial & channel."""
    meta = bundle["meta"]
    fs_hz = float(meta["fs_hz"])
    trial_obj = bundle["data"][trial]
    t_raw = trial_obj["time_s"]
    dt_raw = trial_obj["dt_s"]
    x_raw = trial_obj["channels"][channel]

    # Diagnostics on raw signal before cleaning/resampling
    diagnostics = detect_diagnostics(t_raw, x_raw, dt_raw)

    # Optional uniform resampling (crucial for irregular sampling dataset 8)
    resample = bool(params.get("resample_uniform", meta.get("recommended_pipeline", {}).get("resample_uniform", False)))
    if resample and diagnostics["is_irregular"]:
        t, x_work = resample_uniform(t_raw, x_raw)
        fs_eff = float((len(t) - 1) / max(t[-1] - t[0], 1e-6))
    else:
        t, x_work = t_raw.copy(), x_raw.copy()
        fs_eff = fs_hz

    # 1. Baseline correction
    baseline_mode = str(params.get("baseline", "initial_mean"))
    x_bc = apply_baseline(x_work, baseline_mode)

    # 2. Optional spike/dropout median cleaning
    despike = bool(params.get("despike", False))
    if despike:
        if rust_dsp.available:
            x_clean, _ = rust_dsp.median_despike(x_bc, window=7, z_thresh=3.5)
        else:
            x_clean, _, _ = python_median_despike(x_bc, window=7, z_thresh=3.5)
    else:
        x_clean = x_bc.copy()

    # 3. Filter design (causal & zero-phase filtfilt)
    filter_type = str(params.get("filter_type", "lowpass"))
    cutoff_hz = float(params.get("cutoff_hz", fs_eff * 0.15))
    order = int(params.get("order", 4))
    zero_phase = bool(params.get("zero_phase", True))
    b, a, sos, kernel = design_filter(filter_type, cutoff_hz, fs_eff, order=order)
    filter_resp = compute_filter_response(b, a, None if kernel is not None else sos, fs_eff)

    padlen = min(18, max(0, len(x_clean) - 2))
    if kernel is not None:
        # Moving average FIR: causal vs centered zero-phase
        y_causal = signal.lfilter(kernel, [1.0], x_clean)
        y_zerophase = rust_dsp.fir_convolve(x_clean, kernel) if rust_dsp.available else np.convolve(x_clean, kernel, mode="same")
    else:
        if rust_dsp.available:
            y_causal = rust_dsp.iir_biquad(x_clean, sos)
            y_zerophase = rust_dsp.filtfilt_biquad(x_clean, sos, padlen=padlen) if len(x_clean) > padlen + 3 else x_clean.copy()
        else:
            y_causal = signal.sosfilt(sos, x_clean)
            y_zerophase = signal.sosfiltfilt(sos, x_clean, padlen=padlen) if len(x_clean) > padlen + 3 else x_clean.copy()

    y_filtered = y_zerophase if zero_phase else y_causal

    # 4. Dynamic inverse sensor compensation
    dyn_comp = bool(params.get("dynamic_comp", False))
    tau_sec = float(params.get("tau_sec", 0.35 / max(fs_eff, 0.01)))
    if dyn_comp:
        y_final = rust_dsp.dynamic_compensate(y_filtered, tau_sec, fs_eff) if rust_dsp.available else python_dynamic_compensate(y_filtered, tau_sec, fs_eff)
    else:
        y_final = y_filtered

    # 5. Frequency domain (FFT + Welch PSD) & STFT Spectrogram
    window_name = str(params.get("window", "hann"))
    f_fft, mag_raw_db, f_psd, psd_raw_db = compute_spectrum(x_bc, fs_eff, window_name)
    _, mag_proc_db, _, psd_proc_db = compute_spectrum(y_final, fs_eff, window_name)
    stft_data = compute_stft_matrix(y_final, fs_eff, window_name)

    # 6. Derivative, Matched Filter & Onset detection
    onset_data = compute_onset_and_matched(t, y_final, fs_eff, rust_dsp)

    # 7. Per-channel feature table for active trial
    feature_rows = []
    for ch in meta["channels"]:
        ch_raw = trial_obj["channels"][ch]
        if resample and diagnostics["is_irregular"]:
            _, ch_work = resample_uniform(t_raw, ch_raw)
        else:
            ch_work = ch_raw
        ch_bc = apply_baseline(ch_work, baseline_mode)
        if kernel is not None:
            ch_filt = np.convolve(ch_bc, kernel, mode="same") if zero_phase else signal.lfilter(kernel, [1.0], ch_bc)
        else:
            ch_filt = signal.sosfiltfilt(sos, ch_bc, padlen=padlen) if (zero_phase and len(ch_bc) > padlen + 3) else signal.sosfilt(sos, ch_bc)
        feats = extract_signal_features(t, ch_bc, ch_filt)
        feats["channel"] = ch
        feats["active"] = (ch == channel)
        feature_rows.append(feats)

    # 8. PCA & dataset decision analytics (cached by dataset + cutoff/filter signature)
    cache_key = (meta["id"], filter_type, round(cutoff_hz, 6), order)
    if cache_key not in analytics_cache:
        analytics_cache[cache_key] = compute_dataset_analytics(bundle, sos)
    analytics = analytics_cache[cache_key]

    # 9. Python vs Rust live benchmark (adaptive iterations for snappy UI response)
    bench_iters = 25 if len(x_bc) <= 600 else 8
    bench = benchmark_python_vs_rust(x_bc, sos, fs_eff, window_name, rust_dsp, iters=bench_iters)

    # Downsample time-domain curves cleanly for UI rendering
    tx, y_raw_ds = _safe_downsample_xy(t, x_work)
    _, y_bc_ds = _safe_downsample_xy(t, x_bc)
    _, y_causal_ds = _safe_downsample_xy(t, y_causal)
    _, y_zp_ds = _safe_downsample_xy(t, y_zerophase)
    _, y_final_ds = _safe_downsample_xy(t, y_final)
    fx, mag_raw_ds = _safe_downsample_xy(f_fft, mag_raw_db, max_points=400)
    _, mag_proc_ds = _safe_downsample_xy(f_fft, mag_proc_db, max_points=400)
    px, psd_raw_ds = _safe_downsample_xy(f_psd, psd_raw_db, max_points=300)
    _, psd_proc_ds = _safe_downsample_xy(f_psd, psd_proc_db, max_points=300)

    return {
        "meta": {
            "id": meta["id"],
            "title": meta["title"],
            "trial": trial,
            "channel": channel,
            "label": trial_obj["label"],
            "target": trial_obj["target"],
            "batch": trial_obj["batch"],
            "fs_hz": round(fs_eff, 6),
            "n_samples": len(t),
            "time_unit": meta["time_unit"],
            "signal_unit": meta["signal_unit"],
            "characteristics": meta["characteristics"],
        },
        "time_domain": {
            "times_s": tx,
            "raw": y_raw_ds,
            "baseline_corrected": y_bc_ds,
            "causal": y_causal_ds,
            "zero_phase": y_zp_ds,
            "final": y_final_ds,
        },
        "frequency_domain": {
            "fft_freqs_hz": fx,
            "fft_raw_db": mag_raw_ds,
            "fft_proc_db": mag_proc_ds,
            "psd_freqs_hz": px,
            "psd_raw_db": psd_raw_ds,
            "psd_proc_db": psd_proc_ds,
            "stft": stft_data,
        },
        "filter_analysis": {
            "response": filter_resp,
            "onset_matched": onset_data,
        },
        "diagnostics": diagnostics,
        "features": feature_rows,
        "analytics": analytics,
        "benchmark": bench,
    }
