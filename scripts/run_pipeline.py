"""Process all 8 E-Nose datasets one-by-one in Python, save CSV/JSON to outputs/, then run Rust optimizer."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy import signal

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.dataset_loader import DatasetStore
from backend.dsp_python import (
    apply_baseline,
    compute_spectrum,
    design_filter,
    detect_diagnostics,
    extract_signal_features,
    python_dynamic_compensate,
    python_median_despike,
    resample_uniform,
)

OUTPUTS_DIR = ROOT / "outputs"
RUST_OPTIMIZER_EXE = ROOT / "rust_optimizer" / "target" / "release" / "rust_optimizer.exe"

METHOD_DESC = {
    "01_beef_cuts": "Baseline Initial Mean + Butterworth Lowpass Zero-Phase (filtfilt) untuk meredam derau lebar pita pada tren pembusukan.",
    "02_pork_adulteration": "Despiking MAD + Moving Average FIR untuk menghaluskan step kuantisasi ADC 10-bit kasar.",
    "03_nh3_h2_mixture": "Baseline Correction + Butterworth Lowpass + Kompensasi Dinamik (dx/dt) untuk respons pulsa campuran gas.",
    "04_mixed_explosives": "Butterworth Lowpass Zero-Phase + Kompensasi Dinamik invers orde-1 untuk mempertajam transien cepat.",
    "05_polymer_vapour": "Linear Detrend + Butterworth Bandpass Zero-Phase untuk mengekstrak siklus paparan-pembersihan berulang.",
    "06_staircase_thermal": "Butterworth Lowpass Zero-Phase (Blackman STFT) untuk mempertahankan undakan modulasi termal.",
    "07_calibration_chemicals": "Despiking Median+MAD + Baseline Correction + Lowpass untuk membersihkan spike/dropout, sample-and-hold, dan drift.",
    "08_fruit_vegetable": "Resampling Seragam (Δt tak seragam -> grid seragam) + Baseline + Lowpass untuk fusi kanal Gas & NIR.",
}


def run_python_stage(store: DatasetStore) -> list[dict]:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    summaries = []

    for meta in store.list_datasets():
        ds_id = meta["id"]
        bundle = store.load_dataset(ds_id)
        trial = meta["default_trial"]
        channel = meta["default_channel"]
        rec = meta.get("recommended_pipeline", {})
        tobj = bundle["data"][trial]
        t_raw = tobj["time_s"]
        dt_raw = tobj["dt_s"]
        x_raw = tobj["channels"][channel]
        fs_hz = float(meta["fs_hz"])

        diag = detect_diagnostics(t_raw, x_raw, dt_raw)

        # Measure Python DSP processing across 20 repeats for fair comparison with Rust optimizer
        iters = 20
        t0 = time.perf_counter()
        t = t_raw
        x_bc = x_raw
        y_py = x_raw
        for _ in range(iters):
            if rec.get("resample_uniform") and diag["is_irregular"]:
                t, x_work = resample_uniform(t_raw, x_raw)
                fs_eff = float((len(t) - 1) / max(t[-1] - t[0], 1e-6))
            else:
                t, x_work = t_raw, x_raw
                fs_eff = fs_hz

            x_bc = apply_baseline(x_work, rec.get("baseline", "initial_mean"))
            x_clean = python_median_despike(x_bc, 7, 3.5)[0] if rec.get("despike") else x_bc
            _, _, sos, kernel = design_filter(
                rec.get("filter_type", "lowpass"),
                float(rec.get("cutoff_hz", fs_eff * 0.15)),
                fs_eff,
                int(rec.get("order", 4)),
            )
            padlen = min(18, max(0, len(x_clean) - 2))
            if kernel is not None:
                y_py = np.convolve(x_clean, kernel, mode="same")
            elif len(x_clean) > padlen + 3:
                y_py = signal.sosfiltfilt(sos, x_clean, padlen=padlen)
            else:
                y_py = signal.sosfilt(sos, x_clean)

            if rec.get("dynamic_comp"):
                tau_sec = 0.35 / max(fs_eff, 0.01)
                y_py = python_dynamic_compensate(y_py, tau_sec, fs_eff)

        python_ms = ((time.perf_counter() - t0) * 1000.0) / iters

        feats = extract_signal_features(t, x_bc, y_py)
        ds_out = OUTPUTS_DIR / ds_id
        ds_out.mkdir(parents=True, exist_ok=True)

        csv_path = ds_out / "python_processed.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["time_s", "raw", "baseline_corrected", "python_filtered"])
            for tv, rv, bv, pv in zip(t, x_work, x_bc, y_py):
                w.writerow([f"{tv:.4f}", f"{rv:.6f}", f"{bv:.6f}", f"{pv:.6f}"])

        summary = {
            "dataset_id": ds_id,
            "title": meta["title"],
            "trial": trial,
            "channel": channel,
            "samples": len(t),
            "fs_hz": round(fs_eff, 6),
            "processing_method": METHOD_DESC.get(ds_id, meta["characteristics"]),
            "chart_types": [
                "Line Chart Domain Waktu (Raw vs Python DSP vs Rust Optimized)",
                "Spektrum Frekuensi FFT / Welch PSD & STFT Spektrogram",
                "Grafik Diagnostik Kualitas Data & Proyeksi PCA/Keputusan",
                "Bar Chart Perbandingan Waktu Eksekusi Python vs Rust",
            ],
            "python_ms": round(python_ms, 4),
            "features": feats,
            "diagnostics_summary": {
                "spike_count": diag["spike_count"],
                "hold_pct": diag["hold_pct"],
                "saturation_count": diag["saturation_count"],
                "quantization_step": diag["quantization_step"],
                "dt_cv": diag["dt_cv"],
            },
        }
        with open(ds_out / "python_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        summaries.append(summary)
        print(f"[PYTHON OK] {ds_id:24s} | n={len(t):4d} | {python_ms:7.3f} ms -> {csv_path.relative_to(ROOT)}")

    return summaries


def run_rust_stage() -> None:
    if not RUST_OPTIMIZER_EXE.exists():
        raise FileNotFoundError(f"Rust optimizer tidak ditemukan: {RUST_OPTIMIZER_EXE}")
    proc = subprocess.run([str(RUST_OPTIMIZER_EXE), str(OUTPUTS_DIR)], cwd=str(ROOT), check=True)
    if proc.returncode != 0:
        raise RuntimeError("Rust optimizer gagal dijalankan.")


def build_combined_summary(summaries: list[dict]) -> None:
    combined = []
    for s in summaries:
        ds_id = s["dataset_id"]
        rust_json_path = OUTPUTS_DIR / ds_id / "rust_optimized.json"
        rust_info = json.loads(rust_json_path.read_text(encoding="utf-8")) if rust_json_path.exists() else {}
        combined.append({**s, "rust": rust_info})
    with open(OUTPUTS_DIR / "pipeline_summary.json", "w", encoding="utf-8") as f:
        json.dump(combined, f, indent=2, ensure_ascii=False)
    print(f"[OK] Ringkasan pipeline disimpan ke {(OUTPUTS_DIR / 'pipeline_summary.json').relative_to(ROOT)}")


def main() -> None:
    manifest = ROOT / "data" / "manifest.json"
    if not manifest.exists():
        print("Manifest belum ada, menjalankan prepare_datasets.py...")
        subprocess.run([sys.executable, str(ROOT / "scripts" / "prepare_datasets.py")], check=True)

    store = DatasetStore()
    print("=== Tahap 1: Pengolahan Sinyal Python (8 Dataset) ===")
    summaries = run_python_stage(store)
    print("\n=== Tahap 2: Optimasi Data Menggunakan Rust ===")
    run_rust_stage()
    build_combined_summary(summaries)
    print("\nSelesai! Semua output CSV & JSON tersimpan di folder outputs/.")


if __name__ == "__main__":
    main()
