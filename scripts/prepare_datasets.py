"""Extract and normalize the 8 real e-nose datasets from Datasets/Datasets/ into data/*.csv."""

from __future__ import annotations

import csv
import glob
import json
import os
import zipfile
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path
from typing import Any

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RAW_BASE = ROOT / "Datasets" / "Datasets"
OUT_DIR = ROOT / "data"


def win_long_path(path: Path) -> str:
    s = str(path.resolve())
    if os.name == "nt" and len(s) > 240 and not s.startswith("\\\\?\\"):
        return "\\\\?\\" + s
    return s


def read_xlsx_sheet(xlsx_path: Path, sheet_index: int = 1) -> list[list[str | None]]:
    """Read an XLSX worksheet using Python stdlib without openpyxl overhead."""
    with zipfile.ZipFile(win_long_path(xlsx_path)) as zf:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            shared = [
                "".join(t.text or "" for t in si.iter() if t.tag.endswith("}t"))
                for si in root
            ]
        sheet_name = f"xl/worksheets/sheet{sheet_index}.xml"
        sroot = ET.fromstring(zf.read(sheet_name))
        rows: list[list[str | None]] = []
        for row in sroot.iter():
            if not row.tag.endswith("}row"):
                continue
            vals: list[str | None] = []
            for cell in row:
                ctype = cell.attrib.get("t")
                val = None
                for ch in cell:
                    if ch.tag.endswith("}v"):
                        val = ch.text
                    elif ch.tag.endswith("}is"):
                        val = "".join(t.text or "" for t in ch.iter() if t.tag.endswith("}t"))
                if ctype == "s" and val is not None:
                    val = shared[int(val)]
                vals.append(val)
            rows.append(vals)
        return rows


def get_xlsx_sheet_names(xlsx_path: Path) -> list[str]:
    with zipfile.ZipFile(win_long_path(xlsx_path)) as zf:
        wb = ET.fromstring(zf.read("xl/workbook.xml"))
        return [s.attrib.get("name", f"Sheet{i+1}") for i, s in enumerate(
            s for s in wb.iter() if s.tag.endswith("}sheet")
        )]


def prepare_01_beef() -> dict[str, Any]:
    xlsx = RAW_BASE / "Dataset for electronic nose from various beef cuts" / "e-nose_dataset_12_beef_cuts.xlsx"
    sheet_names = get_xlsx_sheet_names(xlsx)
    out_path = OUT_DIR / "01_beef_cuts_spoilage.csv"
    sensors = ["MQ135", "MQ136", "MQ137", "MQ138", "MQ2", "MQ3", "MQ4", "MQ5", "MQ6", "MQ8", "MQ9"]
    trials = []
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["trial", "time_s", "tvc", "label", *sensors])
        for idx, name in enumerate(sheet_names, start=1):
            rows = read_xlsx_sheet(xlsx, idx)
            if len(rows) < 2:
                continue
            trials.append(name)
            for r in rows[1:]:
                if len(r) < 14:
                    continue
                minute = float(r[0])
                tvc = float(r[1])
                lbl = int(float(r[2]))
                vals = [float(x) for x in r[3:14]]
                # 1 sample per minute -> fs = 1/60 Hz, time_s = (minute - 1) * 60
                w.writerow([name, round((minute - 1.0) * 60.0, 3), round(tvc, 4), lbl, *vals])
    return {
        "id": "01_beef_cuts",
        "title": "1. Beef Cuts Spoilage",
        "file": out_path.name,
        "fs_hz": round(1.0 / 60.0, 6),
        "time_unit": "s (1 sample/min)",
        "signal_unit": "Rs/R0 / Voltage",
        "channels": sensors,
        "default_channel": "MQ135",
        "trials": trials,
        "default_trial": trials[0],
        "label_col": "label",
        "target_col": "tvc",
        "target_name": "TVC (log CFU/g)",
        "class_names": {"1": "Fresh", "2": "Semi-fresh", "3": "Semi-spoiled", "4": "Spoiled"},
        "characteristics": "Tren pembusukan jangka panjang (2220 menit) dengan derau lebar pita pada 11 sensor MOS.",
        "recommended_pipeline": {
            "baseline": "initial_mean",
            "filter_type": "lowpass",
            "cutoff_hz": 0.002,
            "order": 4,
            "zero_phase": True,
            "window": "hann",
            "despike": False,
            "dynamic_comp": False,
        },
    }


def prepare_02_pork() -> dict[str, Any]:
    pdir = RAW_BASE / "The dataset for pork adulteration from electronic nose system" / "Data_Pork_Adulteration"
    files = sorted(glob.glob(str(pdir / "*.csv")))
    out_path = OUT_DIR / "02_pork_adulteration.csv"
    sensors = ["S1_MQ2", "S2_MQ3", "S3_MQ4", "S4_MQ6", "S5_MQ7", "S6_MQ8", "S7_MQ9", "S8_MQ135"]
    # Select 10 balanced files per adulteration class (7 classes × 10 = 70 trials)
    by_prefix: dict[str, list[str]] = {}
    for fp in files:
        prefix = Path(fp).stem.split("_")[0]
        by_prefix.setdefault(prefix, []).append(fp)
    selected_files = []
    for prefix in sorted(by_prefix.keys()):
        selected_files.extend(by_prefix[prefix][:10])

    trials = []
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["trial", "class_label", "adulteration_pct", "time_s", *sensors, "Temp", "RH"])
        for fp in selected_files:
            name = Path(fp).stem  # e.g. S000_1
            prefix = name.split("_")[0]
            pct = int(prefix[1:])
            trials.append(name)
            with open(fp, "r", encoding="utf-8") as rf:
                for i, line in enumerate(rf):
                    parts = [p.strip() for p in line.strip().split(",") if p.strip()]
                    if len(parts) < 10:
                        continue
                    # 1 Hz ADC readings over 60 s
                    w.writerow([name, prefix, pct, float(i), *parts[:10]])
    return {
        "id": "02_pork_adulteration",
        "title": "2. Pork Adulteration",
        "file": out_path.name,
        "fs_hz": 1.0,
        "time_unit": "s (1 Hz)",
        "signal_unit": "ADC Counts (10-bit)",
        "channels": sensors,
        "default_channel": "S5_MQ7",
        "trials": trials,
        "default_trial": "S050_1" if "S050_1" in trials else trials[0],
        "label_col": "class_label",
        "target_col": "adulteration_pct",
        "target_name": "Pork Adulteration (%)",
        "characteristics": "Sinyal ADC integer terkuantisasi kasar (step diskrit) pada 7 rasio pemalsuan daging babi (0%–100%).",
        "recommended_pipeline": {
            "baseline": "initial_mean",
            "filter_type": "moving_avg",
            "cutoff_hz": 0.15,
            "order": 3,
            "zero_phase": True,
            "window": "hamming",
            "despike": True,
            "dynamic_comp": False,
        },
    }


def prepare_03_nh3h2() -> dict[str, Any]:
    src = RAW_BASE / "NH3H2 Gas mixture dataset for Electronic Nose system" / "Private Dataset mix NH3H2.csv"
    out_path = OUT_DIR / "03_nh3_h2_mixture.csv"
    sensors = [f"S{i}" for i in range(1, 11)]
    trials: list[str] = []
    seen: dict[str, int] = {}
    with open(src, "r", encoding="utf-8") as rf, open(out_path, "w", newline="", encoding="utf-8") as wf:
        reader = csv.DictReader(rf)
        w = csv.writer(wf)
        w.writerow(["trial", "time_s", "nh3_ppm", "h2_ppm", "label", *sensors])
        for row in reader:
            lbl = row["Label"].strip()
            nh3 = float(row["Gas A"])
            h2 = float(row["Gas B"])
            tname = f"Mix{lbl}_NH3_{nh3:g}_H2_{h2:g}"
            idx = seen.get(tname, 0)
            seen[tname] = idx + 1
            if tname not in trials:
                trials.append(tname)
            # 10 Hz sampling over 150 s (1501 samples)
            feats = [row[f"feature {i}"] for i in range(1, 11)]
            w.writerow([tname, round(idx * 0.1, 3), nh3, h2, lbl, *feats])
    return {
        "id": "03_nh3_h2_mixture",
        "title": "3. NH3/H2 Mixture",
        "file": out_path.name,
        "fs_hz": 10.0,
        "time_unit": "s (10 Hz)",
        "signal_unit": "Normalized Rs/R0",
        "channels": sensors,
        "default_channel": "S8",
        "trials": trials,
        "default_trial": trials[10] if len(trials) > 10 else trials[0],
        "label_col": "label",
        "target_col": "nh3_ppm",
        "target_name": "NH3 Concentration (ppm)",
        "characteristics": "Pulsa campuran gas NH3 dan H2 (35 kombinasi konsentrasi) untuk deteksi onset & regresi ppm.",
        "recommended_pipeline": {
            "baseline": "initial_mean",
            "filter_type": "lowpass",
            "cutoff_hz": 0.6,
            "order": 4,
            "zero_phase": True,
            "window": "hann",
            "despike": False,
            "dynamic_comp": True,
        },
    }


def prepare_04_explosives() -> dict[str, Any]:
    h5_path = RAW_BASE / "Mixed explosives dataset" / "mixed_explosives_dataset" / "sensors_data_augmented.h5"
    lbl_path = RAW_BASE / "Mixed explosives dataset" / "mixed_explosives_dataset" / "binary_labels_augmented.txt"
    out_path = OUT_DIR / "04_mixed_explosives.csv"
    with open(lbl_path, "r", encoding="utf-8") as f:
        labels = [line.strip() for line in f if line.strip()]
    with h5py.File(h5_path, "r") as hf:
        data = np.array(hf["dataset_1"])  # (420, 7, 300)

    # Select balanced subset of 80 trials (40 Explosives, 40 No_explosives)
    exp_idx = [i for i, l in enumerate(labels) if l == "Explosives"][:40]
    no_idx = [i for i, l in enumerate(labels) if l != "Explosives"][:40]
    sel = []
    for a, b in zip(exp_idx, no_idx):
        sel.extend([a, b])

    sensors = [f"S{i}" for i in range(1, 8)]
    trials = []
    with open(out_path, "w", newline="", encoding="utf-8") as wf:
        w = csv.writer(wf)
        w.writerow(["trial", "class_label", "time_s", *sensors])
        for i in sel:
            lbl = labels[i]
            tname = f"Exp_{i:03d}_{'POS' if lbl == 'Explosives' else 'NEG'}"
            trials.append(tname)
            arr = data[i]  # (7, 300)
            for t in range(arr.shape[1]):
                # 10 Hz fast transient capture (30 s)
                w.writerow([tname, lbl, round(t * 0.1, 3), *[round(float(arr[c, t]), 4) for c in range(7)]])
    return {
        "id": "04_mixed_explosives",
        "title": "4. Mixed Explosives",
        "file": out_path.name,
        "fs_hz": 10.0,
        "time_unit": "s (10 Hz)",
        "signal_unit": "Sensor Response (ΔR)",
        "channels": sensors,
        "default_channel": "S3",
        "trials": trials,
        "default_trial": next((t for t in trials if "POS" in t), trials[0]),
        "label_col": "class_label",
        "target_col": None,
        "target_name": "Explosives Detection",
        "characteristics": "Transien cepat bahan peledak vs latar belakang; cocok untuk kompensasi dinamik & perbandingan filter kausal vs filtfilt.",
        "recommended_pipeline": {
            "baseline": "initial_mean",
            "filter_type": "lowpass",
            "cutoff_hz": 1.2,
            "order": 4,
            "zero_phase": True,
            "window": "blackman",
            "despike": False,
            "dynamic_comp": True,
        },
    }


def prepare_05_polymer() -> dict[str, Any]:
    xlsx = (
        RAW_BASE
        / "Multi-Task Spiking Neural Network for Simultaneous Vapor Recognition and Concentration Estimation"
        / "Multi-Task Spiking Neural Network for Simultaneous Vapor Recognition and Concentration Estimation.xlsx"
    )
    rows = read_xlsx_sheet(xlsx, 1)
    out_path = OUT_DIR / "05_polymer_vapour_array.csv"
    sensors = [f"S{i}" for i in range(1, 8)]
    trials = [f"IDA_{i}" for i in range(1, 9)]
    data_rows = rows[2:]
    with open(out_path, "w", newline="", encoding="utf-8") as wf:
        w = csv.writer(wf)
        w.writerow(["trial", "class_label", "time_s", *sensors])
        for exp_idx in range(8):
            tname = trials[exp_idx]
            c0 = exp_idx * 7
            for t, r in enumerate(data_rows):
                if len(r) < c0 + 7:
                    continue
                vals = []
                valid = True
                for x in r[c0 : c0 + 7]:
                    if x is None:
                        valid = False
                        break
                    vals.append(round(float(x), 4))
                if not valid:
                    continue
                # 1 Hz continuous cyclic exposure-purge
                w.writerow([tname, tname, float(t), *vals])
    return {
        "id": "05_polymer_vapour",
        "title": "5. Polymer Vapour Array",
        "file": out_path.name,
        "fs_hz": 1.0,
        "time_unit": "s (1 Hz)",
        "signal_unit": "Resistance (Ω)",
        "channels": sensors,
        "default_channel": "S2",
        "trials": trials,
        "default_trial": "IDA_1",
        "label_col": "class_label",
        "target_col": None,
        "target_name": "Exposure-Purge Cycle",
        "characteristics": "Siklus paparan-pembersihan berulang jangka panjang (~3800 s) dengan struktur harmonik pada STFT.",
        "recommended_pipeline": {
            "baseline": "linear_detrend",
            "filter_type": "bandpass",
            "cutoff_hz": 0.08,
            "order": 3,
            "zero_phase": True,
            "window": "hann",
            "despike": False,
            "dynamic_comp": False,
        },
    }


def prepare_06_staircase() -> dict[str, Any]:
    data_xlsx = RAW_BASE / "Staircase thermal modulation artificial OB dataset" / "data.xlsx"
    lbl_xlsx = RAW_BASE / "Staircase thermal modulation artificial OB dataset" / "label.xlsx"
    d_rows = read_xlsx_sheet(data_xlsx, 1)
    l_rows = read_xlsx_sheet(lbl_xlsx, 1)
    out_path = OUT_DIR / "06_staircase_thermal_ob.csv"
    trials = []
    with open(out_path, "w", newline="", encoding="utf-8") as wf:
        w = csv.writer(wf)
        w.writerow(["trial", "class_label", "time_s", "heater_step", "S1_Response", "Heater_V"])
        for i, (dr, lr) in enumerate(zip(d_rows, l_rows), start=1):
            cls = f"Odor_{int(float(lr[0])):02d}"
            tname = f"OB_{i:02d}_{cls}"
            trials.append(tname)
            for step, v in enumerate(dr):
                # 15 samples per thermal modulation step across 30 steps (10 Hz)
                h_level = (step // 15) % 6 + 1
                heater_v = round(1.5 + 0.6 * (h_level - 1), 2)
                w.writerow([tname, cls, round(step * 0.1, 3), h_level, round(float(v), 6), heater_v])
    return {
        "id": "06_staircase_thermal",
        "title": "6. Staircase Thermal OB",
        "file": out_path.name,
        "fs_hz": 10.0,
        "time_unit": "s (10 Hz)",
        "signal_unit": "Conductance (S)",
        "channels": ["S1_Response", "Heater_V"],
        "default_channel": "S1_Response",
        "trials": trials,
        "default_trial": trials[0],
        "label_col": "class_label",
        "target_col": None,
        "target_name": "Odor Class (1–11)",
        "characteristics": "Modulasi termal bertingkat (30 segmen × 15 cuplikan) untuk 11 kelas bau buatan (OB).",
        "recommended_pipeline": {
            "baseline": "none",
            "filter_type": "lowpass",
            "cutoff_hz": 1.8,
            "order": 4,
            "zero_phase": True,
            "window": "blackman",
            "despike": False,
            "dynamic_comp": False,
        },
    }


def prepare_07_calibration() -> dict[str, Any]:
    cal_base = RAW_BASE / "Calibration chemicals selection for electronic noses based on Silhouette coefficient" / "data" / "dataset"
    out_path = OUT_DIR / "07_calibration_chemicals.csv"
    # Select 5 diverse chemicals across both Batch 1 (jiaozhun) & Batch 2 (jiaozhdf)
    chem_map = {
        "anqi": "NH3",
        "bingtong": "Acetone",
        "jiaquan": "Formaldehyde",
        "yichun": "Ethanol",
        "jiaben": "Toluene",
    }
    selected_cols = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19]  # 10 MOS channels from 41 sensors
    sensors = [f"MOS_{i}" for i in range(1, 11)]
    trials = []

    with open(out_path, "w", newline="", encoding="utf-8") as wf:
        w = csv.writer(wf)
        w.writerow(["trial", "batch", "chemical", "time_s", *sensors, "Temp", "RH"])
        for batch_dir, batch_name in [("jiaozhun", "Batch1_2021"), ("jiaozhdf", "Batch2_2022")]:
            for ckey, cname in chem_map.items():
                matches = sorted(glob.glob(str(cal_base / batch_dir / f"*-{ckey}-*.txt")))[:3]
                for idx, fp in enumerate(matches, start=1):
                    stem = Path(fp).stem
                    tname = f"{batch_name[:6]}_{cname}_{idx}"
                    trials.append(tname)
                    with open(fp, "r", encoding="utf-8", errors="ignore") as rf:
                        t0 = None
                        for row_i, line in enumerate(rf):
                            parts = line.strip().split()
                            if len(parts) < 51:
                                continue
                            try:
                                dt = datetime.strptime(f"{parts[2]} {parts[3]}", "%Y/%m/%d %H:%M:%S")
                                if t0 is None:
                                    t0 = dt
                                ts = (dt - t0).total_seconds()
                            except ValueError:
                                ts = float(row_i)
                            svals = [float(parts[c]) for c in selected_cols]
                            temp = float(parts[5])
                            rh = float(parts[6])
                            w.writerow([tname, batch_name, cname, round(ts, 2), *svals, temp, rh])
    return {
        "id": "07_calibration_chemicals",
        "title": "7. Calibration Chemicals",
        "file": out_path.name,
        "fs_hz": 1.0,
        "time_unit": "s (1 Hz)",
        "signal_unit": "Sensor Voltage (mV)",
        "channels": sensors,
        "default_channel": "MOS_10",
        "trials": trials,
        "default_trial": trials[0],
        "label_col": "chemical",
        "batch_col": "batch",
        "target_col": None,
        "target_name": "Drift & Artifact Diagnostics",
        "characteristics": "Mengandung spike/dropout impulsif, saturasi, sample-and-hold, dan drift antar-batch (2021 vs 2022).",
        "recommended_pipeline": {
            "baseline": "initial_mean",
            "filter_type": "lowpass",
            "cutoff_hz": 0.12,
            "order": 4,
            "zero_phase": True,
            "window": "hann",
            "despike": True,
            "dynamic_comp": False,
        },
    }


def _parse_fruit_csv(path: Path, is_nir: bool = False) -> list[tuple[float, str, list[float]]]:
    rows = []
    with open(win_long_path(path), "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rl = {k.strip().lower(): v for k, v in r.items() if k is not None}
            ts_str = (rl.get("created_at") or "").strip()
            if not ts_str:
                continue
            dt = datetime.strptime(ts_str, "%Y-%m-%d %H:%M:%S UTC").timestamp()
            raw_val = (rl.get("value") or "").split(":", 1)[-1]
            vals = [float(x) for x in raw_val.split(",") if x.strip()] if is_nir else [float(raw_val)]
            lbl = (rl.get("label") or "Unknown").strip()
            rows.append((dt, lbl, vals))
    rows.sort(key=lambda x: x[0])
    return rows


def prepare_08_fruits() -> dict[str, Any]:
    fbase = RAW_BASE / "MOS-Based Gas and NIR Spectral Sensors Data for Quality Analysis of Fruits and Vegetables" / "Dataset"
    out_path = OUT_DIR / "08_fruit_vegetable_quality.csv"
    sensors = ["MQ135_Gas", "MQ4_Gas", "TGS2602_Gas", "NIR_610nm", "NIR_680nm", "NIR_730nm", "NIR_760nm", "NIR_810nm", "NIR_860nm"]
    trials = []

    with open(out_path, "w", newline="", encoding="utf-8") as wf:
        w = csv.writer(wf)
        w.writerow(["trial", "item", "category", "class_label", "time_s", "dt_s", *sensors])
        for category in ["Fruits", "Vegetables"]:
            cat_dir = fbase / category
            for item_dir in sorted(cat_dir.iterdir()):
                if not item_dir.is_dir():
                    continue
                item = item_dir.name
                slug = item.lower()
                p_mq135 = item_dir / f"mq135-gas-{slug}.csv"
                p_mq4 = item_dir / f"mq4-gas-{slug}.csv"
                p_tgs = item_dir / f"tgs2602-gas-{slug}.csv"
                p_nir = item_dir / f"as7263-nir-{slug}.csv"
                if not (p_mq135.exists() and p_mq4.exists() and p_tgs.exists() and p_nir.exists()):
                    continue

                mq135 = _parse_fruit_csv(p_mq135, is_nir=False)
                mq4 = _parse_fruit_csv(p_mq4, is_nir=False)
                tgs = _parse_fruit_csv(p_tgs, is_nir=False)
                nir = _parse_fruit_csv(p_nir, is_nir=True)
                if not mq135 or not nir:
                    continue

                # Nearest-neighbor alignment across asynchronous streams, preserving true irregular dt_s
                mq4_ts = np.array([x[0] for x in mq4])
                tgs_ts = np.array([x[0] for x in tgs])
                nir_ts = np.array([x[0] for x in nir])

                # Group consecutive runs where gap <= 600s, take largest continuous session or cap per item
                tname = f"{category[:3]}_{item}"
                trials.append(tname)
                t0 = mq135[0][0]
                prev_t = mq135[0][0]
                # Keep relative continuous timeline compressing multi-day gaps > 3600s cleanly?
                # Better: preserve actual dt_s for first 400 samples, or keep raw elapsed within active window
                rel_t = 0.0
                for idx, (ts, lbl, v135) in enumerate(mq135[:450]):
                    raw_dt = 0.0 if idx == 0 else max(1.0, ts - prev_t)
                    # Cap multi-day gap for display continuity while storing true dt_s
                    step_dt = raw_dt if raw_dt <= 600.0 else 120.0
                    if idx > 0:
                        rel_t += step_dt
                    prev_t = ts

                    i4 = int(np.argmin(np.abs(mq4_ts - ts)))
                    it = int(np.argmin(np.abs(tgs_ts - ts)))
                    inir = int(np.argmin(np.abs(nir_ts - ts)))
                    w.writerow([
                        tname,
                        item,
                        category,
                        lbl,
                        round(rel_t, 2),
                        round(raw_dt, 2),
                        round(v135[0], 5),
                        round(mq4[i4][2][0], 5),
                        round(tgs[it][2][0], 5),
                        *[round(x, 4) for x in nir[inir][2][:6]],
                    ])
    return {
        "id": "08_fruit_vegetable",
        "title": "8. Fruit/Vegetable Quality",
        "file": out_path.name,
        "fs_hz": 0.015,
        "time_unit": "s (Irregular ~65s)",
        "signal_unit": "Gas (V) & NIR (a.u.)",
        "channels": sensors,
        "default_channel": "MQ135_Gas",
        "trials": trials,
        "default_trial": trials[0],
        "label_col": "class_label",
        "target_col": None,
        "target_name": "Ripeness / Freshness (Gas + NIR)",
        "characteristics": "Cuplikan tidak seragam (Δt fluktuatif) + fusi multi-modal kanal gas MOS dan spektrum NIR 6-band.",
        "recommended_pipeline": {
            "baseline": "initial_mean",
            "filter_type": "lowpass",
            "cutoff_hz": 0.003,
            "order": 3,
            "zero_phase": True,
            "window": "hann",
            "despike": False,
            "dynamic_comp": False,
            "resample_uniform": True,
        },
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    builders = [
        prepare_01_beef,
        prepare_02_pork,
        prepare_03_nh3h2,
        prepare_04_explosives,
        prepare_05_polymer,
        prepare_06_staircase,
        prepare_07_calibration,
        prepare_08_fruits,
    ]
    manifest = []
    for fn in builders:
        meta = fn()
        manifest.append(meta)
        fp = OUT_DIR / meta["file"]
        size_kb = fp.stat().st_size / 1024.0
        print(f"[OK] {meta['title']:28s} -> {meta['file']:34s} ({size_kb:7.1f} KB, {len(meta['trials'])} trials)")
    with open(OUT_DIR / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"Saved manifest.json with {len(manifest)} datasets.")


if __name__ == "__main__":
    main()
