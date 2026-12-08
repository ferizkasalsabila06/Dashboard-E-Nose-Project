"""Dataset loading and in-memory caching for the 8 normalized CSV e-nose datasets."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"


class DatasetStore:
    """Loads manifest.json and caches parsed trial arrays per dataset."""

    def __init__(self, data_dir: Path = DATA_DIR) -> None:
        self.data_dir = data_dir
        with open(self.data_dir / "manifest.json", "r", encoding="utf-8") as f:
            self.manifest: list[dict[str, Any]] = json.load(f)
        self.meta_by_id: dict[str, dict[str, Any]] = {m["id"]: m for m in self.manifest}
        self._cache: dict[str, dict[str, Any]] = {}

    def list_datasets(self) -> list[dict[str, Any]]:
        return self.manifest

    def get_meta(self, dataset_id: str) -> dict[str, Any]:
        if dataset_id not in self.meta_by_id:
            raise KeyError(f"Unknown dataset: {dataset_id}")
        return self.meta_by_id[dataset_id]

    def load_dataset(self, dataset_id: str) -> dict[str, Any]:
        if dataset_id in self._cache:
            return self._cache[dataset_id]

        meta = self.get_meta(dataset_id)
        csv_path = self.data_dir / meta["file"]
        channels: list[str] = list(meta["channels"])
        label_col: str | None = meta.get("label_col")
        target_col: str | None = meta.get("target_col")
        batch_col: str | None = meta.get("batch_col")

        grouped: dict[str, dict[str, list[Any]]] = {}
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                tname = row["trial"]
                if tname not in grouped:
                    grouped[tname] = {
                        "time_s": [],
                        "dt_s": [],
                        "channels": {ch: [] for ch in channels},
                        "labels": [],
                        "targets": [],
                        "batches": [],
                    }
                g = grouped[tname]
                g["time_s"].append(float(row["time_s"]))
                if "dt_s" in row and row["dt_s"] != "":
                    g["dt_s"].append(float(row["dt_s"]))
                for ch in channels:
                    g["channels"][ch].append(float(row[ch]))
                if label_col and label_col in row:
                    g["labels"].append(row[label_col])
                if target_col and target_col in row and row[target_col] != "":
                    g["targets"].append(float(row[target_col]))
                if batch_col and batch_col in row:
                    g["batches"].append(row[batch_col])

        trials_dict: dict[str, dict[str, Any]] = {}
        ordered_trials = []
        for tname, g in grouped.items():
            ordered_trials.append(tname)
            t_arr = np.asarray(g["time_s"], dtype=np.float64)
            dt_arr = (
                np.asarray(g["dt_s"], dtype=np.float64)
                if g["dt_s"]
                else np.concatenate([[0.0], np.diff(t_arr)])
            )
            ch_arrays = {ch: np.asarray(vals, dtype=np.float64) for ch, vals in g["channels"].items()}
            lbl_val = g["labels"][0] if g["labels"] else tname
            tgt_val = float(np.mean(g["targets"])) if g["targets"] else None
            batch_val = g["batches"][0] if g["batches"] else None
            trials_dict[tname] = {
                "time_s": t_arr,
                "dt_s": dt_arr,
                "channels": ch_arrays,
                "label": lbl_val,
                "labels_series": g["labels"] if g["labels"] else None,
                "target": tgt_val,
                "targets_series": np.asarray(g["targets"], dtype=np.float64) if g["targets"] else None,
                "batch": batch_val,
            }

        bundle = {"meta": meta, "trials": ordered_trials, "data": trials_dict}
        self._cache[dataset_id] = bundle
        return bundle
