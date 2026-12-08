"""Local ThreadingHTTPServer serving the DSP web dashboard, outputs/, and PNG export to exports_grafik/."""

from __future__ import annotations

import base64
import csv
import json
import mimetypes
import re
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from backend.dataset_loader import DatasetStore
from backend.dsp_python import process_signal_request
from backend.dsp_rust import RustDSP

ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = ROOT / "frontend"
OUTPUTS_DIR = ROOT / "outputs"
EXPORTS_DIR = ROOT / "exports_grafik"


class DSPAppState:
    def __init__(self) -> None:
        self.store = DatasetStore()
        self.rust = RustDSP()
        self.analytics_cache: dict[tuple[Any, ...], dict[str, Any]] = {}


def _load_outputs_bundle(dataset_id: str) -> dict[str, Any] | None:
    ds_dir = OUTPUTS_DIR / dataset_id
    rust_csv = ds_dir / "rust_optimized.csv"
    py_json = ds_dir / "python_summary.json"
    ru_json = ds_dir / "rust_optimized.json"
    if not rust_csv.exists():
        return None
    times, raw, py_filt, ru_opt, ru_norm = [], [], [], [], []
    with open(rust_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            times.append(float(row["time_s"]))
            raw.append(float(row["raw"]))
            py_filt.append(float(row["python_filtered"]))
            ru_opt.append(float(row["rust_optimized"]))
            ru_norm.append(float(row["rust_normalized"]))
    return {
        "python_summary": json.loads(py_json.read_text(encoding="utf-8")) if py_json.exists() else {},
        "rust_summary": json.loads(ru_json.read_text(encoding="utf-8")) if ru_json.exists() else {},
        "series": {
            "times_s": times,
            "raw": raw,
            "python_filtered": py_filt,
            "rust_optimized": ru_opt,
            "rust_normalized": ru_norm,
        },
    }


def make_handler(state: DSPAppState):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            pass

        def _send_json(self, code: int, payload: Any) -> None:
            body = json.dumps(payload, allow_nan=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_file(self, path: Path) -> None:
            if not path.exists() or not path.is_file():
                self.send_error(404, "Not Found")
                return
            ctype, _ = mimetypes.guess_type(str(path))
            data = path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", f"{ctype or 'application/octet-stream'}; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/api/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "rust_available": state.rust.available,
                        "datasets": len(state.store.list_datasets()),
                        "outputs_ready": (OUTPUTS_DIR / "pipeline_summary.json").exists(),
                    },
                )
                return

            if parsed.path == "/api/datasets":
                self._send_json(
                    200,
                    {
                        "rust_available": state.rust.available,
                        "datasets": state.store.list_datasets(),
                    },
                )
                return

            if parsed.path.startswith("/api/outputs/"):
                ds_id = parsed.path.split("/api/outputs/", 1)[1].strip("/")
                out = _load_outputs_bundle(ds_id)
                if out is None:
                    self._send_json(404, {"error": f"Output belum tersedia untuk {ds_id}"})
                    return
                self._send_json(200, out)
                return

            if parsed.path == "/api/exports":
                EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
                files = sorted(p.name for p in EXPORTS_DIR.glob("*.png"))
                self._send_json(200, {"folder": "exports_grafik", "files": files})
                return

            if parsed.path == "/api/process":
                qs = parse_qs(parsed.query)
                ds_id = qs.get("dataset_id", [state.store.list_datasets()[0]["id"]])[0]
                try:
                    bundle = state.store.load_dataset(ds_id)
                    meta = bundle["meta"]
                    trial = qs.get("trial", [meta["default_trial"]])[0]
                    channel = qs.get("channel", [meta["default_channel"]])[0]
                    params = dict(meta.get("recommended_pipeline", {}))
                    res = process_signal_request(bundle, trial, channel, params, state.rust, state.analytics_cache)
                    res["saved_outputs"] = _load_outputs_bundle(ds_id)
                    self._send_json(200, res)
                except Exception as exc:
                    traceback.print_exc()
                    self._send_json(500, {"error": str(exc)})
                return

            rel = "index.html" if parsed.path in ("/", "") else parsed.path.lstrip("/")
            target = (FRONTEND_DIR / rel).resolve()
            if not str(target).startswith(str(FRONTEND_DIR.resolve())):
                self.send_error(403, "Forbidden")
                return
            self._send_file(target)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/api/export_png":
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    req = json.loads(self.rfile.read(length).decode("utf-8"))
                    raw_name = str(req.get("filename") or "grafik.png")
                    safe_name = re.sub(r"[^a-zA-Z0-9._-]+", "_", raw_name)
                    if not safe_name.lower().endswith(".png"):
                        safe_name += ".png"
                    data_url = str(req.get("image_data") or "")
                    if "," in data_url:
                        data_url = data_url.split(",", 1)[1]
                    img_bytes = base64.b64decode(data_url)
                    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
                    out_path = EXPORTS_DIR / safe_name
                    out_path.write_bytes(img_bytes)
                    self._send_json(
                        200,
                        {
                            "saved": True,
                            "filename": safe_name,
                            "relative_path": f"exports_grafik/{safe_name}",
                            "bytes": len(img_bytes),
                        },
                    )
                except Exception as exc:
                    traceback.print_exc()
                    self._send_json(500, {"error": str(exc)})
                return

            if parsed.path != "/api/process":
                self.send_error(404, "Not Found")
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                req = json.loads(raw.decode("utf-8"))
                ds_id = req["dataset_id"]
                bundle = state.store.load_dataset(ds_id)
                meta = bundle["meta"]
                trial = req.get("trial") or meta["default_trial"]
                if trial not in bundle["data"]:
                    trial = bundle["trials"][0]
                channel = req.get("channel") or meta["default_channel"]
                if channel not in meta["channels"]:
                    channel = meta["channels"][0]
                params = dict(meta.get("recommended_pipeline", {}))
                params.update(req.get("params") or {})
                res = process_signal_request(bundle, trial, channel, params, state.rust, state.analytics_cache)
                res["saved_outputs"] = _load_outputs_bundle(ds_id)
                self._send_json(200, res)
            except Exception as exc:
                traceback.print_exc()
                self._send_json(500, {"error": str(exc)})

    return Handler


def run_server(host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    state = DSPAppState()
    server = ThreadingHTTPServer((host, port), make_handler(state))
    return server
