"""Launcher dashboard E-Nose langsung terbuka sebagai jendela aplikasi GUI."""

from __future__ import annotations

import argparse
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.server import run_server


def main() -> None:
    parser = argparse.ArgumentParser(description="SPS E-Nose DSP Dashboard")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    server = run_server(args.host, args.port)
    url = f"http://{args.host}:{args.port}"

    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()

    import webview

    webview.create_window(
        title="SPS E-Nose Signal Dashboard",
        url=url,
        width=1280,
        height=820,
        resizable=True,
    )
    webview.start()

    server.shutdown()
    server.server_close()


if __name__ == "__main__":
    main()