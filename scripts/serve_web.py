#!/usr/bin/env python3
"""Zero-dependency local HTTP server for the North End, Boston Re-light WebGL2 app.

Serves the project root with no-cache headers, proper MIME types for WebGL2 shaders,
ES modules, JSON configs, and PNG textures, and redirects '/' -> '/web/index.html'.
"""

from __future__ import annotations

import argparse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

PROJECT_ROOT = Path(__file__).resolve().parent.parent

EXTRA_MIME_TYPES = {
    ".glsl": "text/plain; charset=utf-8",
    ".vert": "text/plain; charset=utf-8",
    ".frag": "text/plain; charset=utf-8",
    ".vs": "text/plain; charset=utf-8",
    ".fs": "text/plain; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".html": "text/html; charset=utf-8",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".svg": "image/svg+xml",
    ".wasm": "application/wasm",
}


class RelightRequestHandler(SimpleHTTPRequestHandler):
    """Static file handler with root redirect, strict no-store caching, and shader MIME types."""

    extensions_map = {
        **SimpleHTTPRequestHandler.extensions_map,
        **EXTRA_MIME_TYPES,
    }

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
        self.send_header("Pragma", "no-cache")
        self.send_header("Expires", "0")
        super().end_headers()

    def _redirect_root_if_needed(self) -> bool:
        parsed = urlsplit(self.path)
        if parsed.path in ("", "/"):
            target = "/web/index.html"
            if parsed.query:
                target = f"{target}?{parsed.query}"
            self.send_response(302)
            self.send_header("Location", target)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return True
        return False

    def do_GET(self) -> None:
        if self._redirect_root_if_needed():
            return
        super().do_GET()

    def do_HEAD(self) -> None:
        if self._redirect_root_if_needed():
            return
        super().do_HEAD()


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Serve the North End, Boston Re-light WebGL2 application locally."
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Interface to bind (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="Port to listen on (default: 8765)",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=PROJECT_ROOT,
        help=f"Root directory to serve (default: {PROJECT_ROOT})",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root_dir = args.root.resolve()

    def handler_factory(*handler_args, **handler_kwargs):
        return RelightRequestHandler(*handler_args, directory=str(root_dir), **handler_kwargs)

    server = ReusableThreadingHTTPServer((args.host, args.port), handler_factory)
    url = f"http://{args.host}:{args.port}/web/index.html"
    print(f"[north-end-relight] Serving {root_dir}")
    print(f"[north-end-relight] Open {url} (or http://{args.host}:{args.port}/)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[north-end-relight] Shutting down server...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
