"""Run the web page and the API together on this computer, with no Node, no Vercel and no extra packages.

    python scripts/dev_server.py            # then open http://localhost:8000

It serves public/ and sends /api/* to the same FastAPI app Vercel runs (src/recommender/web.py). It is a
convenience for trying the page; Vercel's own `vercel dev` is the closer copy of the real thing. It listens
on this computer only.
"""

from __future__ import annotations

import argparse
import asyncio
import mimetypes
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from recommender.web import create_app  # noqa: E402

SKIP_HEADERS = {"content-length", "transfer-encoding", "connection", "content-encoding"}


def make_handler(app, static_root: Path):
    async def forward(method: str, path: str, headers: dict[str, str], body: bytes) -> httpx.Response:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://local", timeout=120) as client:
            return await client.request(method, path, headers=headers, content=body)

    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, body: bytes, headers: dict[str, str]) -> None:
            self.send_response(status)
            for key, value in headers.items():
                self.send_header(key, value)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _api(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length else b""
            headers = {"content-type": self.headers.get("Content-Type", "application/json")}
            reply = asyncio.run(forward(self.command, self.path, headers, body))
            self._send(reply.status_code, reply.content, {k: v for k, v in reply.headers.items() if k.lower() not in SKIP_HEADERS})

        def do_POST(self) -> None:
            if self.path.startswith("/api/"):
                self._api()
            else:
                self._send(404, b"Not found", {"Content-Type": "text/plain"})

        def do_GET(self) -> None:
            if self.path.startswith("/api/"):
                return self._api()
            name = self.path.split("?", 1)[0].lstrip("/") or "index.html"
            target = (static_root / name).resolve()
            if static_root.resolve() not in target.parents or not target.is_file():
                return self._send(404, b"Not found", {"Content-Type": "text/plain"})
            kind = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
            self._send(200, target.read_bytes(), {"Content-Type": f"{kind}; charset=utf-8" if kind.startswith("text") or kind.endswith("javascript") else kind})

        def log_message(self, format: str, *args) -> None:  # one short line per request, no bodies
            sys.stderr.write(f"{self.command} {self.path.split('?', 1)[0]} -> {args[1] if len(args) > 1 else ''}\n")

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--root", type=Path, default=ROOT / "public", help="folder with the static files")
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(create_app(), args.root))
    print(f"Serving {args.root} and /api on http://localhost:{args.port} (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
