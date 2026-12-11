"""Minimal local web server exposing the SynIndic prototype UI and API."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path

from synindic_demo import get_client, run_baseline, run_synindic

BASE_DIR = Path(__file__).resolve().parent
INDEX_PATH = BASE_DIR / "index.html"
PORT = int(os.environ.get("PORT", "8000"))


class SynIndicHandler(BaseHTTPRequestHandler):
    """Serve the single-page UI and handle /api/compare requests."""

    def _send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path not in ("/", "/index.html"):
            self.send_error(404, "Not Found")
            return
        html = INDEX_PATH.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(html)))
        self.end_headers()
        self.wfile.write(html)

    def do_POST(self) -> None:
        if self.path != "/api/compare":
            self.send_error(404, "Not Found")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            data = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            query = str(data.get("prompt", "")).strip()
            if not query:
                self._send_json(400, {"error": "Prompt cannot be empty."})
                return

            client = get_client(interactive=False)
            baseline, base_model = run_baseline(client, query)
            synindic, syn_model = run_synindic(client, query)
            self._send_json(
                200,
                {
                    "baseline": baseline,
                    "baseline_model": base_model,
                    "synindic": synindic,
                    "synindic_model": syn_model,
                },
            )
        except Exception as exc:
            self._send_json(500, {"error": str(exc)})

    def log_message(self, format: str, *args) -> None:
        return


def main() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", PORT), SynIndicHandler)
    print(f"SynIndic UI running at http://127.0.0.1:{PORT}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
