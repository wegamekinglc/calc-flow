"""Observe version IDs and response bytes at the loopback S3 HTTP boundary."""

from __future__ import annotations

from contextlib import contextmanager
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock, Thread
from urllib.parse import parse_qs, urlsplit


class Probe(ThreadingHTTPServer):
    """A scoped reverse proxy for the benchmark's local object store."""

    def __init__(self, origin: str) -> None:
        super().__init__(("127.0.0.1", 0), Handler)
        self.origin = origin
        self._lock = Lock()
        self._reads: list[dict[str, str | int | None]] = []

    @property
    def endpoint(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}"

    def record(self, read: dict[str, str | int | None]) -> None:
        with self._lock:
            self._reads.append(read)

    def take_reads(self) -> list[dict[str, str | int | None]]:
        with self._lock:
            reads, self._reads = self._reads, []
            return reads


class Handler(BaseHTTPRequestHandler):
    """Forward signed read-only requests with the original host header."""

    protocol_version = "HTTP/1.1"

    def do_HEAD(self) -> None:
        self.forward(True)

    def do_GET(self) -> None:
        self.forward(False)

    def log_message(self, _format: str, *args: object) -> None:
        pass

    def forward(self, head: bool) -> None:
        origin = urlsplit(self.server.origin)
        connection = HTTPConnection(origin.hostname, origin.port, timeout=15)
        try:
            connection.putrequest(
                self.command, self.path, skip_host=True, skip_accept_encoding=True
            )
            for name, value in self.headers.items():
                connection.putheader(name, value)
            connection.endheaders()
            response = connection.getresponse()
            self.send_response_only(response.status)
            for name, value in response.getheaders():
                if name.lower() not in ("connection", "transfer-encoding"):
                    self.send_header(name, value)
            self.end_headers()
            self.record_read(response.status, self.copy_body(response, head))
        finally:
            connection.close()

    def copy_body(self, response, head: bool) -> int:
        if head:
            return 0
        if response.getheader("Content-Length") is None:
            self.close_connection = True
        sent = 0
        while block := response.read(65536):
            self.wfile.write(block)
            sent += len(block)
        self.wfile.flush()
        return sent

    def record_read(self, status: int, sent: int) -> None:
        version = parse_qs(urlsplit(self.path).query).get("versionId", [None])[0]
        self.server.record(
            {
                "method": self.command,
                "status": status,
                "version_id": version,
                "range": self.headers.get("Range"),
                "response_bytes": sent,
            }
        )


@contextmanager
def proxy(origin: str):
    with Probe(origin) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join(timeout=5)
