"""Observe a loopback signed S3 publication and optionally lose its first reply."""

from __future__ import annotations

from contextlib import contextmanager
from http.client import HTTPConnection
from threading import Thread
from urllib.parse import urlsplit

from benchmarks.connectors.batch_s3.probe import Handler, Probe


class PublicationProbe(Probe):
    def __init__(self, origin: str) -> None:
        super().__init__(origin)
        self.RequestHandlerClass = PutHandler
        self.lose_manifest = False
        self.lost_manifest_replies = 0

    def lost(self, status: int, path: str) -> bool:
        with self._lock:
            if self.lose_manifest and path.endswith("/manifest.json") and status == 200:
                self.lose_manifest = False
                self.lost_manifest_replies += 1
                return True
        return False


class PutHandler(Handler):
    def do_PUT(self) -> None:
        size = int(self.headers["Content-Length"])
        if not 0 <= size <= 4 * 1024 * 1024:
            self.send_error(413)
            return
        origin = urlsplit(self.server.origin)
        with_body = self.rfile.read(size)
        connection = HTTPConnection(origin.hostname, origin.port, timeout=15)
        try:
            connection.putrequest(
                self.command, self.path, skip_host=True, skip_accept_encoding=True
            )
            for name, value in self.headers.items():
                connection.putheader(name, value)
            connection.endheaders(with_body)
            response = connection.getresponse()
            self.forward_put(response, size)
        finally:
            connection.close()

    def forward_put(self, response, size: int) -> None:
        payload = response.read()
        lost = self.server.lost(response.status, self.path)
        self.server.record(
            {
                "method": "PUT",
                "status": response.status,
                "conditional": self.headers.get("If-None-Match"),
                "request_bytes": size,
                "lost_response": lost,
            }
        )
        if lost:
            self.close_connection = True
            return
        self.send_response_only(response.status)
        for name, value in response.getheaders():
            if name.lower() not in (
                "connection",
                "transfer-encoding",
                "content-length",
            ):
                self.send_header(name, value)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)
        self.wfile.flush()


@contextmanager
def publication_proxy(origin: str):
    with PublicationProbe(origin) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join(timeout=5)
