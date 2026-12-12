"""Observe a loopback signed S3 publication and optionally lose its first reply."""

from __future__ import annotations

import re
from contextlib import contextmanager
from http.client import HTTPConnection
from threading import Thread
from urllib.parse import parse_qs, urlsplit

from benchmarks.connectors.batch_s3.probe import Handler, Probe


class PublicationProbe(Probe):
    def __init__(self, origin: str) -> None:
        super().__init__(origin)
        self.RequestHandlerClass = PutHandler
        self.lose_manifest = False
        self.lost_manifest_replies = 0
        self.lose_completion = False
        self.lost_completions = 0
        self.fail_part = False
        self.max_put_bytes = 4 * 1024 * 1024

    def lost(self, status: int, path: str, method: str) -> bool:
        with self._lock:
            if (
                self.lose_completion
                and method == "POST"
                and "uploadId=" in urlsplit(path).query
                and status == 200
            ):
                self.lose_completion = False
                self.lost_completions += 1
                return True
            if self.lose_manifest and path.endswith("/manifest.json") and status == 200:
                self.lose_manifest = False
                self.lost_manifest_replies += 1
                return True
        return False


class PutHandler(Handler):
    def do_PUT(self) -> None:
        self.mutate()

    def do_POST(self) -> None:
        self.mutate()

    def do_DELETE(self) -> None:
        self.mutate()

    def mutate(self) -> None:
        size = int(self.headers.get("Content-Length", "0"))
        if not 0 <= size <= self.server.max_put_bytes:
            self.send_error(413)
            return
        body = self.rfile.read(size)
        if self.inject_failure(size):
            return
        origin = urlsplit(self.server.origin)
        connection = HTTPConnection(origin.hostname, origin.port, timeout=15)
        try:
            connection.putrequest(
                self.command, self.path, skip_host=True, skip_accept_encoding=True
            )
            for name, value in self.headers.items():
                connection.putheader(name, value)
            connection.endheaders(body)
            self.forward_mutation(connection.getresponse(), size)
        finally:
            connection.close()

    def inject_failure(self, size: int) -> bool:
        query = parse_qs(urlsplit(self.path).query)
        if self.server.fail_part and query.get("partNumber") == ["2"]:
            self.server.fail_part = False
            self.record_mutation(503, size, False, b"")
            self.send_error(503)
            return True
        return False

    def forward_mutation(self, response, size: int) -> None:
        payload = response.read()
        lost = self.server.lost(response.status, self.path, self.command)
        self.record_mutation(response.status, size, lost, payload)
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

    def record_mutation(
        self, status: int, size: int, lost: bool, payload: bytes
    ) -> None:
        query = parse_qs(urlsplit(self.path).query, keep_blank_values=True)
        signed = self.headers.get("Authorization", "").partition("SignedHeaders=")[2]
        upload = query.get("uploadId", [None])[0]
        if "uploads" in query:
            found = re.search(rb"<UploadId>([^<>]{1,4096})</UploadId>", payload)
            if found is not None:
                upload = found.group(1).decode()
        self.server.record(
            {
                "method": self.command,
                "status": status,
                "conditional": self.headers.get("If-None-Match"),
                "conditional_signed": "if-none-match"
                in signed.split(",")[0].split(";"),
                "request_bytes": size,
                "lost_response": lost,
                "upload_id": upload,
                "part_number": query.get("partNumber", [None])[0],
            }
        )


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
