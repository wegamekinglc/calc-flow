"""Exercise the scheduled fixture installer against a local interruption."""

from __future__ import annotations

import hashlib
import io
import subprocess
import sys
import tarfile
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from time import sleep


def sample() -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as stream:
        info = tarfile.TarInfo("kafka/test")
        info.size = 3
        stream.addfile(info, io.BytesIO(b"abc"))
        padding = tarfile.TarInfo("kafka/payload")
        padding.size = 9216
        stream.addfile(
            padding, io.BytesIO(hashlib.shake_256(b"payload").digest(padding.size))
        )
    return buffer.getvalue()


def scenario(installer: str, mode: str) -> None:
    data = sample()
    requests: list[int] = []
    limit = 4096

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            position = int(self.headers.get("Range", "bytes=0-")[6:-1])
            requests.append(position)
            start = 0 if mode == "ignore" else position
            self.send_response(206 if start else 200)
            if start:
                self.send_header(
                    "Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}"
                )
            self.send_header("Content-Length", str(len(data) - start))
            self.end_headers()
            interrupted = mode == "resume" or (mode == "ignore" and len(requests) == 1)
            end = start + limit if interrupted else len(data)
            self.wfile.write(data[start:end])
            if end < len(data):
                sleep(1)

        def log_message(self, *args: object) -> None:
            pass

    with (
        ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server,
        tempfile.TemporaryDirectory(dir="target") as tmp,
    ):
        env = Path(tmp).resolve() / "published"
        digest = hashlib.sha256(data).hexdigest() if mode != "checksum" else "0" * 64
        url = f"http://127.0.0.1:{server.server_port}/archive"
        preamble = installer.split("\ninstall_archive kafka ", 1)
        if len(preamble) != 2:
            raise ValueError("unknown fixture installer")
        script = preamble[0].replace("--max-time 300", "--max-time 0.25")
        script += '\ninstall_archive kafka "$3" "$4" KAFKA_HOME kafka\n'
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            subprocess.run(
                ["bash", "-c", script, "fixture", tmp, env, url, digest],
                check=True,
                timeout=30,
                capture_output=True,
            )
        finally:
            server.shutdown()
            thread.join()
        published = env.read_text().strip() if env.exists() else ""
        print(mode, "offsets", requests, "published", bool(published), flush=True)
        if mode == "checksum":
            if published or (env.parent / "kafka").exists():
                raise ValueError("unexpected extraction of invalid data")
        else:
            target = env.parent / "kafka/kafka"
            if (
                published != f"KAFKA_HOME={target}"
                or (target / "test").read_bytes() != b"abc"
            ):
                raise ValueError("valid archive was not installed")
            if mode == "resume" and requests != [0, limit, 2 * limit]:
                raise ValueError("expected consecutive partial downloads")


if __name__ == "__main__":
    for mode in ("resume", "ignore", "checksum", "ordinary"):
        scenario(Path(sys.argv[1]).read_text(), mode)
