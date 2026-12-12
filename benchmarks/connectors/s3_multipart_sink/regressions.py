"""Exercise multipart cancellation and conditional races on a loopback service."""

from __future__ import annotations

import time
from contextlib import contextmanager
from pathlib import Path
from subprocess import CalledProcessError  # nosec B404
from threading import Thread
from urllib.parse import parse_qs, quote, urlencode, urlsplit

from benchmarks.connectors.batch_s3.fixture import request
from benchmarks.connectors.s3_manifest_sink.probe import PublicationProbe, PutHandler
from benchmarks.connectors.s3_manifest_sink.run import Workload, invoke
from benchmarks.connectors.s3_manifest_sink.verify import header
from scripts.toolkit import sha256_file

NO_SUCH_UPLOAD = b'<?xml version="1.0"?><Error><Code>NoSuchUpload</Code></Error>'


class ReviewProbe(PublicationProbe):
    def __init__(self, origin: str) -> None:
        super().__init__(origin)
        self.RequestHandlerClass = ReviewHandler
        self.race_bytes: Path | None = None
        self.winner: dict[str, str] = {}
        self.preset_abort = False
        self.absent: str | None = None
        self.hold: Path | None = None
        self.held_upload: str | None = None


class ReviewHandler(PutHandler):
    def inject_failure(self, size: int) -> bool:
        upload = self.upload_id()
        if self.command == "DELETE" and upload and upload == self.server.absent:
            self.server.absent = None
            self.send_response_only(404)
            self.send_header("Content-Type", "application/xml")
            self.send_header("Content-Length", str(len(NO_SUCH_UPLOAD)))
            self.end_headers()
            self.wfile.write(NO_SUCH_UPLOAD)
            self.record_mutation(404, size, False, NO_SUCH_UPLOAD)
            return True
        if self.command == "POST" and upload and self.server.race_bytes is not None:
            self.insert_winner()
        return super().inject_failure(size)

    def upload_id(self) -> str | None:
        return parse_qs(urlsplit(self.path).query).get("uploadId", [None])[0]

    def insert_winner(self) -> None:
        path = self.server.race_bytes
        self.server.race_bytes = None
        key = urlsplit(self.path).path.lstrip("/")
        headers = request("PUT", key, "--header", "Expect:", "--upload-file", str(path))
        self.server.winner = {
            "key": key,
            "version": header(headers, "x-amz-version-id"),
            "sha256": sha256_file(path),
        }
        self.server.record(
            {
                "method": "COMPETING_PUT",
                "status": 200,
                "version_id": self.server.winner["version"],
            }
        )

    def forward_mutation(self, response, size: int) -> None:
        self.hold_last_part(response.status)
        self.settle_race_loser(response.status)
        super().forward_mutation(response, size)
        if (
            self.server.hold is not None
            and self.command == "DELETE"
            and self.upload_id() == self.server.held_upload
        ):
            (self.server.hold / "cleanup").touch()

    def hold_last_part(self, status: int) -> None:
        query = parse_qs(urlsplit(self.path).query)
        if (
            self.server.hold is None
            or status != 200
            or query.get("partNumber") != ["2"]
        ):
            return
        self.server.held_upload = self.upload_id()
        (self.server.hold / "hold-part").touch()
        deadline = time.monotonic() + 5
        while not (self.server.hold / "ready").exists():
            if time.monotonic() >= deadline:
                raise TimeoutError("worker did not drop its pending write")
            time.sleep(0.002)

    def settle_race_loser(self, status: int) -> None:
        if (
            not self.server.preset_abort
            or self.command != "POST"
            or status not in (409, 412)
        ):
            return
        self.server.preset_abort = False
        self.server.absent = self.upload_id()
        request("DELETE", self.path.lstrip("/"))


@contextmanager
def review_proxy(origin: str):
    with ReviewProbe(origin) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join(timeout=5)


def expect_missing(key: str) -> None:
    try:
        request("HEAD", key)
    except CalledProcessError as error:
        if any(
            line.startswith("HTTP/") and line.split()[1] == "404"
            for line in error.stdout.splitlines()
        ):
            return
        raise
    raise ValueError("a failed or dropped multipart write published an epoch manifest")


def is_completion(event: dict) -> bool:
    return event["method"] == "POST" and event["conditional"] == "*"


def prove_conflict(events: list[dict]) -> None:
    completes = [index for index, event in enumerate(events) if is_completion(event)]
    if len(completes) != 1:
        raise ValueError("expected one signed conditional completion")
    complete = events[completes[0]]
    if complete["status"] not in (409, 412) or not complete["conditional_signed"]:
        raise ValueError("the real competing object did not reject signed completion")
    prove_race_order(events[: completes[0]])


def prove_race_order(events: list[dict]) -> None:
    expected = [("HEAD", 404), ("COMPETING_PUT", 200)]
    ordered = [(event["method"], event["status"]) for event in events]
    if [entry for entry in ordered if entry in expected] != expected:
        raise ValueError(
            "the competing object was not published after the missing HEAD"
        )


def prove_winner(case: Path, winner: dict) -> None:
    current = case / "winner.parquet"
    raw = request("GET", winner["key"], output=current)
    if (
        header(raw, "x-amz-version-id") != winner["version"]
        or sha256_file(current) != winner["sha256"]
    ):
        raise ValueError("conditional completion replaced the competing version")
    current.unlink()


def reject_staging(workload: Workload, case: Path) -> None:
    try:
        invoke(workload, case, "publish-large", case / "ready")
    except RuntimeError:
        if not (case / "pre_commit.json").exists() and not (case / "ready").exists():
            return
        raise
    raise ValueError("different competing bytes were admitted to the checkpoint")


def cancelled_write(workload: Workload, observer: ReviewProbe, case: Path) -> dict:
    observer.hold = case
    try:
        invoke(workload, case, "drop-write", case / "ready")
    finally:
        observer.hold = None
    events = observer.take_reads()
    prove_dropped_upload(events, observer.held_upload)
    expect_missing(f"{workload.bucket}/{case.name}/epochs/{1:020}/manifest.json")
    return {"held_upload": observer.held_upload, "requests": events}


def prove_dropped_upload(events: list[dict], upload: str | None) -> None:
    aborts = [event["upload_id"] for event in events if event["method"] == "DELETE"]
    if not upload or aborts != [upload]:
        raise ValueError("dropped write did not abort only its held upload")
    if any(map(is_completion, events)):
        raise ValueError("dropped write issued CompleteMultipartUpload")


def race_payload(workload: Workload, part: dict) -> Path:
    original = workload.output / "race-input.parquet"
    version = urlencode({"versionId": part["object"]["version_id"]})
    request("GET", f"{workload.bucket}/{quote(part['key'])}?{version}", output=original)
    if sha256_file(original) != part["sha256"]:
        raise ValueError("race input differs from the prepared Parquet object")
    return original


def change_bytes(path: Path) -> Path:
    mutated = path.with_name("race-mismatch.parquet")
    body = bytearray(path.read_bytes())
    body[1024] ^= 1
    mutated.write_bytes(body)
    return mutated
