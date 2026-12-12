"""Disposable loopback ClickHouse and a committed-row observer."""

from __future__ import annotations

import contextlib
import http.client
import socket

# Local fixture process management uses argv and the launcher contract.
import subprocess  # nosec B404
import sys
import time
from urllib.parse import urlsplit

from external import executable

VERSION = "26.8.61.11"


def query(endpoint, sql):
    target = urlsplit(endpoint)
    if (
        target.port is None
        or target.netloc != f"127.0.0.1:{target.port}"
        or (target.scheme, target.path, target.query, target.fragment)
        != ("http", "/", "", "")
    ):
        raise ValueError("ClickHouse observer requires an HTTP loopback endpoint")
    with contextlib.closing(
        http.client.HTTPConnection("127.0.0.1", target.port, timeout=5)
    ) as connection:
        connection.request("POST", "/", body=sql.encode())
        with connection.getresponse() as response:
            body = response.read().decode()
            if response.status != 200:
                raise RuntimeError(f"ClickHouse HTTP {response.status}: {body}")
            return body


@contextlib.contextmanager
def server(binary, directory, cpus):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    config = directory / "clickhouse.xml"
    config.write_text(f"""
<clickhouse>
  <logger><level>warning</level><console>true</console></logger>
  <listen_host>127.0.0.1</listen_host>
  <http_port>{port}</http_port>
  <path>store/</path>
  <tmp_path>tmp/</tmp_path>
  <user_files_path>user_files/</user_files_path>
  <background_schedule_pool_size>16</background_schedule_pool_size>
  <max_thread_pool_size>256</max_thread_pool_size>
  <users>
    <default>
      <password/><networks><ip>127.0.0.1</ip></networks>
      <profile>default</profile><quota>default</quota>
    </default>
  </users>
  <profiles><default/></profiles>
  <quotas><default/></quotas>
</clickhouse>
""")
    endpoint = f"http://127.0.0.1:{port}/"
    command = [
        executable("taskset"),
        "-c",
        cpus,
        binary,
        "server",
        "--config-file",
        str(config),
    ]
    with (
        (directory / "clickhouse.log").open("w") as log,
        # Resolved taskset and the operator-selected ClickHouse binary run as argv.
        # nosemgrep: dangerous-subprocess-use-audit
        subprocess.Popen(command, cwd=directory, stdout=log, stderr=log) as process,  # nosec B603
    ):
        try:
            deadline = time.monotonic() + 20
            while process.poll() is None and time.monotonic() < deadline:
                try:
                    version = query(endpoint, "SELECT version()").strip()
                except OSError:
                    time.sleep(0.1)
                    continue
                if version != VERSION:
                    raise RuntimeError(f"ClickHouse version mismatch: {version}")
                query(
                    endpoint,
                    "CREATE TABLE observed (id Int64) ENGINE = MergeTree ORDER BY id",
                )
                yield endpoint
                return
            raise RuntimeError(f"ClickHouse failed to start; see {log.name}")
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def observe(endpoint, rows):
    while int(query(endpoint, "SELECT count() FROM observed").strip()) < rows:
        time.sleep(0.1)
    for line in query(endpoint, "SELECT id FROM observed FORMAT TSVRaw").splitlines():
        print(f'{{"id":{int(line)}}}')
    sys.stdout.flush()
