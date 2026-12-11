"""Disposable loopback ClickHouse and a committed-row observer."""

import contextlib
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from xml.sax.saxutils import escape

VERSION = "26.8.61.11"


def query(endpoint, sql):
    with urllib.request.urlopen(endpoint, data=sql.encode(), timeout=5) as response:
        return response.read().decode()


@contextlib.contextmanager
def server(binary, directory, cpus):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    root = escape(str(directory))
    config = directory / "clickhouse.xml"
    config.write_text(f"""
<clickhouse>
  <logger><level>warning</level><console>true</console></logger>
  <listen_host>127.0.0.1</listen_host>
  <http_port>{port}</http_port>
  <path>{root}/store/</path>
  <tmp_path>{root}/tmp/</tmp_path>
  <user_files_path>{root}/user_files/</user_files_path>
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
    command = ["taskset", "-c", cpus, binary, "server", "--config-file", str(config)]
    with (
        (directory / "clickhouse.log").open("w") as log,
        subprocess.Popen(command, cwd=directory, stdout=log, stderr=log) as process,
    ):
        try:
            deadline = time.monotonic() + 20
            while process.poll() is None and time.monotonic() < deadline:
                try:
                    version = query(endpoint, "SELECT version()").strip()
                except urllib.error.URLError:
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
