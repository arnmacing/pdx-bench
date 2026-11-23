"""Start / stop a ClickHouse server for a binary profile with a generated config.xml."""

import os
import shutil
import signal
import subprocess
import time
import urllib.request
from pathlib import Path

from .config import ConfigError, sha256_file

CONFIG_TEMPLATE = """<clickhouse>
    <logger>
        <level>information</level>
        <log>{log_dir}/{profile}-server.log</log>
        <errorlog>{log_dir}/{profile}-server.err.log</errorlog>
        <size>200M</size>
        <count>3</count>
    </logger>
    <listen_host>{host}</listen_host>
    <tcp_port>{tcp_port}</tcp_port>
    <http_port>{http_port}</http_port>

    <path>{data_dir}/</path>
    <tmp_path>{data_dir}/tmp/</tmp_path>
    <user_files_path>{datasets_dir}/</user_files_path>
    <format_schema_path>{data_dir}/format_schemas/</format_schema_path>

    <max_server_memory_usage_to_ram_ratio>{ram_ratio}</max_server_memory_usage_to_ram_ratio>
    <vector_similarity_index_cache_size>{vsi_cache}</vector_similarity_index_cache_size>
    <mark_cache_size>{mark_cache}</mark_cache_size>
    <max_build_vector_similarity_index_thread_pool_size>{build_threads}</max_build_vector_similarity_index_thread_pool_size>
    <mlock_executable>false</mlock_executable>

    <query_log>
        <database>system</database>
        <table>query_log</table>
        <flush_interval_milliseconds>{flush_ms}</flush_interval_milliseconds>
    </query_log>
    <part_log>
        <database>system</database>
        <table>part_log</table>
        <flush_interval_milliseconds>{flush_ms}</flush_interval_milliseconds>
    </part_log>

    <profiles>
        <default/>
    </profiles>
    <users>
        <default>
            <password/>
            <networks><ip>::/0</ip></networks>
            <profile>default</profile>
            <quota>default</quota>
            <access_management>1</access_management>
        </default>
    </users>
    <quotas>
        <default/>
    </quotas>
</clickhouse>
"""


class Server:
    def __init__(self, machine, profile):
        self.machine = machine
        self.profile = profile
        self.name = profile["name"]
        self.binary = profile["binary"]
        self.dir = machine.server_dir(self.name)
        self.data_dir = self.dir / "data"
        self.config_file = self.dir / "config.xml"
        self.pid_file = self.dir / "clickhouse.pid"
        self.stdout_log = machine.logs_dir / f"{self.name}-server.stdout.log"
        srv = machine.server
        self.host = srv["host"]
        self.http_port = int(srv["http_port"])
        self.start_timeout = int(srv.get("start_timeout_s", 90))
        self.stop_timeout = int(srv.get("stop_timeout_s", 120))

    # --- config --------------------------------------------------------------

    def write_config(self):
        srv = self.machine.server
        self.dir.mkdir(parents=True, exist_ok=True)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.machine.logs_dir.mkdir(parents=True, exist_ok=True)
        self.machine.datasets_dir.mkdir(parents=True, exist_ok=True)
        text = CONFIG_TEMPLATE.format(
            profile=self.name,
            log_dir=self.machine.logs_dir,
            host=srv["host"],
            tcp_port=srv["tcp_port"],
            http_port=srv["http_port"],
            data_dir=self.data_dir,
            datasets_dir=self.machine.datasets_dir,
            ram_ratio=srv["max_server_memory_usage_to_ram_ratio"],
            vsi_cache=srv["vector_similarity_index_cache_size"],
            mark_cache=srv["mark_cache_size"],
            build_threads=srv["max_build_vector_similarity_index_thread_pool_size"],
            flush_ms=srv.get("query_log_flush_ms", 1000),
        )
        self.config_file.write_text(text)
        return self.config_file

    def verify_binary(self):
        """sha256 from the profile must match the binary (null = record it and warn)."""
        actual = sha256_file(self.binary)
        expected = self.profile.get("sha256")
        if expected is None:
            print(f"[server] profile {self.name}: sha256 of binary not pinned, actual = {actual}")
        elif expected != actual:
            raise ConfigError(f"binary {self.binary} sha256 {actual} != profile sha256 {expected}")
        return actual

    # --- process -------------------------------------------------------------

    def pid(self):
        if not self.pid_file.exists():
            return None
        try:
            pid = int(self.pid_file.read_text().strip())
        except ValueError:
            return None
        try:
            os.kill(pid, 0)
        except OSError:
            return None
        return pid

    def ping(self):
        try:
            with urllib.request.urlopen(f"http://{self.host}:{self.http_port}/ping", timeout=2) as r:
                return r.read().strip() == b"Ok."
        except Exception:
            return False

    def start(self):
        if self.pid():
            if self.ping():
                print(f"[server] {self.name} already running (pid {self.pid()})")
                return
            raise RuntimeError(f"stale server process pid {self.pid()}, stop it first")
        if self.ping():
            raise RuntimeError(f"port {self.http_port} already answers /ping but is not our pid file; refusing")
        self.verify_binary()
        self.write_config()
        cmd = [str(self.binary), "server", "--config-file", str(self.config_file), "--pid-file", str(self.pid_file)]
        with open(self.stdout_log, "ab") as out:
            out.write(f"\n==== start {time.strftime('%Y-%m-%d %H:%M:%S')}: {' '.join(cmd)}\n".encode())
            proc = subprocess.Popen(cmd, stdout=out, stderr=out, stdin=subprocess.DEVNULL,
                                    start_new_session=True, cwd=str(self.dir))
        deadline = time.time() + self.start_timeout
        while time.time() < deadline:
            if self.ping():
                print(f"[server] {self.name} started, pid {proc.pid}, http {self.host}:{self.http_port}")
                return
            if proc.poll() is not None:
                raise RuntimeError(f"server exited with code {proc.returncode}, see {self.stdout_log}")
            time.sleep(0.5)
        raise RuntimeError(f"server did not answer /ping within {self.start_timeout}s, see {self.stdout_log}")

    def stop(self):
        pid = self.pid()
        if pid is None:
            print(f"[server] {self.name} not running")
            if self.pid_file.exists():
                self.pid_file.unlink()
            return
        os.kill(pid, signal.SIGTERM)
        deadline = time.time() + self.stop_timeout
        while time.time() < deadline:
            try:
                os.kill(pid, 0)
            except OSError:
                break
            time.sleep(0.5)
        else:
            raise RuntimeError(f"server pid {pid} did not exit within {self.stop_timeout}s after SIGTERM")
        if self.pid_file.exists():
            self.pid_file.unlink()
        print(f"[server] {self.name} stopped (pid {pid})")

    def restart(self):
        self.stop()
        self.start()

    def wipe_data(self):
        """Remove all server data (tables) of this profile. Only when explicitly asked."""
        if self.pid():
            raise RuntimeError("stop the server before wiping data")
        shutil.rmtree(self.data_dir, ignore_errors=True)

    def status(self):
        pid = self.pid()
        return {"profile": self.name, "pid": pid, "ping": self.ping(), "dir": str(self.dir)}


def drop_caches(client):
    """Cold start helper used by the runner (protocol: restart + drop caches)."""
    for stmt in ("SYSTEM DROP VECTOR SIMILARITY INDEX CACHE", "SYSTEM DROP MARK CACHE", "SYSTEM DROP UNCOMPRESSED CACHE"):
        client.command(stmt)
