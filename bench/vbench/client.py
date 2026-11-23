"""Two ways to talk to the server: clickhouse-connect over HTTP (queries, results as
Python objects) and the `clickhouse client` subprocess (bulk INSERT from files,
clickhouse-benchmark later)."""

import json
import subprocess
from pathlib import Path

import clickhouse_connect

from .config import ConfigError


def _float_literal(x):
    """9 significant digits round-trip float32 exactly. Integer-valued components (SIFT)
    must still look like floats: `[1,3,11]` is an Array(UInt8) literal and the vector
    index is then silently not used (checked on 26.2: full scan, no USearchSearch* events)."""
    s = f"{float(x):.9g}"
    if "." not in s and "e" not in s and s not in ("inf", "-inf", "nan"):
        s += "."
    return s


def vec_literal(vec):
    return "[" + ",".join(_float_literal(x) for x in vec) + "]"


class Client:
    def __init__(self, machine, profile):
        self.machine = machine
        self.profile = profile
        srv = machine.server
        self.host = srv["host"]
        self.tcp_port = int(srv["tcp_port"])
        self.http_port = int(srv["http_port"])
        self.binary = profile["binary"]
        self._http = None

    @property
    def http(self):
        if self._http is None:
            self._http = clickhouse_connect.get_client(
                host=self.host, port=self.http_port, send_receive_timeout=3600, compress=False
            )
        return self._http

    def query(self, sql, settings=None):
        return self.http.query(sql, settings=settings)

    def rows(self, sql, settings=None):
        return self.query(sql, settings).result_rows

    def scalar(self, sql, settings=None):
        return self.rows(sql, settings)[0][0]

    def command(self, sql, settings=None):
        return self.http.command(sql, settings=settings)

    # --- subprocess client ---------------------------------------------------

    def client_cmd(self):
        return [str(self.binary), "client", "--host", self.host, "--port", str(self.tcp_port)]

    def run_client(self, sql, stdin_path=None, extra_args=(), timeout=None):
        """`clickhouse client --query sql`; stdin_path streams a file (INSERT ... FORMAT X)."""
        cmd = self.client_cmd() + list(extra_args) + ["--query", sql]
        stdin = open(stdin_path, "rb") if stdin_path else subprocess.DEVNULL
        try:
            res = subprocess.run(cmd, stdin=stdin, capture_output=True, text=True, timeout=timeout)
        finally:
            if stdin_path:
                stdin.close()
        if res.returncode != 0:
            raise RuntimeError(f"clickhouse client failed ({res.returncode}): {res.stderr.strip()}")
        return res.stdout

    # --- introspection -------------------------------------------------------

    def build_options(self):
        return dict(self.rows("SELECT name, value FROM system.build_options"))

    def version(self):
        return self.scalar("SELECT version()")

    def check_settings(self, names):
        """Fail-close: every setting name must exist in system.settings of this binary."""
        names = sorted(set(names))
        if not names:
            return
        quoted = ", ".join(f"'{n}'" for n in names)
        present = {r[0] for r in self.rows(f"SELECT name FROM system.settings WHERE name IN ({quoted})")}
        missing = [n for n in names if n not in present]
        if missing:
            raise ConfigError(
                f"settings not known to binary {self.binary.name} ({self.version()}): {', '.join(missing)}"
            )

    def dump_server_info(self, out_dir):
        """system.build_options and system.settings -> out_dir (JSON), for run_meta."""
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "build_options.json", "w") as f:
            json.dump(self.build_options(), f, indent=1, sort_keys=True)
        rows = self.rows("SELECT name, value, changed, type FROM system.settings ORDER BY name")
        with open(out_dir / "settings.json", "w") as f:
            json.dump([{"name": n, "value": v, "changed": c, "type": t} for n, v, c, t in rows], f, indent=1)
        with open(out_dir / "version.txt", "w") as f:
            f.write(self.version() + "\n")
