"""Loading of machine / dataset / experiment YAML files and path resolution."""

import hashlib
import os
from pathlib import Path

import yaml

BENCH_DIR = Path(__file__).resolve().parent.parent
CONFIGS_DIR = BENCH_DIR / "configs"


class ConfigError(Exception):
    pass


def config_path(name_or_path):
    """`machine_m4` / `machine_m4.yaml` / absolute path -> Path inside configs/ or as given."""
    p = Path(name_or_path)
    if p.exists():
        return p
    if not p.suffix:
        p = p.with_suffix(".yaml")
    candidate = CONFIGS_DIR / p.name
    if candidate.exists():
        return candidate
    raise ConfigError(f"config not found: {name_or_path}")


def load_yaml(name_or_path):
    with open(config_path(name_or_path)) as f:
        return yaml.safe_load(f)


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


class Machine:
    """machine_*.yaml: paths, server parameters and binary profiles."""

    def __init__(self, name_or_path=None):
        if name_or_path is None:
            name_or_path = os.environ.get("VBENCH_MACHINE", "machine_m4")
        self.path = config_path(name_or_path)
        self.raw = load_yaml(self.path)
        self.name = self.raw["machine"]
        paths = self.raw["paths"]
        self.datasets_dir = Path(paths["datasets"])
        self.runs_dir = Path(paths["runs"])
        self.logs_dir = Path(paths.get("logs", self.runs_dir / "logs"))
        self.server = self.raw["server"]
        self.profiles = self.raw["profiles"]
        self.dataset_cache = self.raw.get("dataset_cache") or {}

    def profile(self, name):
        if name not in self.profiles:
            raise ConfigError(f"profile '{name}' not in {self.path} (have: {', '.join(self.profiles)})")
        p = dict(self.profiles[name])
        p["name"] = name
        p["binary"] = Path(p["binary"])
        if not p["binary"].exists():
            raise ConfigError(f"binary of profile '{name}' not found: {p['binary']}")
        return p

    def server_dir(self, profile):
        return self.runs_dir / "server" / profile

    def dataset_dir(self, dataset_id):
        return self.datasets_dir / dataset_id


def load_datasets():
    return load_yaml("datasets")


def dataset_spec(dataset_id):
    specs = load_datasets()
    if dataset_id not in specs:
        raise ConfigError(f"unknown dataset '{dataset_id}' (have: {', '.join(specs)})")
    spec = dict(specs[dataset_id])
    spec["id"] = dataset_id
    return spec


def experiment_settings(experiment):
    """All ClickHouse setting names an experiment YAML refers to."""
    names = set(experiment.get("settings", {}))
    for method in experiment.get("methods", {}).values():
        names.update(method.get("settings", {}))
    return sorted(names)
