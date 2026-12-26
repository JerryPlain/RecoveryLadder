"""One directory per run, with everything the run produced and where it came from.

    runs/<setting>/<experiment>/<date>_<tag>/
        manifest.json   code version, inputs with their hashes, command, machine
        config.yaml     the exact configuration
        metrics.json    headline numbers
        tables/         one row per episode (csv)
        videos/         the episodes (mp4)
        data/           states, actions, features, weights

A debug run goes to runs_debug/ with the time of day in its name, so that it can be repeated as often as needed. Neither
folder is tracked by git; what the README reports is kept in results/.
"""
import csv
import hashlib
import json
import platform
import re
import socket
import subprocess
import sys
import time
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]


class Run:
    def __init__(self, setting, experiment, tag, config, inputs=(), debug=False):
        """Create the directory of a new run and write its manifest and config."""
        stamp = time.strftime("%Y-%m-%d_%H%M%S" if debug else "%Y-%m-%d")
        self.dir = REPO / ("runs_debug" if debug else "runs") / setting / experiment / f"{stamp}_{tag}"
        if self.dir.exists():
            raise FileExistsError(f"{self.dir} exists; choose another tag")
        self.data = self.dir / "data"
        for folder in (self.dir / "tables", self.data):
            folder.mkdir(parents=True)
        (self.dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        (self.dir / "manifest.json").write_text(json.dumps(manifest(inputs), indent=2, default=str))
        print(f"run directory: {self.dir}", flush=True)

    @classmethod
    def reopen(cls, run_dir):
        """An existing run, to add to it; the addition is noted in its manifest."""
        run = cls.__new__(cls)
        run.dir = Path(run_dir)
        run.data, path = run.dir / "data", run.dir / "manifest.json"
        info = json.loads(path.read_text())
        info.setdefault("continued", []).append(manifest())
        path.write_text(json.dumps(info, indent=2, default=str))
        return run

    def save_metrics(self, metrics):
        (self.dir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))
        print(json.dumps(metrics, indent=2, default=float), flush=True)

    def save_rows(self, name, rows):
        """A list of dicts with the same keys as tables/<name>.csv."""
        with open(self.dir / "tables" / f"{name}.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else [])
            writer.writeheader()
            writer.writerows(rows)


def rows_of(run_dir, name="episodes"):
    """The rows of a run's table, every value a string."""
    with open(Path(run_dir) / "tables" / f"{name}.csv") as f:
        return list(csv.DictReader(f))


def find_run(parent, tag):
    """The one run under ``parent`` tagged exactly ``tag``. A tag that merely ends with it does not count."""
    parent, pattern = Path(parent), re.compile(r"\d{4}-\d{2}-\d{2}(_\d{6})?_" + re.escape(tag))
    found = sorted(p for p in parent.glob(f"*_{tag}") if pattern.fullmatch(p.name))
    if len(found) != 1:
        raise FileNotFoundError(f"expected one run tagged {tag} in {parent}, found {[p.name for p in found]}")
    return found[0]


def manifest(inputs=()):
    """What produced a run: the code, the inputs, the machine."""
    return {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "host": socket.gethostname(), "command": sys.argv,
            "commit": git("rev-parse", "HEAD"), "uncommitted_changes": bool(git("status", "--porcelain", "--untracked-files=no")),
            "python": platform.python_version(), "inputs": {str(p): sha256(p) for p in inputs if Path(p).is_file()}}


def git(*args, cwd=REPO):
    try:
        return subprocess.check_output(["git", *args], cwd=cwd, stderr=subprocess.DEVNULL).decode().strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def sha256(path, block=1 << 20):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(block), b""):
            digest.update(chunk)
    return digest.hexdigest()
