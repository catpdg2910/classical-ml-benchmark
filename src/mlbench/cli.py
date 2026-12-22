"""Command-line entry point."""

import argparse
import logging
from pathlib import Path

import yaml

from .config import BENCH, config
from .datasets import REAL, SYN, load
from .models import REGISTRY
from .runner import run


def main() -> int:
    """Dispatch commands and distinguish failed jobs from invalid CLI usage."""
    p = argparse.ArgumentParser(prog="mlbench")
    sub = p.add_subparsers(dest="cmd", required=True)
    ds = sub.add_parser("datasets")
    ds.add_argument("action", choices=["list", "download"])
    sub.add_parser("benchmarks")
    r = sub.add_parser("run")
    r.add_argument("--profile", choices=["smoke", "standard", "extended"])
    r.add_argument("--config", type=Path)
    r.add_argument("--resume", type=Path)
    for key, values in [
        ("benchmark", BENCH),
        ("dataset", REAL + SYN),
        ("model", REGISTRY),
    ]:
        r.add_argument("--" + key, choices=list(values), action="append")
    sub.add_parser("report").add_argument("--run-dir", type=Path, required=True)
    a = p.parse_args()
    try:
        if a.cmd == "datasets":
            if a.action == "list":
                print(*REAL, *SYN)
            else:
                for name in REAL:
                    meta = load(name, 42, config("standard")).meta
                    print(name, meta["train"], meta["test"], meta["duplicates_all"])
            return 0
        if a.cmd == "benchmarks":
            print(*BENCH)
            return 0
        if a.cmd == "run":
            if a.resume:
                if any([a.profile, a.config, a.dataset, a.benchmark, a.model]):
                    p.error("Resume uses saved configuration")
                c = yaml.safe_load((a.resume / "config_snapshot.yaml").read_text())
            else:
                c = config(a.profile or "smoke", a.config)
                for key in ["dataset", "benchmark", "model"]:
                    if getattr(a, key):
                        c[key + "s"] = list(dict.fromkeys(getattr(a, key)))
            root = run(c, a.resume)
        else:
            root = a.run_dir
        from .report import report

        ok = report(root)
        print(root / "report.md")
        return 0 if ok else 1
    except Exception:
        logging.exception("Command failed")
        return 1
