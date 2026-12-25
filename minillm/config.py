"""Config files with command-line overrides, shared by the scripts."""

import argparse
import json
import os
import time


def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", default="configs/base.json")
    p.add_argument("--set", nargs="*", default=[], metavar="section.key=value",
                   help="override config values, e.g. model.norm=layer train.lr=3e-4")
    return p


def load_config(args):
    with open(args.config) as f:
        cfg = json.load(f)
    for item in args.set:
        key, value = item.split("=", 1)
        section, name = key.split(".", 1)
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            pass
        cfg.setdefault(section, {})[name] = value
    return cfg


def deadline_from(max_hours):
    """Absolute stop time: --max-hours, or the DEADLINE environment variable."""
    ends = []
    if max_hours:
        ends.append(time.time() + max_hours * 3600)
    if os.environ.get("DEADLINE"):
        ends.append(float(os.environ["DEADLINE"]))
    return min(ends) if ends else None
