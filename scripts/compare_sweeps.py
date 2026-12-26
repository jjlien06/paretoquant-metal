#!/usr/bin/env python3
"""Replay saved budget grids and compare exact plans and allocator work."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from paretoquant.sweep import sweep_profile  # noqa: E402


def compare_sweep(directory):
    baseline = json.loads((directory / "sweep.json").read_bytes())
    profile = directory / "source-profile.json"
    if hashlib.sha256(profile.read_bytes()).hexdigest() != baseline["profile_sha256"]:
        raise ValueError(f"{directory}: profile differs from the archived input")

    replay = sweep_profile(
        profile, baseline["memory_fractions"], baseline["latency_factors"],
        max_states=baseline["max_states"],
    )
    before = after = feasible = regressions = 0
    for i, (old, new) in enumerate(zip(baseline["rows"], replay["rows"], strict=True)):
        # A tighter bound can detect infeasibility at an earlier unit.
        for row in (old, new):
            if row["status"] == "infeasible":
                row["error"].pop("message", None)
            elif row["status"] != "feasible":
                raise ValueError(f"{directory}: row {i} has an allocator error: {row['error']}")
        if old["status"] == new["status"] == "feasible":
            prior = old["solution"].pop("states_considered")
            current = new["solution"].pop("states_considered")
            before += prior
            after += current
            feasible += 1
            regressions += current > prior
        if old != new:
            raise ValueError(f"{directory}: row {i} changed budget, feasibility or plan")

    delta = f"{(after / before - 1):+.2%}" if before else "n/a"
    return (
        f"{directory.name}: {len(replay['rows'])} rows matched, {feasible} feasible. "
        f"States considered on feasible rows: {before:,} -> {after:,} ({delta}). "
        f"Rows with more states: {regressions}."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="*", type=Path,
                        help="Sweep archives (default: both shipped profiles)")
    directories = parser.parse_args().directories or [
        ROOT / "results" / f"portfolio-sweep-{size}-v1" for size in ("0.5b", "1.5b")
    ]
    for directory in directories:
        try:
            print(compare_sweep(directory), flush=True)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            parser.error(str(exc))


if __name__ == "__main__":
    main()
