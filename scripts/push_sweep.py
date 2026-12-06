"""Push-survival sweep: controllers x {standing, walking} x push sizes, fixed trial seeds.

    .venv/bin/python scripts/push_sweep.py --trials 50 --out results/push_sweep.json \
        --controllers ankle_hip,models/ppo_walk,models/ppo_push

Each (controller, condition) cell runs in its own process (``--jobs``). Per-trial outcomes are
saved so that individual episodes can be replayed (see scripts/make_gif.py).
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from humanoid_locomotion.evaluate import CONDITIONS


def run_cell(
    args: tuple[str, str, list[float], int, int],
) -> tuple[str, str, dict[str, list[int]]]:
    import torch

    torch.set_num_threads(1)
    from humanoid_locomotion.evaluate import make_controller, push_survival_trials

    name, cond, dvs, trials, seed = args
    ctrl = make_controller(name)
    res = push_survival_trials(ctrl, dvs, trials, CONDITIONS[cond], seed)
    return name, cond, {f"{k:.2f}": [int(b) for b in v] for k, v in res.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--controllers", default="ankle_hip,models/ppo_walk,models/ppo_push")
    ap.add_argument("--dvs", default="0.0,0.2,0.4,0.6,0.8")
    ap.add_argument("--trials", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", default="results/push_sweep.json")
    args = ap.parse_args()
    dvs = [float(x) for x in args.dvs.split(",")]
    cells = [
        (c, cond, dvs, args.trials, args.seed)
        for c in args.controllers.split(",")
        for cond in CONDITIONS
    ]
    out: dict[str, object] = {
        "protocol": "1 s before the push, survive 4 s after; trial t uses seed seed*1000+t",
        "conditions": {k: list(v) for k, v in CONDITIONS.items()},
        "trials": args.trials,
        "seed": args.seed,
        "cells": {},
    }
    # merge into an existing results file (same protocol) so controllers can be added later
    prev = Path(args.out)
    cells_out: dict[str, dict[str, object]] = {}
    if prev.exists():
        old = json.loads(prev.read_text())
        if old["trials"] == args.trials and old["seed"] == args.seed:
            cells_out = old["cells"]
    with ProcessPoolExecutor(args.jobs) as pool:
        for name, cond, res in pool.map(run_cell, cells):
            rates = {k: float(np.mean(v)) for k, v in res.items()}
            cells_out.setdefault(name, {})[cond] = {"survival": rates, "survived": res}
            print(name, cond, rates, flush=True)
    out["cells"] = cells_out
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))

    header = "| controller | condition | " + " | ".join(f"{d:.1f}" for d in dvs) + " |"
    print(header)
    print("|---|---|" + "---|" * len(dvs))
    for name, by_cond in cells_out.items():
        for cond, cell in by_cond.items():
            rates = cell["survival"]  # type: ignore[index]
            row = " | ".join(f"{100 * rates.get(f'{d:.2f}', float('nan')):.0f} %" for d in dvs)
            print(f"| `{name}` | {cond} | {row} |")


if __name__ == "__main__":
    main()
