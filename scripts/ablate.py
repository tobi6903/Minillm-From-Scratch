"""Train the baseline and one variant per design choice, changing one thing at a time.

Runs one variant per GPU in parallel, resumes unfinished runs, skips finished ones.
"""

import json
import os
import subprocess
import sys
import time

from _bootstrap import ROOT
from minillm import config  # noqa: E402


def main():
    p = config.parser(__doc__)
    p.add_argument("--out", default="runs/ablation")
    p.add_argument("--only", nargs="*", help="run just these variants")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--max-hours", type=float)
    args = p.parse_args()
    cfg = config.load_config(args)
    ab = cfg["ablation"]
    variants = {"baseline": [], **ab["variants"]}
    if args.only:
        unknown = set(args.only) - set(variants)
        if unknown:
            sys.exit(f"unknown variants {sorted(unknown)}; choose from {sorted(variants)}")
        variants = {k: v for k, v in variants.items() if k in args.only or k == "baseline"}
    deadline = config.deadline_from(args.max_hours)
    env_base = dict(os.environ)
    if deadline:
        env_base["DEADLINE"] = str(deadline)

    queue = []
    for seed in args.seeds:
        for name, overrides in variants.items():
            out = os.path.join(args.out, name, f"seed{seed}")
            if os.path.exists(os.path.join(out, "final.pt")):
                continue
            sets = args.set + ab["shared"] + overrides + [f"train.seed={seed}"]
            queue.append((out, [sys.executable, os.path.join(ROOT, "scripts/train.py"),
                                "--config", args.config, "--out", out, "--set", *sets], sets))

    import torch

    gpus = [str(i) for i in range(torch.cuda.device_count())] or [""]
    running, failed, unfinished = {}, [], []
    while queue or running:
        for gpu in gpus:
            if gpu not in running and queue and not (deadline and time.time() > deadline):
                out, command, sets = queue.pop(0)
                # a variant may need its own tokenized data (tokenizer ablation)
                subprocess.run([sys.executable, os.path.join(ROOT, "scripts/prepare_data.py"),
                                "--config", args.config, "--set", *sets], check=True)
                os.makedirs(out, exist_ok=True)
                log = open(os.path.join(out, "stdout.txt"), "a")
                env = {**env_base, "CUDA_VISIBLE_DEVICES": gpu} if gpu else env_base
                print(f"start {out} on GPU {gpu or 'none (CPU)'}", flush=True)
                running[gpu] = (out, subprocess.Popen(command, env=env, stdout=log,
                                                      stderr=subprocess.STDOUT), log)
        for gpu, (out, proc, log) in list(running.items()):
            if proc.poll() is not None:
                log.close()
                del running[gpu]
                if proc.returncode == 3:
                    unfinished.append(out)
                elif proc.returncode:
                    failed.append(out)
                print(f"{out}: exit {proc.returncode}", flush=True)
        if queue and not running and deadline and time.time() > deadline:
            unfinished += [q[0] for q in queue]
            break
        time.sleep(2)

    with open(os.path.join(ROOT, args.out, "status.json") if not os.path.isabs(args.out)
              else os.path.join(args.out, "status.json"), "w") as f:
        json.dump({"failed": failed, "unfinished": unfinished}, f, indent=2)
    if failed:
        sys.exit(f"failed runs (see stdout.txt inside each): {failed}")
    sys.exit(3 if unfinished else 0)


if __name__ == "__main__":
    os.chdir(ROOT)
    main()
