"""Run every stage in order. Safe to rerun: finished stages are skipped and an
unfinished one resumes from its checkpoint.

    python scripts/run_pipeline.py --config configs/base.json --max-hours 11
"""

import os
import shutil
import socket
import subprocess
import sys
import time

from _bootstrap import ROOT
from minillm import config  # noqa: E402

STAGES = ["data", "pretrain", "sft", "pairs", "dpo", "eval", "extras", "ablation", "plots"]


def main():
    p = config.parser(__doc__)
    p.add_argument("--stages", nargs="+", default=STAGES, choices=STAGES)
    p.add_argument("--max-hours", type=float, help="stop cleanly before the session ends")
    p.add_argument("--runs", default="runs")
    p.add_argument("--results", default="results")
    args = p.parse_args()

    import torch

    gpus = torch.cuda.device_count()
    env = dict(os.environ)
    # less GPU memory fragmentation when batch widths vary
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    deadline = config.deadline_from(args.max_hours)
    if deadline:
        env["DEADLINE"] = str(deadline)
    def config_with(*more):  # argparse keeps only one --set, so merge them
        sets = [*args.set, *more]
        return ["--config", args.config] + (["--set", *sets] if sets else [])

    base_args = config_with()
    runs = args.runs

    def run(script, *extra, distributed=False):
        head = [sys.executable]
        if distributed and gpus > 1:
            with socket.socket() as s:  # a free local port for the GPUs to meet on
                s.bind(("127.0.0.1", 0))
                port = s.getsockname()[1]
            head += ["-m", "torch.distributed.run", "--nnodes=1", f"--nproc_per_node={gpus}",
                     "--master_addr=127.0.0.1", f"--master_port={port}"]
        command = head + [f"scripts/{script}", *extra]
        print("\n>>> " + " ".join(command), flush=True)
        return subprocess.run(command, env=env).returncode

    def train_stage(script, out, *extra, sets=()):
        if os.path.exists(os.path.join(out, "final.pt")):
            print(f"{out}: already finished")
            return True
        # torchrun hides the child's exit code, so completion is judged by final.pt
        code = run(script, *config_with(*sets), "--out", out, *extra, distributed=True)
        if os.path.exists(os.path.join(out, "final.pt")):
            return True
        if deadline and time.time() > deadline:
            return False
        sys.exit(f"{script} failed (exit code {code})")

    def step(script, *extra):
        if run(script, *extra):
            sys.exit(f"{script} failed")

    for stage in STAGES:
        if stage not in args.stages:
            continue
        if deadline and time.time() > deadline and stage != "plots":
            print("time limit reached; rerun to continue")
            break
        ok = True
        if stage == "data":
            step("prepare_data.py", *base_args)
        elif stage == "pretrain":
            ok = train_stage("train.py", f"{runs}/pretrain")
        elif stage == "sft":
            ok = train_stage("train_sft.py", f"{runs}/sft", "--init", f"{runs}/pretrain/final.pt")
        elif stage == "pairs":
            if not os.path.exists(f"{runs}/dpo_pairs.npz"):
                step("make_dpo_pairs.py", *base_args, "--model", f"{runs}/sft/final.pt",
                     "--out", f"{runs}/dpo_pairs.npz")
        elif stage == "dpo":
            ok = train_stage("train_dpo.py", f"{runs}/dpo", "--init", f"{runs}/sft/final.pt",
                             "--pairs", f"{runs}/dpo_pairs.npz")
        elif stage == "eval":
            step("evaluate.py", *base_args, "--models", f"sft={runs}/sft/final.pt",
                 f"dpo={runs}/dpo/final.pt", "--out", args.results)
        elif stage == "extras":  # does pretraining matter? does the DPO beta matter?
            ok = (train_stage("train_sft.py", f"{runs}/sft_scratch", "--init", "none")
                  and train_stage("train_dpo.py", f"{runs}/dpo_beta0.5", "--init",
                                  f"{runs}/sft/final.pt", "--pairs", f"{runs}/dpo_pairs.npz",
                                  sets=["dpo.beta=0.5"]))
            if ok:
                step("evaluate.py", *base_args, "--models",
                     f"sft_from_scratch={runs}/sft_scratch/final.pt",
                     f"sft={runs}/sft/final.pt", f"dpo={runs}/dpo/final.pt",
                     f"dpo_beta0.5={runs}/dpo_beta0.5/final.pt",
                     "--out", f"{args.results}/posttrain_ablation")
        elif stage == "ablation":
            code = run("ablate.py", *base_args, "--out", f"{runs}/ablation")
            if code not in (0, 3):
                sys.exit("ablation failed")
            ok = code == 0
        elif stage == "plots":
            step("plot.py", "--runs", runs, "--out", args.results)
        if not ok:
            print(f"{stage} is unfinished; rerun the same command to resume")
            if "plots" in args.stages:
                step("plot.py", "--runs", runs, "--out", args.results)
            break
    if shutil.which("du"):
        subprocess.run(["du", "-sh", runs], check=False)


if __name__ == "__main__":
    os.chdir(ROOT)
    main()
