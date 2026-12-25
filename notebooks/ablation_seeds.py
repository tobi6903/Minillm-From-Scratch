# Kaggle cell: 3 seeds for the close ablations plus the baseline.
# Input: the output of the finished notebook run.
# Settings: GPU T4 x2, Internet on.
import glob, os, shutil, subprocess, sys, time
import torch

assert torch.cuda.device_count() > 0, "set Accelerator to GPU T4 x2"
print("GPUs:", torch.cuda.device_count())

os.environ["DEADLINE"] = str(time.time() + 11 * 3600)
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
PROJECT = "/kaggle/working/minillm-project"
os.makedirs(PROJECT, exist_ok=True)

# data and finished ablation runs from the earlier output
old = [p for p in glob.glob("/kaggle/input/**/minillm-project", recursive=True)
       if os.path.isdir(os.path.join(p, "runs", "ablation"))]
print("attached inputs:", glob.glob("/kaggle/input/*") + glob.glob("/kaggle/input/*/*/*"))
assert old, "attach the finished notebook's output as an input"
for part in ("data", "runs/ablation"):
    src = os.path.join(old[0], part)
    if os.path.isdir(src):
        shutil.copytree(src, os.path.join(PROJECT, part), dirs_exist_ok=True)
        print("restored", src)

# code: the same files that trained seed 0, taken from that output
for part in ("minillm", "scripts", "configs"):
    shutil.copytree(os.path.join(old[0], part), os.path.join(PROJECT, part), dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__"))
os.chdir(PROJECT)

# seed 0 is already done, so this trains 12 runs: 6 variants x seeds 1 and 2
code = subprocess.run([
    sys.executable, "scripts/ablate.py",
    "--only", "layernorm", "constant_lr", "no_weight_decay", "no_grad_clip", "untied_weights",
    "--seeds", "0", "1", "2",
    "--set", "data.raw_dir=/kaggle/tmp/raw",
]).returncode
print("finished" if code == 0 else "time ran out, run again" if code == 3 else f"failed with code {code}")

subprocess.run([sys.executable, "scripts/plot.py", "--runs", "runs", "--out", "results"], check=True)
print(open("results/ablation.md").read())
