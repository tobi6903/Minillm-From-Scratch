"""Loss curves and the ablation table/figures from the CSV logs."""

import argparse
import csv
import glob
import json
import os
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def read(path, column):
    with open(path) as f:
        rows = [r for r in csv.DictReader(f) if r.get(column)]
    return [int(r["step"]) for r in rows], [float(r[column]) for r in rows]


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("wrote", path)


def loss_curves(runs, out):
    for stage, title in (("pretrain", "Pretraining"), ("sft", "Instruction tuning"), ("dpo", "DPO")):
        log = os.path.join(runs, stage, "log.csv")
        if not os.path.exists(log):
            continue
        fig, ax = plt.subplots(figsize=(7, 4))
        for column, label in (("loss", "train"), ("val_loss", "validation")):
            x, y = read(log, column)
            if x:
                ax.plot(x, y, label=label)
        ax.set(title=title, xlabel="optimizer step", ylabel="loss (nats/token)" if stage != "dpo" else "DPO loss")
        ax.legend()
        ax.grid(alpha=0.3)
        save(fig, os.path.join(out, f"loss_{stage}.png"))


def ablation(runs, out):
    groups, unfinished = {}, []
    for log in sorted(glob.glob(os.path.join(runs, "ablation", "*", "seed*", "log.csv"))):
        run = os.path.dirname(log)
        name = os.path.basename(os.path.dirname(run))
        if not os.path.exists(os.path.join(run, "final.pt")):
            unfinished.append(run)  # a half-trained run would make the comparison unfair
            continue
        x, y = read(log, "val_bpb")
        with open(os.path.join(run, "config.json")) as f:
            params = json.load(f)["params"]
        if x:
            groups.setdefault(name, []).append((x, y, params))
    if unfinished:
        print("left out of the ablation (not finished):", ", ".join(unfinished))
    if not groups:
        return

    fig, ax = plt.subplots(figsize=(9, 5))
    for i, (name, seeds) in enumerate(groups.items()):
        x, y, _ = seeds[0]
        ax.plot(x, y, label=name, color="black" if name == "baseline" else plt.cm.tab20(i % 20))
    ax.set(title="Ablation: validation loss", xlabel="optimizer step", ylabel="bits per byte")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3)
    save(fig, os.path.join(out, "ablation_curves.png"))

    final = {n: [y[-1] for _, y, _ in s] for n, s in groups.items()}
    base = statistics.mean(final["baseline"]) if "baseline" in final else None
    order = sorted(final, key=lambda n: statistics.mean(final[n]))
    lines = ["| variant | params (M) | val bits/byte | vs baseline | seeds |", "|---|---|---|---|---|"]
    for n in order:
        mean = statistics.mean(final[n])
        spread = f" ± {statistics.stdev(final[n]):.4f}" if len(final[n]) > 1 else ""
        delta = f"{mean - base:+.4f}" if base else ""
        lines.append(f"| {n} | {groups[n][0][2] / 1e6:.1f} | {mean:.4f}{spread} | {delta} | {len(final[n])} |")
    with open(os.path.join(out, "ablation.md"), "w") as f:
        f.write("\n".join(lines) + "\n\nLower is better. With one seed, treat small differences as noise.\n")
    print("\n".join(lines))

    if base:
        others = [n for n in order if n != "baseline"]
        if others:
            fig, ax = plt.subplots(figsize=(8, 0.4 * len(others) + 1.5))
            ax.barh(others, [statistics.mean(final[n]) - base for n in others])
            ax.axvline(0, color="black", linewidth=1)
            ax.set(title="Change from baseline (right = worse)", xlabel="bits per byte")
            ax.invert_yaxis()
            save(fig, os.path.join(out, "ablation_delta.png"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", default="runs")
    p.add_argument("--out", default="results")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    loss_curves(args.runs, args.out)
    ablation(args.runs, args.out)


if __name__ == "__main__":
    main()
