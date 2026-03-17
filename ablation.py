"""
ablation.py — Ablation study: HEFT sensitivity to latency estimate accuracy.

Tests how much S2 HEFT degrades when TOOL_SPECS latency priors are wrong.
Runs S2 with 4 noise levels: 0%, ±25%, ±50%, ±75% estimation error.

Usage:
    python ablation.py --runs 5 --reset
    python ablation.py --runs 5 --reset --latex

This produces Section 6.4 of the paper and Figure 2.
"""

import argparse, asyncio, csv, math, os, random, statistics, time
from collections import defaultdict
from copy import deepcopy

from dag_builder import ToolCallDAG
from executor import AsyncExecutor
from metrics import build_row, score_accuracy_local, CSVLogger
from schedulers import HEFTScheduler
from tasks import ALL_TASKS
from tools import TOOL_SPECS, ToolSpec


ABLATION_CSV = "results/ablation_results.csv"
NOISE_LEVELS = [0.0, 0.25, 0.50, 0.75]   # fraction of true latency as noise std


def make_noisy_specs(noise_frac: float, seed: int) -> dict:
    """
    Return a copy of TOOL_SPECS with Gaussian noise added to estimated_latency_s.
    noise_frac=0.0 → perfect priors. noise_frac=0.5 → ±50% error (std=50% of mean).
    Clamps to minimum 0.05s to avoid zero/negative priors.
    """
    rng = random.Random(seed)
    noisy = {}
    for name, spec in TOOL_SPECS.items():
        if noise_frac == 0.0:
            noisy[name] = spec
        else:
            sigma = spec.estimated_latency_s * noise_frac
            noisy_latency = max(0.05, rng.gauss(spec.estimated_latency_s, sigma))
            noisy[name] = ToolSpec(
                name=spec.name,
                estimated_latency_s=noisy_latency,
                priority=spec.priority,
                token_cost=spec.token_cost,
            )
    return noisy


async def run_ablation_condition(
    task, noise_frac: float, run_id: int, executor: AsyncExecutor, seed: int
) -> dict:
    """Run S2 HEFT once with noisy priors. Returns result dict."""
    import tools as tools_module

    # Temporarily patch TOOL_SPECS with noisy version
    original_specs = deepcopy(tools_module.TOOL_SPECS)
    noisy = make_noisy_specs(noise_frac, seed=seed + run_id * 100)
    tools_module.TOOL_SPECS.update(noisy)

    try:
        dag = ToolCallDAG(task)
        scheduler = HEFTScheduler()
        plan = scheduler.schedule(dag)
        report = await executor.run(dag, plan, "S2_HEFT_ABLATION")
        accuracy = score_accuracy_local(report, task.gold_answer)
    finally:
        # Always restore original specs
        tools_module.TOOL_SPECS.clear()
        tools_module.TOOL_SPECS.update(original_specs)

    return {
        "task_name":        task.name,
        "noise_level":      noise_frac,
        "run_id":           run_id,
        "latency_s":        round(report.total_latency_s, 4),
        "parallelism_ratio": round(report.parallelism_ratio, 4),
        "accuracy":         round(accuracy, 2),
        "num_waves":        report.num_waves,
    }


ABLATION_COLS = [
    "task_name", "noise_level", "run_id",
    "latency_s", "parallelism_ratio", "accuracy", "num_waves"
]


async def main(runs: int, reset: bool, pace: float, latex: bool) -> None:
    os.makedirs("results", exist_ok=True)
    if reset and os.path.exists(ABLATION_CSV):
        os.remove(ABLATION_CSV)
        print(f"[reset] Deleted {ABLATION_CSV}")

    executor = AsyncExecutor(jitter=0.0)  # no jitter — isolate noise effect
    all_rows = []

    total = len(NOISE_LEVELS) * len(ALL_TASKS) * runs
    done = 0

    print(f"\nTACS Ablation Study — HEFT Latency Estimate Sensitivity")
    print(f"{'─'*60}")
    print(f"  Noise levels: {[f'{int(n*100)}%' for n in NOISE_LEVELS]}")
    print(f"  Tasks:        {[t.name for t in ALL_TASKS]}")
    print(f"  Runs each:    {runs}")
    print(f"  Total runs:   {total}")
    print(f"{'─'*60}\n")

    for noise in NOISE_LEVELS:
        for task in ALL_TASKS:
            lats, pars, accs = [], [], []
            for run_id in range(1, runs + 1):
                done += 1
                print(f"  [{done:>3}/{total}]  noise={int(noise*100):>3}%  "
                      f"{task.name:<22}  run {run_id}", end="", flush=True)

                row = await run_ablation_condition(task, noise, run_id, executor, seed=42)
                lats.append(row["latency_s"])
                pars.append(row["parallelism_ratio"])
                accs.append(row["accuracy"])
                all_rows.append(row)

                # Append to CSV live
                write_header = not os.path.exists(ABLATION_CSV)
                with open(ABLATION_CSV, "a", newline="") as f:
                    import csv as csv_mod
                    w = csv_mod.DictWriter(f, fieldnames=ABLATION_COLS)
                    if write_header: w.writeheader()
                    w.writerow(row)

                print(f"  → {row['latency_s']:.2f}s  par={row['parallelism_ratio']:.2f}x  acc={row['accuracy']:.1f}")

            if pace > 0 and not (noise == NOISE_LEVELS[-1] and task == ALL_TASKS[-1]):
                await asyncio.sleep(pace)

    # Summary table
    print(f"\n{'─'*72}")
    print(f" ABLATION RESULTS — Effect of Estimation Error on HEFT Performance")
    print(f"{'─'*72}")

    buckets = defaultdict(lambda: defaultdict(list))
    for row in all_rows:
        buckets[row["task_name"]][row["noise_level"]].append(row)

    for task in ALL_TASKS:
        print(f"\n  {task.name}")
        print(f"  {'Noise':>6}  {'Lat mean':>10}  {'Lat std':>8}  {'Par ratio':>10}  {'Accuracy':>9}")
        for noise in NOISE_LEVELS:
            rows_n = buckets[task.name][noise]
            if not rows_n: continue
            lats = [r["latency_s"] for r in rows_n]
            pars = [r["parallelism_ratio"] for r in rows_n]
            accs = [r["accuracy"] for r in rows_n]
            print(f"  {int(noise*100):>5}%  "
                  f"{statistics.mean(lats):>10.3f}  "
                  f"{statistics.stdev(lats) if len(lats)>1 else 0:>8.3f}  "
                  f"{statistics.mean(pars):>10.3f}  "
                  f"{statistics.mean(accs):>9.1f}")

    if latex:
        _print_latex(all_rows)

    print(f"\n  Saved: {ABLATION_CSV}")


def _print_latex(rows):
    print(f"\n{'─'*72}")
    print(" LaTeX — Section 6.4 Ablation Table\n")
    print(r"\begin{table}[t]")
    print(r"\centering")
    print(r"\caption{Ablation: HEFT Latency Reduction vs. Estimation Error (n=5 per cell)}")
    print(r"\label{tab:ablation}")
    print(r"\begin{tabular}{lrrrr}")
    print(r"\hline")
    print(r"Noise Level & \multicolumn{2}{c}{Latency (s)} & Par. Ratio & Accuracy \\")
    print(r" & Mean & Std & & \\")
    print(r"\hline")

    buckets = defaultdict(lambda: defaultdict(list))
    for row in rows:
        buckets["all"][row["noise_level"]].append(row)

    from collections import defaultdict as dd
    all_by_noise = defaultdict(list)
    for row in rows:
        all_by_noise[row["noise_level"]].append(row)

    for noise in NOISE_LEVELS:
        r_list = all_by_noise[noise]
        if not r_list: continue
        lats = [r["latency_s"] for r in r_list]
        pars = [r["parallelism_ratio"] for r in r_list]
        accs = [r["accuracy"] for r in r_list]
        std = statistics.stdev(lats) if len(lats) > 1 else 0.0
        print(f"$\\pm${int(noise*100)}\\% & {statistics.mean(lats):.2f} & "
              f"{std:.2f} & {statistics.mean(pars):.2f}x & {statistics.mean(accs):.1f} \\\\")

    print(r"\hline")
    print(r"\end{tabular}")
    print(r"\end{table}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs",  type=int,   default=5)
    parser.add_argument("--reset", action="store_true")
    parser.add_argument("--pace",  type=float, default=5.0)
    parser.add_argument("--latex", action="store_true")
    args = parser.parse_args()
    asyncio.run(main(args.runs, args.reset, args.pace, args.latex))
