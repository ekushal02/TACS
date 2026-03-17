"""
runner.py — Main experiment harness.

Runs all 9 conditions (3 schedulers × 3 task classes) × RUNS_PER_CONDITION times.
Writes results to results/experiment_results.csv in real time.

Usage:
    python runner.py --runs 10 --reset     # clean 10-run experiment (recommended)
    python runner.py --runs 1              # quick smoke test
    python runner.py --runs 10             # append to existing CSV (careful!)

Key flags:
    --reset      Delete existing CSV before running (ALWAYS use for clean experiments)
    --runs N     Runs per condition (10 recommended — balances stats power vs rate limits)
    --pace S     Seconds to sleep between conditions (default 8 — prevents Groq 429s)
    --min-acc F  Reject and retry runs with accuracy below this threshold (default 60.0)

Groq free tier limits: 30 req/min, 6,000 tokens/min.
With --pace 8 and 10 runs, the full experiment takes ~25 minutes.
"""

import argparse
import asyncio
import json
import os
import sys
import time
from typing import List

from dag_builder import ToolCallDAG
from executor import AsyncExecutor
from metrics import (
    CSVLogger,
    ExperimentRow,
    build_row,
    score_accuracy_local,
    score_accuracy_llm,
)
from schedulers import ALL_SCHEDULERS
from tasks import ALL_TASKS, TaskDefinition

# ── Configuration ─────────────────────────────────────────────────────────────
RUNS_PER_CONDITION = 10
USE_LLM_JUDGE      = False
JITTER             = 0.3
OUTPUT_DIR         = "results"
RESULTS_CSV        = os.path.join(OUTPUT_DIR, "experiment_results.csv")
SUMMARY_JSON       = os.path.join(OUTPUT_DIR, "summary.json")


# ─────────────────────────────────────────────────────────────────────────────
# Single experiment
# ─────────────────────────────────────────────────────────────────────────────

async def run_one(
    task: TaskDefinition,
    scheduler,
    run_id: int,
    executor: AsyncExecutor,
    use_llm_judge: bool,
) -> ExperimentRow:
    """Execute one condition: one scheduler × one task × one run."""

    dag = ToolCallDAG(task)
    plan = scheduler.schedule(dag)

    report = await executor.run(dag, plan, scheduler.name)

    if use_llm_judge:
        accuracy = await score_accuracy_llm(report, task.gold_answer)
    else:
        accuracy = score_accuracy_local(report, task.gold_answer)

    row = build_row(run_id, report, accuracy)
    return row


# ─────────────────────────────────────────────────────────────────────────────
# Main loop
# ─────────────────────────────────────────────────────────────────────────────

async def main(
    runs: int,
    jitter: float,
    use_llm_judge: bool,
    reset: bool,
    pace: float,
    min_acc: float,
) -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ── Reset CSV if requested ────────────────────────────────────────────────
    if reset and os.path.exists(RESULTS_CSV):
        os.remove(RESULTS_CSV)
        print(f"  [reset] Deleted {RESULTS_CSV} — starting clean.")

    executor = AsyncExecutor(jitter=jitter)
    logger   = CSVLogger(RESULTS_CSV)

    total_conditions = len(ALL_SCHEDULERS) * len(ALL_TASKS) * runs
    done = 0
    start_wall = time.perf_counter()

    print(f"\nTACS Experiment Runner")
    print(f"{'─' * 60}")
    print(f"  Tasks:          {[t.name for t in ALL_TASKS]}")
    print(f"  Schedulers:     {[s.name for s in ALL_SCHEDULERS]}")
    print(f"  Runs/condition: {runs}")
    print(f"  Total runs:     {total_conditions}")
    print(f"  Jitter:         {jitter}")
    print(f"  Pace (inter-condition sleep): {pace}s")
    print(f"  Min accuracy threshold: {min_acc}%")
    print(f"  LLM judge:      {use_llm_judge}")
    print(f"  Output:         {RESULTS_CSV}")
    print(f"{'─' * 60}\n")

    all_rows: List[ExperimentRow] = []
    condition_idx = 0

    for task in ALL_TASKS:
        for scheduler in ALL_SCHEDULERS:
            condition_idx += 1
            condition_latencies = []
            condition_accuracies = []
            condition_parallelism = []

            # Inter-condition pacing — prevents Groq 429 across conditions
            if condition_idx > 1 and pace > 0:
                print(f"  [pacing] Sleeping {pace:.0f}s between conditions...", flush=True)
                await asyncio.sleep(pace)

            valid_run_id = 0
            attempt = 0
            MAX_ATTEMPTS = runs * 3   # allow up to 3x retries per condition

            while valid_run_id < runs and attempt < MAX_ATTEMPTS:
                attempt += 1
                done += 1
                label = (f"[{valid_run_id+1:>2}/{runs}]  "
                         f"{task.name:<22}  {scheduler.name:<14}  "
                         f"attempt {attempt}")
                print(f"  {label}", end="", flush=True)

                row = await run_one(task, scheduler, valid_run_id + 1, executor, use_llm_judge)

                # ── Run validation: reject rate-limited / failed runs ─────────
                if row.accuracy_score < min_acc:
                    print(
                        f"  → {row.total_latency_s:.2f}s  "
                        f"acc={row.accuracy_score:.1f}  "
                        f"[REJECTED — below {min_acc}% threshold, retrying in 30s]"
                    )
                    await asyncio.sleep(30)   # wait for rate limit to clear
                    continue

                # Valid run — accept it
                valid_run_id += 1
                logger.append_live(row)
                all_rows.append(row)

                condition_latencies.append(row.total_latency_s)
                condition_accuracies.append(row.accuracy_score)
                condition_parallelism.append(row.parallelism_ratio)

                print(
                    f"  → {row.total_latency_s:.2f}s  "
                    f"acc={row.accuracy_score:.1f}  "
                    f"par={row.parallelism_ratio:.2f}x"
                )

            if valid_run_id < runs:
                print(f"  [WARNING] Only got {valid_run_id}/{runs} valid runs for "
                      f"{task.name}/{scheduler.name} after {attempt} attempts")

            # Per-condition summary line
            avg_lat = sum(condition_latencies) / len(condition_latencies)
            avg_acc = sum(condition_accuracies) / len(condition_accuracies)
            avg_par = sum(condition_parallelism) / len(condition_parallelism)
            print(
                f"  {'─'*54}\n"
                f"  MEAN  {task.name:<22}  {scheduler.name:<14}  "
                f"lat={avg_lat:.2f}s  acc={avg_acc:.1f}  par={avg_par:.2f}x\n"
            )

    # ── Build summary table ───────────────────────────────────────────────────
    summary = build_summary(all_rows)
    with open(SUMMARY_JSON, "w") as f:
        json.dump(summary, f, indent=2)

    elapsed = time.perf_counter() - start_wall
    print(f"\n{'─' * 60}")
    print(f"  Done in {elapsed:.1f}s.")
    print(f"  Results CSV : {RESULTS_CSV}")
    print(f"  Summary JSON: {SUMMARY_JSON}")
    print(f"{'─' * 60}\n")

    print_summary_table(summary)


# ─────────────────────────────────────────────────────────────────────────────
# Summary aggregation
# ─────────────────────────────────────────────────────────────────────────────

def build_summary(rows: List[ExperimentRow]) -> dict:
    """
    Compute mean ± std for each (task, scheduler) condition.
    This is the data that goes into Table I of the paper.
    """
    from collections import defaultdict
    import statistics

    buckets = defaultdict(list)
    for row in rows:
        key = (row.task_name, row.scheduler_name)
        buckets[key].append(row)

    summary = {}
    for (task, sched), bucket_rows in sorted(buckets.items()):
        lats   = [r.total_latency_s    for r in bucket_rows]
        accs   = [r.accuracy_score     for r in bucket_rows]
        pars   = [r.parallelism_ratio  for r in bucket_rows]
        costs  = [r.estimated_cost_usd for r in bucket_rows]

        def stats(vals):
            mean = sum(vals) / len(vals)
            std  = statistics.stdev(vals) if len(vals) > 1 else 0.0
            return {"mean": round(mean, 4), "std": round(std, 4)}

        summary[f"{task}__{sched}"] = {
            "task": task,
            "scheduler": sched,
            "latency_s":           stats(lats),
            "accuracy":            stats(accs),
            "parallelism_ratio":   stats(pars),
            "estimated_cost_usd":  stats(costs),
            "n_runs": len(bucket_rows),
        }

    return summary


def print_summary_table(summary: dict) -> None:
    """Print the 9-cell results table to stdout (copy into the paper)."""
    schedulers = ["S1_FIFO", "S2_HEFT", "S3_DEADLINE"]
    tasks = ["research_task", "data_analysis_task", "coding_task"]

    col_w = 26
    header = f"{'':22}" + "".join(f"{s:>{col_w}}" for s in schedulers)
    print(header)
    print("─" * (22 + col_w * 3))

    for task in tasks:
        lat_row  = f"  {task:<20}"
        acc_row  = f"  {'  accuracy':20}"
        par_row  = f"  {'  parallelism':20}"

        for sched in schedulers:
            key = f"{task}__{sched}"
            if key in summary:
                d = summary[key]
                lat = d["latency_s"]
                acc = d["accuracy"]
                par = d["parallelism_ratio"]
                lat_row += f"  {lat['mean']:.2f}±{lat['std']:.2f}s".rjust(col_w)
                acc_row += f"  {acc['mean']:.1f}±{acc['std']:.1f}".rjust(col_w)
                par_row += f"  {par['mean']:.2f}x±{par['std']:.2f}".rjust(col_w)
            else:
                lat_row += f"  {'—':>{col_w-2}}"
                acc_row += f"  {'—':>{col_w-2}}"
                par_row += f"  {'—':>{col_w-2}}"

        print(lat_row)
        print(acc_row)
        print(par_row)
        print()


# ─────────────────────────────────────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TACS experiment runner")
    parser.add_argument("--runs",    type=int,   default=RUNS_PER_CONDITION,
                        help="Valid runs per condition (default 10)")
    parser.add_argument("--jitter",  type=float, default=JITTER,
                        help="Latency variance fraction (default 0.3)")
    parser.add_argument("--reset",   action="store_true",
                        help="Delete existing CSV before running (use for clean experiments)")
    parser.add_argument("--pace",    type=float, default=8.0,
                        help="Seconds to sleep between conditions (default 8, prevents 429s)")
    parser.add_argument("--min-acc", type=float, default=60.0,
                        help="Reject runs below this accuracy % (default 60)")
    parser.add_argument("--llm-judge", action="store_true",
                        help="Use GPT-4o-mini as accuracy judge")
    args = parser.parse_args()

    asyncio.run(main(
        runs=args.runs,
        jitter=args.jitter,
        use_llm_judge=args.llm_judge,
        reset=args.reset,
        pace=args.pace,
        min_acc=args.min_acc,
    ))
