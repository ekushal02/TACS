"""
metrics.py — Accuracy evaluator and CSV metrics logger.

Accuracy scoring:
  Uses a rubric-based evaluator that scores the aggregated tool outputs
  against the task's gold_answer on 4 dimensions (0–25 each → 0–100):
    1. Coverage      — are all required output types present?
    2. Coherence     — do outputs form a consistent chain?
    3. Completeness  — is the final output non-empty and well-formed?
    4. Correctness   — does it match key terms from the gold answer?

  For a real paper with API budget, replace `score_accuracy_local` with
  `score_accuracy_llm` which calls GPT-4o as a judge (included below).
"""

import csv
import json
import os
import re
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional

from executor import ExecutionReport


# ─────────────────────────────────────────────────────────────────────────────
# Accuracy evaluator
# ─────────────────────────────────────────────────────────────────────────────

def score_accuracy_local(
    report: ExecutionReport,
    gold_answer: str,
) -> float:
    """
    Rubric-based accuracy scorer (no API calls).
    Reliable enough for preliminary runs; replace with LLM judge for paper.

    Returns a score in [0, 100].
    """
    outputs = report.outputs
    combined = " ".join(str(v) for v in outputs.values()).lower()
    gold_lower = gold_answer.lower()

    # 1. Coverage: did all tool calls succeed?
    success_count = sum(1 for r in report.records if r.success)
    coverage = (success_count / max(len(report.records), 1)) * 25

    # 2. Coherence: are there no error strings in the outputs?
    error_count = sum(1 for v in outputs.values() if "ERROR" in str(v))
    coherence = max(0, 25 - error_count * 8)

    # 3. Completeness: output is non-trivially long
    completeness = min(25, len(combined) / 20)

    # 4. Correctness: overlap of key terms with gold answer
    gold_terms = set(re.findall(r'\b\w{4,}\b', gold_lower))
    output_terms = set(re.findall(r'\b\w{4,}\b', combined))
    overlap = len(gold_terms & output_terms)
    correctness = min(25, (overlap / max(len(gold_terms), 1)) * 50)

    return round(coverage + coherence + completeness + correctness, 2)


async def score_accuracy_llm(
    report: ExecutionReport,
    gold_answer: str,
    api_key: Optional[str] = None,
) -> float:
    """
    LLM-as-judge scorer using OpenAI GPT-4o-mini.
    Costs ~$0.002 per evaluation call.
    Enable in runner.py by setting USE_LLM_JUDGE = True.
    """
    try:
        import openai
        key = api_key or os.environ.get("OPENAI_API_KEY")
        if not key:
            return score_accuracy_local(report, gold_answer)

        client = openai.AsyncOpenAI(api_key=key)
        combined_output = "\n".join(
            f"[{node_id}] {output}"
            for node_id, output in report.outputs.items()
        )
        prompt = (
            f"You are evaluating the output of an LLM agent task.\n\n"
            f"GOLD ANSWER (what a perfect response looks like):\n{gold_answer}\n\n"
            f"AGENT OUTPUT:\n{combined_output}\n\n"
            f"Score the agent output from 0 to 100 based on how well it satisfies "
            f"the gold answer. Return ONLY a single integer, no explanation."
        )
        response = await client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=5,
            temperature=0,
        )
        score_str = response.choices[0].message.content.strip()
        return float(score_str)
    except Exception:
        return score_accuracy_local(report, gold_answer)


# ─────────────────────────────────────────────────────────────────────────────
# CSV logger
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ExperimentRow:
    """One row in the results CSV — one scheduler × one task × one run."""
    run_id: int
    task_name: str
    scheduler_name: str
    total_latency_s: float
    total_tokens: int
    estimated_cost_usd: float     # tokens × $0.00015 per 1K (gpt-4o-mini pricing)
    parallelism_ratio: float
    num_waves: int
    accuracy_score: float
    sequential_estimate_s: float


CSV_COLUMNS = [
    "run_id", "task_name", "scheduler_name",
    "total_latency_s", "total_tokens", "estimated_cost_usd",
    "parallelism_ratio", "num_waves", "accuracy_score",
    "sequential_estimate_s",
]

COST_PER_1K_TOKENS = 0.00015   # gpt-4o-mini input pricing as of 2025


def build_row(
    run_id: int,
    report: ExecutionReport,
    accuracy: float,
) -> ExperimentRow:
    cost = (report.total_tokens / 1000) * COST_PER_1K_TOKENS
    return ExperimentRow(
        run_id=run_id,
        task_name=report.task_name,
        scheduler_name=report.scheduler_name,
        total_latency_s=report.total_latency_s,
        total_tokens=report.total_tokens,
        estimated_cost_usd=round(cost, 6),
        parallelism_ratio=report.parallelism_ratio,
        num_waves=report.num_waves,
        accuracy_score=accuracy,
        sequential_estimate_s=round(report.sequential_estimate, 4),
    )


class CSVLogger:
    def __init__(self, output_path: str):
        self.output_path = output_path
        self._rows: List[ExperimentRow] = []

    def add(self, row: ExperimentRow) -> None:
        self._rows.append(row)

    def flush(self) -> None:
        """Write all accumulated rows to CSV (overwrites existing file)."""
        os.makedirs(os.path.dirname(self.output_path) or ".", exist_ok=True)
        with open(self.output_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
            writer.writeheader()
            for row in self._rows:
                writer.writerow(asdict(row))
        print(f"  [logger] Wrote {len(self._rows)} rows → {self.output_path}")

    def append_live(self, row: ExperimentRow) -> None:
        """Append a single row immediately (safe for long runs)."""
        write_header = not os.path.exists(self.output_path)
        os.makedirs(os.path.dirname(self.output_path) or ".", exist_ok=True)
        with open(self.output_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
            if write_header:
                writer.writeheader()
            writer.writerow(asdict(row))
