"""
executor.py — Async execution engine.

Takes a scheduled plan (list of waves) and executes it:
  - Within each wave: all nodes dispatched concurrently via asyncio.gather
  - Between waves: strict sequential ordering (wave N+1 waits for wave N)

Returns a flat dict of {node_id: ToolResult} plus wall-clock timings.
"""

import asyncio
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from dag_builder import ToolCallDAG
from tools import ToolResult, execute_tool


@dataclass
class ExecutionRecord:
    """Per-node execution record captured during a run."""
    node_id: str
    tool_name: str
    wave_index: int
    start_time: float       # relative to execution start
    end_time: float         # relative to execution start
    latency_s: float
    tokens_used: int
    success: bool
    error: Optional[str] = None


@dataclass
class ExecutionReport:
    """Full report for one scheduler run on one task."""
    task_name: str
    scheduler_name: str
    total_latency_s: float          # wall-clock from first dispatch to last result
    total_tokens: int
    parallelism_ratio: float        # sequential_estimate / total_latency_s
    num_waves: int
    records: List[ExecutionRecord] = field(default_factory=list)
    outputs: Dict[str, str] = field(default_factory=dict)  # node_id → output text

    @property
    def sequential_estimate(self) -> float:
        return self.total_latency_s * self.parallelism_ratio


class AsyncExecutor:
    """
    Executes a scheduled plan respecting wave boundaries.
    Collects fine-grained per-node timing for the paper's analysis.
    """

    def __init__(self, jitter: float = 0.3):
        """
        jitter: std dev as fraction of mean latency in tool simulation.
                Set to 0.0 for fully deterministic runs.
        """
        self.jitter = jitter

    async def run(
        self,
        dag: ToolCallDAG,
        plan: List[List[str]],
        scheduler_name: str,
    ) -> ExecutionReport:
        """
        Execute the plan.

        Args:
            dag:            The ToolCallDAG (for node metadata).
            plan:           Scheduled waves from a scheduler.
            scheduler_name: Label stored in the report.

        Returns:
            ExecutionReport with all per-node timings and aggregated metrics.
        """
        records: List[ExecutionRecord] = []
        outputs: Dict[str, str] = {}

        # Estimate sequential time for parallelism ratio denominator
        sequential_estimate = sum(
            dag.node_attr(n, "estimated_latency")
            for n in dag.graph.nodes
        )

        wall_start = time.perf_counter()

        for wave_idx, wave in enumerate(plan):
            wave_start = time.perf_counter() - wall_start

            # Dispatch all nodes in this wave concurrently
            tasks = {
                node: asyncio.create_task(
                    self._execute_node(dag, node, wave_start)
                )
                for node in wave
            }
            results = await asyncio.gather(*tasks.values(), return_exceptions=False)

            for node, result in zip(tasks.keys(), results):
                rec = ExecutionRecord(
                    node_id=node,
                    tool_name=result.tool_name,
                    wave_index=wave_idx,
                    start_time=wave_start,
                    end_time=time.perf_counter() - wall_start,
                    latency_s=result.latency_s,
                    tokens_used=result.tokens_used,
                    success=result.success,
                    error=result.error,
                )
                records.append(rec)
                outputs[node] = result.output if result.success else f"ERROR: {result.error}"

        total_latency = time.perf_counter() - wall_start
        total_tokens = sum(r.tokens_used for r in records)
        parallelism_ratio = round(sequential_estimate / total_latency, 3) if total_latency > 0 else 1.0

        return ExecutionReport(
            task_name=dag.task.name,
            scheduler_name=scheduler_name,
            total_latency_s=round(total_latency, 4),
            total_tokens=total_tokens,
            parallelism_ratio=parallelism_ratio,
            num_waves=len(plan),
            records=records,
            outputs=outputs,
        )

    async def _execute_node(
        self,
        dag: ToolCallDAG,
        node_id: str,
        wave_start: float,
    ) -> ToolResult:
        tool_name = dag.node_attr(node_id, "tool_name")
        return await execute_tool(tool_name, jitter=self.jitter)
