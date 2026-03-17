"""
schedulers.py — Three scheduling algorithms (S1, S2, S3).

All schedulers share the same interface:
    schedule(dag: ToolCallDAG) -> List[List[str]]

Returns an execution plan: a list of "waves", where each wave is a list
of node IDs that can be dispatched in parallel. The executor processes
waves sequentially but dispatches all nodes within a wave concurrently.

S1 — FIFO Sequential       : trivial baseline, one node per wave
S2 — HEFT Parallel         : rank-based, groups independent nodes by rank tier
S3 — Deadline-Aware        : priority + EDF, preempts low-priority stragglers
"""

import heapq
import math
from typing import Dict, List, Set, Tuple

from dag_builder import ToolCallDAG


# ─────────────────────────────────────────────────────────────────────────────
# S1 — FIFO Sequential (baseline)
# ─────────────────────────────────────────────────────────────────────────────

class FIFOScheduler:
    """
    Baseline scheduler. Executes tool calls one at a time in topological order.
    Equivalent to how every LLM agent framework works today.
    Parallelism ratio = 1.0 by definition.
    """

    name = "S1_FIFO"

    def schedule(self, dag: ToolCallDAG) -> List[List[str]]:
        """Returns one node per wave — fully sequential."""
        return [[node] for node in dag.topological_order()]


# ─────────────────────────────────────────────────────────────────────────────
# S2 — HEFT Parallel
# ─────────────────────────────────────────────────────────────────────────────

class HEFTScheduler:
    """
    Heterogeneous Earliest Finish Time (HEFT) adapted for LLM tool calls.

    Algorithm:
    1. Compute upward rank rank_u(n) for every node (recursive, from exits).
    2. Sort all nodes by rank_u descending (highest rank = most critical).
    3. Build execution waves: greedily assign each node to the earliest wave
       where all its predecessors have already been assigned to prior waves.
       Nodes with no unmet dependencies in the same wave are batched together.

    This maximises parallelism along the critical path while respecting deps.
    Time complexity: O(n²) for rank computation + wave assignment.

    Reference: Topcuoglu, H., Hariri, S., Wu, M. (2002). Performance-effective
    and low-complexity task scheduling for heterogeneous computing.
    IEEE Transactions on Parallel and Distributed Systems, 13(3), 260-274.
    """

    name = "S2_HEFT"

    def schedule(self, dag: ToolCallDAG) -> List[List[str]]:
        ranks = dag.compute_upward_ranks()

        # Sort all nodes by descending rank (most critical first)
        sorted_nodes = sorted(dag.graph.nodes, key=lambda n: ranks[n], reverse=True)

        # Assign each node to the earliest wave index where all preds are done
        node_wave: Dict[str, int] = {}
        for node in sorted_nodes:
            preds = dag.predecessors(node)
            if not preds:
                earliest = 0
            else:
                # Must be placed after all predecessors' waves
                earliest = max(node_wave[p] for p in preds) + 1
            node_wave[node] = earliest

        # Group nodes into waves
        max_wave = max(node_wave.values()) if node_wave else 0
        waves: List[List[str]] = [[] for _ in range(max_wave + 1)]
        for node, wave_idx in node_wave.items():
            waves[wave_idx].append(node)

        # Remove any empty waves (shouldn't happen but defensive)
        return [w for w in waves if w]


# ─────────────────────────────────────────────────────────────────────────────
# S3 — Deadline-Aware Priority Scheduler
# ─────────────────────────────────────────────────────────────────────────────

class DeadlineAwareScheduler:
    """
    Assigns a soft deadline D(n) to each node based on its priority and
    estimated latency, then schedules using Earliest Deadline First (EDF).
    Low-priority nodes that miss their deadline window are pushed back.

    Deadline assignment:
        budget = sum of all estimated latencies (sequential upper bound)
        D(n) = (budget / n_nodes) * (4 - priority(n))
               + sum of estimated latencies on the longest path TO n

    This means:
        - priority=3 nodes get tighter deadlines → scheduled earlier
        - priority=1 nodes get relaxed deadlines → deferred if needed

    Wave construction (EDF variant):
        For each wavefront of "ready" nodes (all deps satisfied),
        sort by deadline ascending and greedily batch into waves,
        respecting a parallelism cap (max_parallel) to avoid
        flooding the executor with too many concurrent calls.

    Preemption simulation:
        Nodes whose estimated latency exceeds a timeout threshold τ
        are flagged and placed in their own wave (isolated execution),
        preventing them from blocking shorter co-scheduled nodes.
    """

    name = "S3_DEADLINE"

    def __init__(self, max_parallel: int = 4, timeout_multiplier: float = 2.5):
        self.max_parallel = max_parallel
        self.timeout_multiplier = timeout_multiplier

    def _compute_deadlines(self, dag: ToolCallDAG) -> Dict[str, float]:
        """
        Compute deadline for each node.
        D(n) = path_weight_to_n + slack_factor(priority)
        where slack_factor scales inversely with priority.
        """
        graph = dag.graph
        budget = sum(
            graph.nodes[n]["estimated_latency"] for n in graph.nodes
        )
        n_nodes = graph.number_of_nodes()
        base_slot = budget / n_nodes if n_nodes else 1.0

        # Longest path weight from any source to each node (critical path prefix)
        path_weight: Dict[str, float] = {}
        for node in nx_topo_sort(dag):
            preds = dag.predecessors(node)
            w = graph.nodes[node]["estimated_latency"]
            if not preds:
                path_weight[node] = w
            else:
                path_weight[node] = w + max(path_weight[p] for p in preds)

        deadlines: Dict[str, float] = {}
        for node in graph.nodes:
            priority = graph.nodes[node]["priority"]
            # Higher priority → tighter multiplier (closer deadline)
            slack_multiplier = (4 - priority)          # priority 3→1, 2→2, 1→3
            deadlines[node] = path_weight[node] + base_slot * slack_multiplier

        return deadlines

    def _is_timeout_candidate(self, dag: ToolCallDAG, node: str) -> bool:
        """Flag nodes whose latency far exceeds the per-node average."""
        avg = sum(
            dag.graph.nodes[n]["estimated_latency"]
            for n in dag.graph.nodes
        ) / dag.graph.number_of_nodes()
        return dag.node_attr(node, "estimated_latency") > avg * self.timeout_multiplier

    def schedule(self, dag: ToolCallDAG) -> List[List[str]]:
        deadlines = self._compute_deadlines(dag)
        completed: Set[str] = set()
        waves: List[List[str]] = []

        while len(completed) < dag.graph.number_of_nodes():
            # All nodes whose dependencies are satisfied
            ready = dag.ready_after(completed)
            if not ready:
                break

            # Sort ready nodes by deadline (EDF)
            ready_sorted = sorted(ready, key=lambda n: deadlines[n])

            # Separate timeout-flagged nodes (run alone to avoid blocking)
            isolated = [n for n in ready_sorted if self._is_timeout_candidate(dag, n)]
            normal   = [n for n in ready_sorted if not self._is_timeout_candidate(dag, n)]

            # Batch normal nodes up to max_parallel, then isolated nodes solo
            while normal:
                batch = normal[:self.max_parallel]
                normal = normal[self.max_parallel:]
                waves.append(batch)
                completed.update(batch)

            for iso in isolated:
                waves.append([iso])
                completed.add(iso)

        return waves


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def nx_topo_sort(dag: ToolCallDAG):
    import networkx as nx
    return nx.topological_sort(dag.graph)


# ── Public registry ───────────────────────────────────────────────────────────

ALL_SCHEDULERS = [
    FIFOScheduler(),
    HEFTScheduler(),
    DeadlineAwareScheduler(),
]
