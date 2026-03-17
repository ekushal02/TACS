"""
tasks.py — Three task classes used in the benchmark.
Each task defines a list of ToolCall nodes and their dependency edges.
The DAG structure determines how much parallelism each scheduler can extract.
"""

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class ToolCall:
    """A single node in the execution DAG."""
    id: str                          # unique identifier within the task
    tool_name: str                   # maps to TOOL_SPECS in tools.py
    deps: List[str] = field(default_factory=list)   # ids of prerequisite calls
    args: dict = field(default_factory=dict)


@dataclass
class TaskDefinition:
    name: str
    description: str
    calls: List[ToolCall]
    gold_answer: str                 # used by accuracy evaluator


# ─────────────────────────────────────────────────────────────────────────────
# Task 1: Research task
# Structure: web_search → (read_page) → summarize → cite_sources
# Mostly linear chain — limited natural parallelism.
# Tests whether schedulers can find any speedup in a near-sequential graph.
# ─────────────────────────────────────────────────────────────────────────────

RESEARCH_TASK = TaskDefinition(
    name="research_task",
    description="Gather, read, summarise, and cite recent papers on LLM scheduling.",
    calls=[
        ToolCall(id="t1", tool_name="web_search",   deps=[]),
        ToolCall(id="t2", tool_name="read_page",    deps=["t1"]),
        ToolCall(id="t3", tool_name="summarize",    deps=["t2"]),
        ToolCall(id="t4", tool_name="cite_sources", deps=["t3"]),
    ],
    gold_answer=(
        "A structured summary with IEEE citations covering LLM scheduling, "
        "parallel tool execution, and latency benchmarks."
    ),
)


# ─────────────────────────────────────────────────────────────────────────────
# Task 2: Data analysis task
# Structure: fetch_data×3 (parallel fan-out) → merge → analyze → visualize
# Wide fan-in: best case for HEFT, demonstrates maximum parallel speedup.
# ─────────────────────────────────────────────────────────────────────────────

DATA_ANALYSIS_TASK = TaskDefinition(
    name="data_analysis_task",
    description="Fetch three data sources in parallel, merge, analyse, and visualise.",
    calls=[
        ToolCall(id="t1", tool_name="fetch_data",     deps=[],               args={"source": "api_1"}),
        ToolCall(id="t2", tool_name="fetch_data",     deps=[],               args={"source": "api_2"}),
        ToolCall(id="t3", tool_name="fetch_data",     deps=[],               args={"source": "api_3"}),
        ToolCall(id="t4", tool_name="merge_datasets", deps=["t1","t2","t3"]),
        ToolCall(id="t5", tool_name="analyze",        deps=["t4"]),
        ToolCall(id="t6", tool_name="visualize",      deps=["t5"]),
    ],
    gold_answer=(
        "A merged dataset analysis with statistical results and "
        "a visualisation comparing scheduling latency across conditions."
    ),
)


# ─────────────────────────────────────────────────────────────────────────────
# Task 3: Coding agent task
# Structure: read_file + search_docs (parallel) → write_code → run_tests → debug
# Mixed: partial parallelism at start, accuracy-critical at end.
# Tests Deadline-Aware on tasks where correctness matters more than speed.
# ─────────────────────────────────────────────────────────────────────────────

CODING_TASK = TaskDefinition(
    name="coding_task",
    description="Read source + docs in parallel, write code, run tests, debug failures.",
    calls=[
        ToolCall(id="t1", tool_name="read_file",    deps=[]),
        ToolCall(id="t2", tool_name="search_docs",  deps=[]),
        ToolCall(id="t3", tool_name="write_code",   deps=["t1","t2"]),
        ToolCall(id="t4", tool_name="run_tests",    deps=["t3"]),
        ToolCall(id="t5", tool_name="debug",        deps=["t4"]),
    ],
    gold_answer=(
        "A working Python implementation that passes all 14 tests "
        "with the root cause of any failure identified and fixed."
    ),
)


ALL_TASKS = [RESEARCH_TASK, DATA_ANALYSIS_TASK, CODING_TASK]
