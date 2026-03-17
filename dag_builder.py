"""
dag_builder.py — Constructs a NetworkX DiGraph from a TaskDefinition.
Validates the graph (no cycles, all deps exist), attaches tool metadata
as node attributes, and exposes helpers used by the schedulers.
"""

from typing import Dict, List, Tuple
import networkx as nx

from tasks import TaskDefinition, ToolCall
from tools import TOOL_SPECS


class ToolCallDAG:
    """
    Wraps a NetworkX DiGraph with task-specific helpers.

    Node attributes (keyed by call.id):
        tool_name          : str
        estimated_latency  : float   (from TOOL_SPECS)
        priority           : int     (from TOOL_SPECS)
        token_cost         : int     (from TOOL_SPECS)
        args               : dict

    Edges go FROM dependency TO dependent  (t1 → t2 means t2 needs t1 first).
    """

    def __init__(self, task: TaskDefinition):
        self.task = task
        self.graph: nx.DiGraph = nx.DiGraph()
        self._build(task.calls)

    def _build(self, calls: List[ToolCall]) -> None:
        call_ids = {c.id for c in calls}

        for call in calls:
            spec = TOOL_SPECS.get(call.tool_name)
            if spec is None:
                raise ValueError(f"Unknown tool '{call.tool_name}' in task '{self.task.name}'")

            self.graph.add_node(
                call.id,
                tool_name=call.tool_name,
                estimated_latency=spec.estimated_latency_s,
                priority=spec.priority,
                token_cost=spec.token_cost,
                args=call.args,
            )

        for call in calls:
            for dep_id in call.deps:
                if dep_id not in call_ids:
                    raise ValueError(
                        f"Call '{call.id}' depends on '{dep_id}' which does not exist."
                    )
                self.graph.add_edge(dep_id, call.id)

        if not nx.is_directed_acyclic_graph(self.graph):
            raise ValueError(f"Task '{self.task.name}' contains a dependency cycle.")

    # ── Topology helpers ──────────────────────────────────────────────────────

    def topological_order(self) -> List[str]:
        """Kahn's algorithm order — guaranteed safe sequential execution order."""
        return list(nx.topological_sort(self.graph))

    def sources(self) -> List[str]:
        """Nodes with no incoming edges — can start immediately."""
        return [n for n, d in self.graph.in_degree() if d == 0]

    def ready_after(self, completed: set) -> List[str]:
        """
        Returns all nodes whose dependencies are fully satisfied by `completed`
        and which have not yet been completed themselves.
        """
        ready = []
        for node in self.graph.nodes:
            if node in completed:
                continue
            preds = set(self.graph.predecessors(node))
            if preds.issubset(completed):
                ready.append(node)
        return ready

    def successors(self, node_id: str) -> List[str]:
        return list(self.graph.successors(node_id))

    def predecessors(self, node_id: str) -> List[str]:
        return list(self.graph.predecessors(node_id))

    def node_attr(self, node_id: str, attr: str):
        return self.graph.nodes[node_id][attr]

    # ── HEFT rank computation ──────────────────────────────────────────────────

    def compute_upward_ranks(self) -> Dict[str, float]:
        """
        Upward rank as defined in HEFT (Topcuoglu et al. 2002):
            rank_u(n) = w(n) + max_{s in successors(n)} [ c(n,s) + rank_u(s) ]
        where w(n) = estimated_latency and c(n,s) = 0 (homogeneous environment).
        For exit nodes: rank_u(n) = w(n).

        Computed via reverse topological traversal.
        """
        ranks: Dict[str, float] = {}
        for node in reversed(list(nx.topological_sort(self.graph))):
            w = self.graph.nodes[node]["estimated_latency"]
            succs = list(self.graph.successors(node))
            if not succs:
                ranks[node] = w
            else:
                ranks[node] = w + max(ranks[s] for s in succs)
        return ranks

    # ── Critical path ─────────────────────────────────────────────────────────

    def critical_path_length(self) -> float:
        """
        Sum of estimated latencies along the longest path.
        Lower bound on makespan for any scheduler.
        """
        return max(
            sum(self.graph.nodes[n]["estimated_latency"] for n in path)
            for path in nx.all_simple_paths(
                self.graph,
                source=next(iter(self.sources())),
                target=[n for n, d in self.graph.out_degree() if d == 0][0]
            )
        ) if self.sources() else 0.0

    def summary(self) -> str:
        nodes = self.graph.number_of_nodes()
        edges = self.graph.number_of_edges()
        total_est = sum(
            self.graph.nodes[n]["estimated_latency"] for n in self.graph.nodes
        )
        return (
            f"DAG '{self.task.name}': {nodes} nodes, {edges} edges, "
            f"sequential est={total_est:.1f}s"
        )
