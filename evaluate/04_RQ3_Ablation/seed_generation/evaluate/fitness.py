"""
Fitness score calculator for generated test programs.

Fitness(C) = D + U - R

  D = Depth of dataflow graph (max edges in any path)
  U = Number of unique library API calls
  R = Number of repeated API calls with the same inputs

Static analysis via AST to build variable dataflow graph and extract
API call information.
"""

import ast
import re
from typing import Dict, List, Set, Tuple


# Known library prefixes for API call detection
KNOWN_LIB_PREFIXES = (
    "flow.", "oneflow.", "paddle.", "torch.", "tf.", "tensorflow.",
)
KNOWN_LIB_MODULES = {"flow", "oneflow", "paddle", "torch", "tf", "tensorflow",
                     "np", "numpy"}


def compute_fitness(code: str, lib_prefix: str = "") -> dict:
    """
    Compute fitness score for a generated test program.

    Args:
        code: Python source code string.
        lib_prefix: Library import prefix (auto-detected if empty).

    Returns:
        {fitness, D, U, R, api_calls, repeated_calls, error}
    """
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return {"fitness": 0, "D": 0, "U": 0, "R": 0, "error": f"SyntaxError: {e}"}

    # Auto-detect library prefix if not specified
    if not lib_prefix:
        lib_prefix = _detect_lib_prefix(tree)

    # Build dataflow graph and track API calls
    analyzer = _DataflowAnalyzer(lib_prefix)
    analyzer.visit(tree)

    D = analyzer.graph_depth
    U = len(analyzer.unique_apis)
    R = analyzer.repeated_count
    fitness = D + U - R

    return {
        "fitness": max(0, fitness),
        "D": D,
        "U": U,
        "R": R,
        "api_calls": sorted(analyzer.unique_apis),
        "repeated_calls": analyzer.repeated_calls,
        "graph_edges": analyzer.edge_count,
        "error": None,
    }


def _detect_lib_prefix(tree: ast.AST) -> str:
    """Auto-detect which DL library is being used from import statements."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name.split(".")[0]
                if name in KNOWN_LIB_MODULES and name not in ("np", "numpy"):
                    return name
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                name = node.module.split(".")[0]
                if name in KNOWN_LIB_MODULES and name not in ("np", "numpy"):
                    return name
    return "unknown"


class _DataflowAnalyzer(ast.NodeVisitor):
    """
    AST visitor that builds a variable dataflow graph and tracks API calls.

    Edges represent data dependencies: if variable 'x' is used to compute
    variable 'y', there is an edge x→y.

    API calls are identified by known library prefixes.
    """

    def __init__(self, lib_prefix: str = ""):
        self.lib_prefix = lib_prefix
        # Dataflow graph: node_name -> set of predecessor nodes
        self.graph: Dict[str, Set[str]] = {}
        # Current variable being assigned (for tracking dependencies)
        self._assign_target: str | None = None
        # API calls: (api_path, normalized_args_signature)
        self.api_calls: List[Tuple[str, str]] = []
        # Variable name counter for unnamed nodes
        self._node_counter = 0

    def _new_node(self, prefix: str = "v") -> str:
        self._node_counter += 1
        return f"_{prefix}{self._node_counter}"

    def _add_edge(self, src: str, dst: str):
        if dst not in self.graph:
            self.graph[dst] = set()
        self.graph[dst].add(src)
        # Ensure src is in graph
        if src not in self.graph:
            self.graph[src] = set()

    def _is_lib_call(self, node: ast.Call) -> bool:
        """Check if a call is to any known DL library."""
        func = node.func
        if isinstance(func, ast.Attribute):
            parts = []
            curr = func
            while isinstance(curr, ast.Attribute):
                parts.append(curr.attr)
                curr = curr.value
            if isinstance(curr, ast.Name):
                parts.append(curr.id)
            full = ".".join(reversed(parts))
            return full.startswith(KNOWN_LIB_PREFIXES)
        elif isinstance(func, ast.Name):
            return func.id.startswith(("flow", "oneflow", "paddle", "torch", "tf", "tensorflow"))
        return False

    def _get_api_path(self, node: ast.Call) -> str:
        """Get the full dotted path of an API call."""
        func = node.func
        parts = []
        curr = func
        while isinstance(curr, ast.Attribute):
            parts.append(curr.attr)
            curr = curr.value
        if isinstance(curr, ast.Name):
            parts.append(curr.id)
        return ".".join(reversed(parts))

    def _args_signature(self, node: ast.Call) -> str:
        """Create a normalized signature from call arguments for dedup."""
        sig_parts = []
        for arg in node.args:
            if isinstance(arg, ast.Constant):
                sig_parts.append(f"const({arg.value})")
            elif isinstance(arg, ast.Name):
                sig_parts.append(f"var({arg.id})")
            elif isinstance(arg, ast.List):
                sig_parts.append(f"list({len(arg.elts)})")
            elif isinstance(arg, ast.Tuple):
                sig_parts.append(f"tuple({len(arg.elts)})")
            elif isinstance(arg, ast.Call):
                sig_parts.append(f"call({self._get_api_path(arg)})")
            else:
                sig_parts.append(type(arg).__name__)
        for kw in node.keywords:
            sig_parts.append(f"{kw.arg}=")
        return "|".join(sig_parts) if sig_parts else "noargs"

    def visit_Assign(self, node: ast.Assign):
        # Track what variables are used on the RHS
        rhs_vars = []
        rhs_visitor = _VarCollector()
        rhs_visitor.visit(node.value)
        rhs_vars = rhs_visitor.vars

        # Track API calls in value
        api_visitor = _ApiCallCollector(self.lib_prefix)
        api_visitor.visit(node.value)
        for call_node in api_visitor.calls:
            api_path = self._get_api_path(call_node)
            args_sig = self._args_signature(call_node)
            self.api_calls.append((api_path, args_sig))

        # Track assignments to LHS
        for target in node.targets:
            target_vars = []
            tv = _VarCollector()
            tv.visit(target)
            target_vars = tv.vars

            for tv_name in target_vars:
                for rv_name in rhs_vars:
                    self._add_edge(rv_name, tv_name)
                # If no RHS vars but has API calls, connect from API nodes
                if not rhs_vars and api_visitor.calls:
                    api_node = self._new_node("api")
                    self._add_edge(api_node, tv_name)

    def visit_Expr(self, node: ast.Expr):
        # Standalone API calls (e.g., flow.xxx())
        if isinstance(node.value, ast.Call) and self._is_lib_call(node.value):
            api_path = self._get_api_path(node.value)
            args_sig = self._args_signature(node.value)
            self.api_calls.append((api_path, args_sig))

            # Create a node for this call in the graph
            call_node = self._new_node("call")
            self.graph.setdefault(call_node, set())

            # Track any variables used as arguments
            av = _VarCollector()
            av.visit(node.value)
            for v in av.vars:
                self._add_edge(v, call_node)

        self.generic_visit(node)

    def visit_AugAssign(self, node: ast.AugAssign):
        rhs_vars = []
        rv = _VarCollector()
        rv.visit(node.value)
        rhs_vars = rv.vars

        tv = _VarCollector()
        tv.visit(node.target)
        for t_name in tv.vars:
            self._add_edge(t_name, t_name)  # self-loop for in-place
            for r_name in rhs_vars:
                self._add_edge(r_name, t_name)

        self.generic_visit(node)

    @property
    def graph_depth(self) -> int:
        """Compute max path length (edges) in the dataflow graph using topological longest path."""
        if not self.graph:
            return 0

        # Collect all nodes
        all_nodes = set(self.graph.keys())
        for preds in self.graph.values():
            all_nodes.update(preds)

        # Compute longest path using DP on DAG (handle cycles by ignoring them)
        # First find topological order
        indegree = {n: 0 for n in all_nodes}
        for n in all_nodes:
            for p in self.graph.get(n, set()):
                if p != n:  # skip self-loops for indegree
                    indegree[n] = indegree.get(n, 0) + 1

        # Kahn's algorithm
        queue = [n for n in all_nodes if indegree.get(n, 0) == 0]
        topo = []
        while queue:
            n = queue.pop(0)
            topo.append(n)
            for m in all_nodes:
                if n in self.graph.get(m, set()) and n != m:
                    indegree[m] -= 1
                    if indegree[m] == 0:
                        queue.append(m)

        # Longest path in DAG
        dist = {n: 0 for n in all_nodes}
        for n in topo:
            for m in all_nodes:
                if n in self.graph.get(m, set()):
                    dist[m] = max(dist[m], dist[n] + 1)

        return max(dist.values()) if dist else 0

    @property
    def edge_count(self) -> int:
        return sum(len(preds) for preds in self.graph.values())

    @property
    def unique_apis(self) -> Set[str]:
        """Set of unique API paths called."""
        return set(api for api, _ in self.api_calls)

    @property
    def repeated_count(self) -> int:
        """
        Count API calls that are repeated with the same inputs.
        An API call is 'repeated' if the same (api_path, args_signature) appears >1 time.
        """
        from collections import Counter
        counts = Counter(self.api_calls)
        # Each duplicate beyond the first counts as 1
        return sum(c - 1 for c in counts.values())

    @property
    def repeated_calls(self) -> List[str]:
        from collections import Counter
        counts = Counter(self.api_calls)
        return [f"{api}({sig})" for (api, sig), c in counts.items() if c > 1]


class _VarCollector(ast.NodeVisitor):
    """Collect variable names used in an AST subtree."""

    # Module/library names to exclude from dataflow tracking
    _MODULE_NAMES = KNOWN_LIB_MODULES | {"os", "sys", "json", "math", "random"}

    def __init__(self):
        self.vars: List[str] = []

    def visit_Name(self, node: ast.Name):
        # Capture both Load (usage) and Store (assignment target) contexts
        if node.id not in self._MODULE_NAMES:
            self.vars.append(node.id)

    def visit_Subscript(self, node: ast.Subscript):
        # x[0] — track 'x'
        if isinstance(node.value, ast.Name) and node.value.id not in self._MODULE_NAMES:
            self.vars.append(node.value.id)
        self.generic_visit(node)


class _ApiCallCollector(ast.NodeVisitor):
    """Collect API call nodes from an AST subtree."""

    def __init__(self, lib_prefix: str = ""):
        self.lib_prefix = lib_prefix
        self.calls: List[ast.Call] = []

    def visit_Call(self, node: ast.Call):
        func = node.func
        if isinstance(func, ast.Attribute):
            parts = []
            curr = func
            while isinstance(curr, ast.Attribute):
                parts.append(curr.attr)
                curr = curr.value
            if isinstance(curr, ast.Name):
                parts.append(curr.id)
            full = ".".join(reversed(parts))
            if full.startswith(KNOWN_LIB_PREFIXES):
                self.calls.append(node)
        elif isinstance(func, ast.Name):
            if func.id.startswith(("flow", "oneflow", "paddle", "torch", "tf", "tensorflow")):
                self.calls.append(node)
        self.generic_visit(node)
