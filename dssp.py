"""
Different Secret Sizes Protocol: a weakly-secure distributed secret sharing
protocol for graph-based access structures and secrets of different lengths.

Every node of the access graph is a storage node and every edge (i, j) is a
user, who owns the secret s_{i,j} and reads the data stored at nodes i and j.
A secret is a list of elements of Z_q, with q odd; different secrets can have
different lengths.

Main functions
--------------
run_dssp(edges, secrets, q)      runs the protocol and returns the graph with
                                 the shares stored at each node
reconstruct(graph, i, j, h, q)   recovers the h-th element of s_{i,j} from
                                 the shares of nodes i and j
verify_all(graph, secrets, q)    checks that every secret is reconstructed
"""

from collections import deque
from secrets import randbelow
from typing import Optional


# ---------------------------------------------------------------------------
# Access graph
# ---------------------------------------------------------------------------

def edge_key(i: int, j: int) -> tuple:
    """Canonical key (min, max) of the edge between i and j."""
    return (i, j) if i < j else (j, i)


class DSSPGraph:
    """
    Access graph, together with the secrets and the shares.

    nodes, edges, adj : the graph; edges are stored as (min, max) pairs
    secrets           : secrets[(i, j)] is the list of the elements of s_{i,j}
    shares            : shares[v][h] is the list of the shares received by
                        node v at step h = 0, ..., l_max. At steps h >= 1 it
                        contains more than one share if v received additional
                        shares in the cycle closure phase.

    The following dictionaries are public: they record how each edge was
    processed at each step, which is what a user needs for reconstruction.

    cycle_info        : cycle_info[(i, j, h)] = (cycle, k) if (i, j) is the
                        k-th edge of the cycle given to the Cycle Protocol
    parent            : parent[(j, h)] = i if j received its share from i, in
                        the frontier expansion or from the single-edge protocol
    closure           : closure[(i, j, h)] = (src, dst, t) if (i, j) was
                        processed by the cycle closure, and the additional
                        share is shares[dst][h][t]
    """

    def __init__(self):
        self.nodes: set = set()
        self.edges: set = set()
        self.adj: dict = {}
        self.secrets: dict = {}
        self.shares: dict = {}
        self.cycle_info: dict = {}
        self.parent: dict = {}
        self.closure: dict = {}

    def add_edge(self, i: int, j: int) -> None:
        for v in (i, j):
            if v not in self.nodes:
                self.nodes.add(v)
                self.adj[v] = set()
        self.edges.add(edge_key(i, j))
        self.adj[i].add(j)
        self.adj[j].add(i)

    def remove_edge(self, e: tuple) -> None:
        i, j = e
        self.edges.discard(e)
        self.adj[i].discard(j)
        self.adj[j].discard(i)

    def remove_isolated_nodes(self) -> None:
        for v in [v for v in self.nodes if not self.adj[v]]:
            self.nodes.discard(v)
            del self.adj[v]

    def degree(self, v: int) -> int:
        return len(self.adj[v])

    def element(self, i: int, j: int, h: int) -> int:
        """h-th element (h >= 1) of the secret s_{i,j}."""
        return self.secrets[edge_key(i, j)][h - 1]

    def subgraph(self, node_set: set) -> "DSSPGraph":
        """
        View of the subgraph induced by node_set. Secrets, shares and
        reconstruction data are shared with this graph, so that the shares
        assigned on the view are written directly here. The cost is linear
        in the size of the subgraph.
        """
        sub = DSSPGraph()
        sub.secrets = self.secrets
        sub.shares = self.shares
        sub.cycle_info = self.cycle_info
        sub.parent = self.parent
        sub.closure = self.closure

        sub.nodes = set(node_set)
        for v in node_set:
            sub.adj[v] = {u for u in self.adj[v] if u in node_set}
            sub.edges.update(edge_key(v, u) for u in sub.adj[v])
        return sub


# ---------------------------------------------------------------------------
# Graph traversals
# ---------------------------------------------------------------------------

def find_cycle(graph: DSSPGraph) -> Optional[list]:
    """
    Return the nodes of a simple cycle, in order, or None if the graph is
    acyclic (iterative depth-first search).
    """
    visited: set = set()
    for start in sorted(graph.nodes):
        if start in visited:
            continue
        parent = {start: None}
        stack = [(start, iter(sorted(graph.adj[start])))]
        while stack:
            v, neighbours = stack[-1]
            u = next(neighbours, None)
            if u is None:
                stack.pop()
            elif u == parent[v]:
                continue
            elif u in parent:
                # Back edge (v, u): the cycle is the tree path from u to v.
                cycle = [v]
                while cycle[-1] != u:
                    cycle.append(parent[cycle[-1]])
                cycle.reverse()
                return cycle
            else:
                parent[u] = v
                stack.append((u, iter(sorted(graph.adj[u]))))
        visited.update(parent)
    return None


def connected_components(graph: DSSPGraph) -> list:
    """Return the connected components, as subgraph views."""
    visited: set = set()
    components = []
    for start in sorted(graph.nodes):
        if start in visited:
            continue
        component = {start}
        stack = [start]
        while stack:
            for u in graph.adj[stack.pop()]:
                if u not in component:
                    component.add(u)
                    stack.append(u)
        visited |= component
        components.append(graph.subgraph(component))
    return components


# ---------------------------------------------------------------------------
# Cycle Protocol
# ---------------------------------------------------------------------------

def cycle_protocol(graph: DSSPGraph, cycle: list, h: int, q: int) -> None:
    """
    Cycle Protocol on the h-th elements of the secrets along the cycle.

    If x_0, ..., x_{m-1} are the elements on the edges of the cycle, node
    cycle[k] receives (x_0 + ... + x_{m-1}) + (x_k + ... + x_{m-1}) mod q.
    """
    m = len(cycle)
    x = [graph.element(cycle[k], cycle[(k + 1) % m], h) for k in range(m)]
    total = sum(x) % q
    suffix = 0
    for k in range(m - 1, -1, -1):
        suffix = (suffix + x[k]) % q
        graph.shares[cycle[k]][h] = [(total + suffix) % q]
        i, j = edge_key(cycle[k], cycle[(k + 1) % m])
        graph.cycle_info[(i, j, h)] = (cycle, k)


# ---------------------------------------------------------------------------
# Subgraph Share Distribution Protocol
# ---------------------------------------------------------------------------

def subgraph_share_distribution(component: DSSPGraph, h: int, q: int) -> None:
    """
    Distribute the h-th elements of the secrets on a connected component with
    at least one edge. The running time is O(|V_J| + |E_J|), up to the sorting
    of the adjacency lists, which makes the choices deterministic.
    """
    shares = component.shares

    # Phase 1: initialization (Cycle Protocol, or single-edge protocol if the
    # component is a tree). V_Z and E_Z are the nodes and edges processed.
    cycle = find_cycle(component)
    if cycle is not None:
        cycle_protocol(component, cycle, h, q)
        V_Z = set(cycle)
        E_Z = {edge_key(cycle[k - 1], cycle[k]) for k in range(len(cycle))}
    else:
        i, j = min(component.edges)
        r = randbelow(q)
        shares[i][h] = [r]
        shares[j][h] = [(r + component.element(i, j, h)) % q]
        component.parent[(j, h)] = i
        V_Z = {i, j}
        E_Z = {(i, j)}

    # Phase 2: frontier expansion. A breadth-first visit assigns one share to
    # each new node, and sets aside the edges with both endpoints in V_Z.
    residual = set()
    queue = deque(sorted(V_Z))
    while queue:
        i = queue.popleft()
        for j in sorted(component.adj[i]):
            e = edge_key(i, j)
            if e in E_Z:
                continue
            if j in V_Z:
                residual.add(e)
                continue
            shares[j][h] = [(shares[i][h][0] + component.element(i, j, h)) % q]
            component.parent[(j, h)] = i
            V_Z.add(j)
            E_Z.add(e)
            queue.append(j)

    # Phase 3: cycle closure. Each remaining edge requires one additional
    # share, assigned to its second endpoint.
    for i, j in sorted(residual):
        shares[j][h].append((shares[i][h][0] + component.element(i, j, h)) % q)
        component.closure[(i, j, h)] = (i, j, len(shares[j][h]) - 1)


# ---------------------------------------------------------------------------
# Different Secret Sizes Protocol
# ---------------------------------------------------------------------------

def run_dssp(edges, secrets: dict, q: int) -> DSSPGraph:
    """
    Run the Different Secret Sizes Protocol.

    edges   : iterable of pairs (i, j) with i != j
    secrets : secrets[(i, j)], or secrets[(j, i)], is the non-empty list of
              the elements of s_{i,j}, each in {0, ..., q-1}
    q       : odd integer >= 3 (2 must be invertible modulo q)

    Returns a graph whose attribute `shares` contains the shares of each node.
    """
    if q < 3 or q % 2 == 0:
        raise ValueError("q must be an odd integer >= 3")

    graph = DSSPGraph()
    for i, j in edges:
        if i == j:
            raise ValueError(f"({i}, {j}) is a loop")
        graph.add_edge(i, j)
    graph.secrets = {edge_key(i, j): list(s) for (i, j), s in secrets.items()}
    if set(graph.secrets) != graph.edges:
        raise ValueError("there must be exactly one secret for each edge")
    if not all(graph.secrets.values()):
        raise ValueError("secrets cannot be empty")
    if not graph.edges:
        return graph

    l_max = max(len(s) for s in graph.secrets.values())
    graph.shares = {v: [[] for _ in range(l_max + 1)] for v in graph.nodes}

    # Step 0: the secret of each edge incident to a leaf is stored at the
    # leaf (at the larger endpoint, if both endpoints are leaves).
    leaves = {v for v in graph.nodes if graph.degree(v) == 1}
    for e in [e for e in graph.edges if e[0] in leaves or e[1] in leaves]:
        leaf = e[1] if e[1] in leaves else e[0]
        graph.shares[leaf][0] = list(graph.secrets[e])
        graph.remove_edge(e)

    # Steps 1, ..., l_max: step h processes the h-th elements of the secrets
    # of length at least h, on each connected component separately.
    for h in range(1, l_max + 1):
        for e in [e for e in graph.edges if len(graph.secrets[e]) < h]:
            graph.remove_edge(e)
        graph.remove_isolated_nodes()
        for component in connected_components(graph):
            subgraph_share_distribution(component, h, q)

    return graph


# ---------------------------------------------------------------------------
# Reconstruction
# ---------------------------------------------------------------------------

def reconstruct(graph: DSSPGraph, i: int, j: int, h: int, q: int) -> int:
    """
    Recover the h-th element (h >= 1) of s_{i,j}, using only the shares of
    nodes i and j and the public reconstruction data.
    """
    i, j = edge_key(i, j)
    shares = graph.shares

    # Edge incident to a leaf: the leaf stores the whole secret.
    for v in (i, j):
        if shares[v][0]:
            return shares[v][0][h - 1]

    # Edge of the cycle given to the Cycle Protocol.
    if (i, j, h) in graph.cycle_info:
        cycle, k = graph.cycle_info[(i, j, h)]
        m = len(cycle)
        a = shares[cycle[k]][h][0]
        b = shares[cycle[(k + 1) % m]][h][0]
        if k < m - 1:
            return (a - b) % q
        return (2 * a - b) * pow(2, -1, q) % q

    # Edge processed by the cycle closure.
    if (i, j, h) in graph.closure:
        src, dst, t = graph.closure[(i, j, h)]
        return (shares[dst][h][t] - shares[src][h][0]) % q

    # Edge processed by the frontier expansion or by the single-edge protocol.
    src, dst = (i, j) if graph.parent.get((j, h)) == i else (j, i)
    if graph.parent.get((dst, h)) != src:
        raise ValueError(f"no element {h} for the secret of ({i}, {j})")
    return (shares[dst][h][0] - shares[src][h][0]) % q


def verify_all(graph: DSSPGraph, secrets: dict, q: int) -> bool:
    """Check that every reconstructed secret equals the original one."""
    return all(reconstruct(graph, i, j, h, q) == x
               for (i, j), s in secrets.items()
               for h, x in enumerate(s, start=1))
