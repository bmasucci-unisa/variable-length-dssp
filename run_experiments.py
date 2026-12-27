"""
Experiments of the paper "Storage-Efficient Distributed Secret Sharing with
Variable-Length Secrets".

Usage:
    python run_experiments.py                    all the experiments
    python run_experiments.py --quick            short run on smaller graphs
    python run_experiments.py --output-dir DIR   default: results

The tables are written as CSV files, the figures as PNG or PDF files; the
README lists the table or figure of the paper to which each file corresponds.
Each instance (graph and secrets) is generated from a fixed seed.
"""

import argparse
import csv
import random
import time
from collections import Counter
from itertools import combinations
from pathlib import Path
from statistics import fmean, pstdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx

from dssp import edge_key, run_dssp, verify_all

Q = 257              # modulus of the secrets
SEED_BASE = 1000     # seed of the first repetition


# ---------------------------------------------------------------------------
# Graph families
# ---------------------------------------------------------------------------

def connect(graph: nx.Graph, seed: int) -> nx.Graph:
    """
    Relabel the nodes as 1, ..., n and, if the graph is not connected, join
    its connected components by a path through a random node of each.
    """
    graph = nx.relabel_nodes(
        graph, {v: k for k, v in enumerate(sorted(graph), start=1)})
    if not nx.is_connected(graph):
        rng = random.Random(seed)
        path = [rng.choice(sorted(c)) for c in nx.connected_components(graph)]
        rng.shuffle(path)
        nx.add_path(graph, path)
    return graph


def erdos_renyi(n: int, seed: int, degree: float = 4) -> nx.Graph:
    """G(n, p) with p = degree / (n-1)."""
    return connect(nx.gnp_random_graph(n, degree / (n - 1), seed=seed), seed)


def barabasi_albert(n: int, seed: int) -> nx.Graph:
    """Each new node is connected to two existing nodes; |E| = 2n - 4."""
    return connect(nx.barabasi_albert_graph(n, 2, seed=seed), seed)


def watts_strogatz(n: int, seed: int) -> nx.Graph:
    """Ring with four neighbors per node, rewiring probability 0.1."""
    return connect(nx.watts_strogatz_graph(n, 4, 0.1, seed=seed), seed)


def grid_size(n: int) -> tuple:
    rows = round(n ** 0.5)
    return rows, (n + rows - 1) // rows


def grid(n: int, seed: int) -> nx.Graph:
    """Grid from which the last nodes of the last row are removed."""
    graph = nx.grid_2d_graph(*grid_size(n))
    graph.remove_nodes_from(sorted(graph)[n:])
    return connect(graph, seed)


FAMILIES = {
    "erdos": ("Erdős–Rényi", erdos_renyi),
    "barabasi": ("Barabási–Albert", barabasi_albert),
    "watts": ("Watts–Strogatz", watts_strogatz),
    "grid": ("Grid", grid),
}


# ---------------------------------------------------------------------------
# Instances
# ---------------------------------------------------------------------------

def random_secrets(edges: list, l_max: int, rng: random.Random) -> dict:
    """Secrets with length uniform in {1, ..., l_max} and uniform elements."""
    return {e: [rng.randrange(Q) for _ in range(rng.randint(1, l_max))]
            for e in edges}


def instances(generator, n: int, l_max: int, reps: int, offset: int):
    """Yield the pairs (edges, secrets) of the repetitions."""
    for rep in range(reps):
        seed = SEED_BASE + 17 * rep + offset
        edges = sorted(edge_key(i, j) for i, j in generator(n, seed).edges())
        yield edges, random_secrets(edges, l_max, random.Random(seed))


def run_and_verify(edges: list, secrets: dict) -> tuple:
    """Run the protocol; return the graph with the shares and the time."""
    start = time.perf_counter()
    graph = run_dssp(edges, secrets, Q)
    elapsed = time.perf_counter() - start
    if not verify_all(graph, secrets, Q):
        raise RuntimeError("reconstruction failed")
    return graph, elapsed


# ---------------------------------------------------------------------------
# Quantities defined in the paper
# ---------------------------------------------------------------------------

def total_length(secrets: dict) -> int:
    """L, the sum of the lengths of the secrets."""
    return sum(len(s) for s in secrets.values())


def storage_overhead(graph, secrets: dict) -> float:
    """SO: number of elements of Z_q stored at the nodes, divided by L."""
    stored = sum(len(step) for node in graph.shares.values() for step in node)
    return stored / total_length(secrets)


def heterogeneity_ratio(secrets: dict) -> float:
    """(largest secret length) * |E| / L."""
    longest = max(len(s) for s in secrets.values())
    return longest * len(secrets) / total_length(secrets)


def padding_overhead(secrets: dict) -> float:
    """
    Storage overhead of the padding-based baseline on a connected graph, in
    closed form: with l the largest secret length, l*|E|/L if the graph has a
    cycle, l*(|E|+1)/L if it is a tree of diameter at least 3, 1 otherwise.
    """
    graph = nx.Graph(list(secrets))
    if not nx.is_tree(graph):
        return heterogeneity_ratio(secrets)
    if nx.diameter(graph) <= 2:
        return 1.0
    return heterogeneity_ratio(secrets) * (len(secrets) + 1) / len(secrets)


def tree_and_closure_numbers(secrets: dict) -> tuple:
    """
    number_tree(G) and number_closure(G), computed from their definitions:
    over all steps h and all connected components J of G'_h, the number of
    components that are trees, and the sum of mu(J) - 1 over the others.
    """
    reduced = nx.Graph(list(secrets))
    reduced.remove_nodes_from([v for v, d in list(reduced.degree()) if d == 1])
    lengths = {e: len(secrets[edge_key(*e)]) for e in reduced.edges()}
    trees = closures = 0
    for h in range(1, max(lengths.values(), default=0) + 1):
        step = nx.Graph([e for e, length in lengths.items() if length >= h])
        for nodes in nx.connected_components(step):
            component = step.subgraph(nodes)
            mu = component.number_of_edges() - len(nodes) + 1
            if mu == 0:
                trees += 1
            else:
                closures += mu - 1
    return trees, closures


def lower_bound_B(secrets: dict) -> int:
    """
    B(G), the sum over the nodes i of the largest length of a secret on an
    edge (i, j) with deg(j) > 1 (0 if there is no such edge).
    """
    graph = nx.Graph(list(secrets))
    return sum(max((len(secrets[edge_key(i, j)]) for j in graph[i]
                    if graph.degree(j) > 1), default=0)
               for i in graph)


def short_cycles(edges: list) -> tuple:
    """Number of cycles of length three and of length four."""
    graph = nx.Graph(edges)
    triangles = sum(nx.triangles(graph).values()) // 3
    # A pair of nodes with c common neighbors is a diagonal of c(c-1)/2
    # cycles of length four, and each such cycle has two diagonals.
    common = Counter(pair for v in graph
                     for pair in combinations(sorted(graph[v]), 2))
    squares = sum(c * (c - 1) // 2 for c in common.values()) // 2
    return triangles, squares


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def write_table(path: Path, header: list, rows: list) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    print(f"\n{path.name}")
    for row in [header] + rows:
        print("  " + "  ".join(str(x) for x in row))


def save_figure(fig, path: Path, **options) -> None:
    fig.savefig(path, **options)
    plt.close(fig)
    print(f"\n{path.name}")


# ---------------------------------------------------------------------------
# Processing time
# ---------------------------------------------------------------------------

def time_by_nodes(out: Path, reps: int, quick: bool) -> None:
    sizes = [100, 500, 1000] if quick else [100, 250, 500, 1000, 2000, 3000,
                                            4000, 5000]
    l_max = 5
    rows = []
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for key, (_, generator) in FAMILIES.items():
        means = []
        for n in sizes:
            runs = [(len(edges), run_and_verify(edges, secrets)[1])
                    for edges, secrets in instances(generator, n, l_max, reps, n)]
            n_edges, times = zip(*runs)
            means.append(fmean(times))
            rows.append([key, n, f"{fmean(n_edges):.1f}",
                         f"{fmean(times):.5f}", f"{pstdev(times):.5f}"])
        ax.plot(sizes, means, marker="o", label=key)
    write_table(out / "time_by_nodes.csv",
                ["family", "nodes", "mean_edges", "mean_time_s", "std_time_s"],
                rows)
    ax.set_xlabel("Number of nodes |V|")
    ax.set_ylabel("Mean encoding time (s)")
    ax.set_title(f"Different Secret Sizes Protocol — l_max={l_max}, reps={reps}")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    save_figure(fig, out / "fig_time_nodes.png", dpi=150)


def time_by_length(out: Path, reps: int, quick: bool) -> None:
    lengths = [1, 5, 10] if quick else [1, 2, 5, 10, 20, 30, 50]
    n = 500
    rows = []
    for key, (_, generator) in FAMILIES.items():
        for l_max in lengths:
            times = [run_and_verify(edges, secrets)[1] for edges, secrets
                     in instances(generator, n, l_max, reps, l_max)]
            rows.append([key, l_max, n, f"{fmean(times):.5f}",
                         f"{pstdev(times):.5f}"])
    write_table(out / "time_by_length.csv",
                ["family", "l_max", "nodes", "mean_time_s", "std_time_s"], rows)


# ---------------------------------------------------------------------------
# Storage overhead and comparison with the padding-based baseline
# ---------------------------------------------------------------------------

def overhead_by_family(out: Path, reps: int, quick: bool) -> None:
    sizes = [100, 500] if quick else [100, 500, 1000, 2000]
    l_max = 10
    rows, last = [], {}
    for key, (_, generator) in FAMILIES.items():
        for n in sizes:
            so, pad = [], []
            for edges, secrets in instances(generator, n, l_max, reps, n):
                graph, _ = run_and_verify(edges, secrets)
                so.append(storage_overhead(graph, secrets))
                pad.append(padding_overhead(secrets))
            ratio = fmean(p / s for p, s in zip(pad, so))
            rows.append([key, n, f"{fmean(so):.4f}", f"{pstdev(so):.4f}",
                         f"{fmean(pad):.4f}", f"{pstdev(pad):.4f}",
                         f"{ratio:.4f}"])
            last[key] = (fmean(so), fmean(pad))
    write_table(out / "overhead_by_family.csv",
                ["family", "nodes", "mean_SO", "std_SO", "mean_SO_padding",
                 "std_SO_padding", "mean_ratio_padding"], rows)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    xs = range(len(last))
    width = 0.35
    ax.bar([x - width / 2 for x in xs], [so for so, _ in last.values()], width,
           label="Different Secret Sizes Protocol")
    ax.bar([x + width / 2 for x in xs], [pad for _, pad in last.values()],
           width, label="Padding-based baseline")
    ax.axhline(1.0, color="grey", linestyle="--", linewidth=0.8)
    ax.set_xticks(xs, list(last))
    ax.set_ylabel("Storage overhead SO")
    ax.set_title(f"SO comparison at |V|={sizes[-1]}, l_max={l_max}, reps={reps}")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    save_figure(fig, out / "fig_so_topology.png", dpi=150)


def overhead_by_heterogeneity(out: Path, reps: int, quick: bool) -> None:
    lengths = [1, 5, 10] if quick else [1, 2, 5, 10, 20, 30, 50]
    n = 500
    rows, points = [], []
    for l_max in lengths:
        ratio, so, pad = [], [], []
        for edges, secrets in instances(erdos_renyi, n, l_max, reps, l_max):
            graph, _ = run_and_verify(edges, secrets)
            ratio.append(heterogeneity_ratio(secrets))
            so.append(storage_overhead(graph, secrets))
            pad.append(padding_overhead(secrets))
        point = (fmean(ratio), fmean(so), fmean(pad))
        points.append(point)
        rows.append([l_max, n] + [f"{x:.4f}" for x in point])
    write_table(out / "overhead_by_heterogeneity.csv",
                ["l_max", "nodes", "heterogeneity_ratio", "mean_SO",
                 "mean_SO_padding"], rows)

    xs, so, pad = zip(*points)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(xs, so, marker="o", label="Different Secret Sizes Protocol")
    ax.plot(xs, pad, marker="s", label="Padding-based baseline")
    ax.axhline(1.0, color="grey", linestyle="--", linewidth=0.8)
    ax.set_xlabel(r"Heterogeneity ratio  $\hat{\ell}\cdot|E|/L$")
    ax.set_ylabel("Storage overhead SO")
    ax.set_title(f"SO vs heterogeneity, erdos graph |V|={n}, reps={reps}")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    save_figure(fig, out / "fig_padding_gap.png", dpi=150)


# ---------------------------------------------------------------------------
# Effect of topology and density
# ---------------------------------------------------------------------------

def check_identities(so: float, trees: int, closures: int, B: int, L: int):
    """SO = 1 + number_tree(G)/L and B(G) + number_closure(G) = L + number_tree(G)."""
    if abs(so - (1 + trees / L)) > 1e-9 or B + closures != L + trees:
        raise RuntimeError("the measured overhead does not match the analysis")


def topology(out: Path, reps: int, quick: bool) -> None:
    sizes = [100, 500] if quick else [100, 250, 500, 1000, 2000]
    l_max = 10
    rows = []
    for key, (_, generator) in FAMILIES.items():
        for n in sizes:
            data = []
            for edges, secrets in instances(generator, n, l_max, reps, n):
                L = total_length(secrets)
                trees, closures = tree_and_closure_numbers(secrets)
                B = lower_bound_B(secrets)
                graph, _ = run_and_verify(edges, secrets)
                check_identities(storage_overhead(graph, secrets), trees,
                                 closures, B, L)
                data.append((len(edges), *short_cycles(edges), trees / L,
                             closures / L, B / L, closures / trees))
            means = [fmean(column) for column in zip(*data)]
            rows.append([key, n] + [f"{x:.1f}" for x in means[:3]]
                        + [f"{x:.4f}" for x in means[3:6]]
                        + [f"{means[6]:.1f}"])
    write_table(out / "topology.csv",
                ["family", "nodes", "mean_edges", "mean_triangles",
                 "mean_four_cycles", "mean_number_tree/L",
                 "mean_number_closure/L", "mean_B/L",
                 "mean_number_closure/number_tree"], rows)


def density(out: Path, reps: int, quick: bool) -> None:
    n = 500 if quick else 2000
    l_max = 10
    rows, points = [], []
    for degree in [2.05, 2.2, 2.5, 3, 4, 6, 10, 20]:
        def generator(n, seed):
            return erdos_renyi(n, seed, degree)

        data = []
        for edges, secrets in instances(generator, n, l_max, reps,
                                        round(100 * degree)):
            L = total_length(secrets)
            trees, closures = tree_and_closure_numbers(secrets)
            B = lower_bound_B(secrets)
            graph, _ = run_and_verify(edges, secrets)
            so = storage_overhead(graph, secrets)
            check_identities(so, trees, closures, B, L)
            bound = max(1.0, B / L)
            data.append((2 * len(edges) / n, so, bound, so - bound,
                         trees / L, closures / L))
        means = [fmean(column) for column in zip(*data)]
        gaps = [row[3] for row in data]
        points.append(means[:3])
        rows.append([degree, n, f"{means[0]:.3f}"]
                    + [f"{x:.4f}" for x in (*means[1:4], pstdev(gaps),
                                            max(gaps), *means[4:])])
    write_table(out / "density.csv",
                ["degree", "nodes", "mean_measured_degree", "mean_SO",
                 "mean_lower_bound", "mean_gap", "std_gap", "max_gap",
                 "mean_number_tree/L", "mean_number_closure/L"], rows)

    xs, so, bounds = zip(*points)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(xs, so, marker="o", color="#1f4e79", label="SO of the protocol")
    ax.plot(xs, bounds, marker="s", linestyle="--", color="#7f7f7f",
            label=r"lower bound $\max\{1, B(G)/L\}$")
    ax.set_xscale("log")
    ax.set_xticks([2, 3, 4, 6, 10, 20])
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.minorticks_off()
    ax.set_xlabel("Average degree 2|E|/|V|")
    ax.set_ylabel("Storage overhead")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    save_figure(fig, out / "fig_density.png", dpi=150)


def family_examples(out: Path) -> None:
    """One instance of each family with 36 nodes; node size grows with degree."""
    n = 36
    fig, axes = plt.subplots(2, 2, figsize=(3.5, 3.6))
    for ax, (key, (name, generator)) in zip(axes.flat, FAMILIES.items()):
        graph = generator(n, SEED_BASE + n)
        if key == "watts":
            pos = nx.circular_layout(sorted(graph))
        elif key == "grid":
            _, cols = grid_size(n)
            pos = {v: ((v - 1) % cols, -((v - 1) // cols)) for v in graph}
        else:
            pos = nx.kamada_kawai_layout(graph)
        nx.draw_networkx_edges(graph, pos, ax=ax, edge_color="#9a9a9a",
                               width=0.6)
        nx.draw_networkx_nodes(graph, pos, ax=ax, node_color="#1f4e79",
                               node_size=[6 + 3 * graph.degree(v) for v in graph],
                               linewidths=0)
        ax.set_title(f"{name} ($|E|={graph.number_of_edges()}$)",
                     fontsize=7.5, pad=2)
        ax.set_axis_off()
        ax.margins(0.08)
    fig.tight_layout(pad=0.3, h_pad=0.6, w_pad=0.4)
    save_figure(fig, out / "fig_topologies.pdf")


# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Experiments of the paper.")
    parser.add_argument("--quick", action="store_true",
                        help="3 repetitions on smaller graphs")
    parser.add_argument("--reps", type=int, default=None,
                        help="repetitions (default: 10, or 3 with --quick)")
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    reps = args.reps or (3 if args.quick else 10)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    family_examples(args.output_dir)
    for experiment in (time_by_nodes, time_by_length, overhead_by_family,
                       overhead_by_heterogeneity, topology, density):
        experiment(args.output_dir, reps, args.quick)


if __name__ == "__main__":
    main()
