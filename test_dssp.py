"""Tests of dssp.py. Run with: pytest"""

import random

import networkx as nx
import pytest

from dssp import DSSPGraph, edge_key, reconstruct, run_dssp, verify_all


def random_secrets(edges, l_max, q, rng):
    return {e: [rng.randrange(q) for _ in range(rng.randint(1, l_max))]
            for e in edges}


def number_of_shares(graph):
    return sum(len(step) for node in graph.shares.values() for step in node)


def random_tree(n, rng):
    return {edge_key(v, rng.randint(1, v - 1)) for v in range(2, n + 1)}


def add_random_edges(edges, n, k, rng):
    edges = set(edges)
    target = len(edges) + k
    while len(edges) < target:
        edges.add(edge_key(*rng.sample(range(1, n + 1), 2)))
    return edges


# --- Small graphs ----------------------------------------------------------

def test_example_of_the_paper():
    """Three squares, L = 19: the protocol distributes 10 + 7 + 4 shares."""
    lengths = {(1, 2): 1, (2, 3): 2, (1, 4): 1, (3, 4): 3, (3, 5): 2,
               (4, 6): 2, (5, 6): 3, (5, 7): 2, (6, 8): 2, (7, 8): 1}
    rng = random.Random(0)
    secrets = {e: [rng.randrange(7) for _ in range(l)]
               for e, l in lengths.items()}
    graph = run_dssp(lengths, secrets, 7)
    assert verify_all(graph, secrets, 7)
    assert [sum(len(node[h]) for node in graph.shares.values())
            for h in range(4)] == [0, 10, 7, 4]


@pytest.mark.parametrize("edges, shares", [
    ([(1, 2)], 1),                                             # single edge
    ([(1, k) for k in range(2, 8)], 6),                        # star
    ([(1, 2), (2, 3), (3, 4)], 4),                             # path
    ([(1, 2), (2, 3), (1, 3)], 3),                             # triangle
    ([(1, 2), (2, 3), (3, 4), (1, 4), (2, 5), (4, 6)], 6),     # square, leaves
    ([(1, 2), (2, 3), (1, 3), (3, 4), (4, 5), (3, 5)], 6),     # figure eight
    ([(1, 2), (3, 4), (4, 5), (3, 5)], 4),                     # disconnected
])
def test_small_graphs(edges, shares):
    secrets = {e: [(3 * e[0] + e[1]) % 11] for e in edges}
    graph = run_dssp(edges, secrets, 11)
    assert verify_all(graph, secrets, 11)
    assert number_of_shares(graph) == shares


@pytest.mark.parametrize("n", range(3, 9))
def test_complete_graphs(n):
    edges = [(i, j) for j in range(1, n + 1) for i in range(1, j)]
    secrets = {e: [(13 * e[0] + e[1]) % 17] for e in edges}
    graph = run_dssp(edges, secrets, 17)
    assert verify_all(graph, secrets, 17)
    assert number_of_shares(graph) == len(edges)


# --- Random graphs ---------------------------------------------------------

@pytest.mark.parametrize("extra_edges", [0, 1, 2, 90])
@pytest.mark.parametrize("seed", range(15))
def test_random_connected_graphs(seed, extra_edges):
    """Trees, graphs with one cycle, with two cycles, and dense graphs."""
    rng = random.Random(seed)
    edges = add_random_edges(random_tree(30, rng), 30, extra_edges, rng)
    secrets = random_secrets(sorted(edges), 5, 17, rng)
    assert verify_all(run_dssp(edges, secrets, 17), secrets, 17)


@pytest.mark.parametrize("seed", range(10))
def test_random_disconnected_graphs(seed):
    graph = nx.gnp_random_graph(100, 4 / 99, seed=seed)
    edges = sorted(graph.edges())
    secrets = random_secrets(edges, 3, 17, random.Random(seed))
    assert verify_all(run_dssp(edges, secrets, 17), secrets, 17)


def test_reconstruction_reads_only_two_nodes():
    rng = random.Random(1)
    edges = add_random_edges(random_tree(20, rng), 20, 15, rng)
    secrets = random_secrets(sorted(edges), 4, 257, rng)
    graph = run_dssp(edges, secrets, 257)
    for (i, j), secret in secrets.items():
        view = DSSPGraph()
        view.shares = {i: graph.shares[i], j: graph.shares[j]}
        view.cycle_info = graph.cycle_info
        view.parent = graph.parent
        view.closure = graph.closure
        assert [reconstruct(view, i, j, h, 257)
                for h in range(1, len(secret) + 1)] == secret


# --- Input ------------------------------------------------------------------

def test_edge_orientation_is_irrelevant():
    secrets = {(2, 1): [3, 5], (2, 3): [1], (3, 1): [4]}
    graph = run_dssp([(1, 2), (3, 2), (1, 3)], secrets, 7)
    assert verify_all(graph, secrets, 7)
    assert reconstruct(graph, 1, 2, 2, 7) == 5


@pytest.mark.parametrize("edges, secrets, q", [
    ([(1, 2)], {(1, 2): [1]}, 4),       # even modulus
    ([(1, 1)], {(1, 1): [1]}, 5),       # loop
    ([(1, 2), (2, 3)], {(1, 2): [1]}, 5),   # missing secret
    ([(1, 2)], {(1, 2): []}, 5),        # empty secret
])
def test_invalid_input(edges, secrets, q):
    with pytest.raises(ValueError):
        run_dssp(edges, secrets, q)
