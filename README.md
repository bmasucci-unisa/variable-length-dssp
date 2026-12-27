# Storage-Efficient Distributed Secret Sharing with Variable-Length Secrets

Python implementation of the *Different Secret Sizes Protocol*, a
weakly-secure distributed secret sharing protocol for graph-based access
structures and secrets of different lengths, described in

> A. De Santis and B. Masucci, "Storage-Efficient Distributed Secret Sharing
> with Variable-Length Secrets", manuscript, 2026.

A preliminary version of the protocol was presented in

> A. De Santis and B. Masucci, "New Results on Distributed Secret Sharing
> Protocols", Data and Applications Security and Privacy XXXVII (DBSec 2023),
> pp. 51–68.

## Contents

| File | Description |
|---|---|
| `dssp.py` | the protocol, the reconstruction and a routine that verifies all the secrets |
| `test_dssp.py` | test suite |
| `run_experiments.py` | experiments of the paper |
| `paper_results/` | numerical results reported in the paper |

`dssp.py` uses only the Python standard library. The tests and the experiments
also require the packages listed in `requirements.txt`:

```
pip install -r requirements.txt
```

The code has been tested with Python 3.11, 3.13 and 3.14.

## Usage

Nodes of the graph are storage nodes, edges are users. User (i, j) reads the
shares stored at nodes i and j. Secrets are lists of elements of Z_q, with q odd.

```python
from dssp import run_dssp, reconstruct, verify_all

q = 257
secrets = {(1, 2): [5], (2, 3): [17, 42], (1, 3): [8, 0, 99]}

graph = run_dssp(secrets.keys(), secrets, q)

print(graph.shares[1])                    # shares of node 1, step by step
print(reconstruct(graph, 2, 3, 2, q))     # second element of s_{2,3}: 42
print(verify_all(graph, secrets, q))      # True
```

## Tests

```
pytest
```

## Experiments

```
python run_experiments.py            # all the experiments
python run_experiments.py --quick    # short run on smaller graphs
```

The output is written in `results/`:

| Output | Paper |
|---|---|
| `fig_topologies.pdf` | Figure 8 |
| `time_by_nodes.csv`, `fig_time_nodes.png` | Table 1, Figure 9 |
| `time_by_length.csv` | Table 2 |
| `overhead_by_family.csv`, `fig_so_topology.png` | Table 3, Figure 10 |
| `overhead_by_heterogeneity.csv`, `fig_padding_gap.png` | Table 4, Figure 11 |
| `topology.csv` | Section 5.6 |
| `density.csv`, `fig_density.png` | Figure 12, Section 5.6 |

Graphs and secrets are generated from fixed seeds, so that the storage
results can be reproduced exactly. Execution times depend on the machine: those
in `paper_results/` were measured, before a final clean-up of the code, on a
MacBook Pro with an Apple M5 chip, 24 GB of RAM, macOS Tahoe 26.4 and
Python 3.14.0.

## Notes

This is a research prototype, written to verify and evaluate the protocol. It
has not been audited and is not meant for production use.

## Credits

The original implementation was written by Francesco Maria Puca as part of his
Master's Thesis in Computer Science at the University of Salerno, under the
supervision of Barbara Masucci. Andrea Bruno contributed to the implementation
and to the experiments.
