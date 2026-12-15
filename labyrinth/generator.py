"""
Maze generator for the task "Which of two targets is reachable from the start?"

Per example:
  1. Perfect maze on an n x n grid (randomized depth-first search) -> a tree,
     every cell is reachable from every other cell on exactly one path.
  2. Cut one edge (open passage) -> two separate regions.
  3. Start in one region, target in the same region at BFS distance d,
     decoy in the other region, at the same position relative to the start.
  4. Export in the format of the superposition repo (edges, root, target, neg_target, neighbor_k).

Cell id = row * N_MAX + col with N_MAX = 8. Every cell keeps the same id across maze sizes
(vocabulary 0..63), so heatmaps can be drawn directly onto the grid.

Usage:  python generator.py --n 6 --anzahl 1000 --dmin 1 --dmax 3 --seed 0 --out data/maze_6_d1-3.json
        python generator.py --bild example.png          (draw one example)
"""
import argparse
import json
import random
from collections import deque

N_MAX = 8  # largest grid; determines the vocabulary (64 cell tokens). raster.set_id_width() may change it.


def cell_id(row, col):
    return row * N_MAX + col


def cell_position(cell):
    return divmod(cell, N_MAX)  # -> (row, col)


def grid_neighbors(cell, n):
    row, col = cell_position(cell)
    for d_row, d_col in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        if 0 <= row + d_row < n and 0 <= col + d_col < n:
            yield cell_id(row + d_row, col + d_col)


def perfect_maze(n, rng):
    """Randomized depth-first search ("recursive backtracker"): returns the open passages of a spanning tree."""
    start = cell_id(rng.randrange(n), rng.randrange(n))
    visited, stack, edges = {start}, [start], []

    while stack:
        current = stack[-1]
        unvisited = [m for m in grid_neighbors(current, n) if m not in visited]
        if not unvisited:
            stack.pop()  # dead end -> backtrack
            continue

        nxt = rng.choice(unvisited)
        edges.append((current, nxt))  # knock down the wall between current and nxt
        visited.add(nxt)
        stack.append(nxt)

    return edges  # n*n - 1 edges


def adjacency(edges):
    adj = {}
    for a, b in edges:
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    return adj


def bfs(adj, start):
    """Distance and predecessor of every reachable cell."""
    dist, parent = {start: 0}, {start: None}
    queue = deque([start])
    while queue:
        u = queue.popleft()
        for v in adj.get(u, []):
            if v not in dist:
                dist[v], parent[v] = dist[u] + 1, u
                queue.append(v)
    return dist, parent


def offset_pair(a, b):
    """Unordered pair (|d_row|, |d_col|) between two cells."""
    (row_a, col_a), (row_b, col_b) = cell_position(a), cell_position(b)
    return tuple(sorted((abs(row_a - row_b), abs(col_a - col_b))))


def make_example(n, d_min, d_max, rng, min_fraction=0.3, attempts=500, variable=False):
    """variable=True (v6 ponder): the smaller region has a random size t (uniform in 4..n*n/2, +-1), and the start lies
    in the small or the large region with probability 1/2 each -> reachable set of 4..60 cells (easy and hard mazes).
    Otherwise: both regions >= min_fraction of the grid, start uniform over all cells."""
    for _ in range(attempts):
        tree = perfect_maze(n, rng)
        small_size = rng.randint(4, n * n // 2) if variable else None

        # Cut an edge: only one that yields two similarly sized regions (or a smaller region of size ~small_size)
        rng.shuffle(tree)
        for i, cut in enumerate(tree):
            remaining = tree[:i] + tree[i + 1:]
            adj = adjacency(remaining)
            region_a, _ = bfs(adj, cut[0])
            smaller = min(len(region_a), n * n - len(region_a))
            if variable:
                fits = abs(smaller - small_size) <= 1
            else:
                fits = smaller >= min_fraction * n * n
            if fits:
                break
        else:
            continue

        all_cells = [cell_id(row, col) for row in range(n) for col in range(n)]
        for cell in all_cells:
            adj.setdefault(cell, [])

        if variable:
            in_region_a = rng.random() < 0.5
            root = rng.choice([c for c in all_cells if (c in region_a) == in_region_a])
        else:
            root = rng.choice(all_cells)

        dist, parent = bfs(adj, root)
        d = rng.randint(d_min, d_max)
        candidates = [c for c, dc in dist.items() if dc == d]
        if not candidates:
            continue
        target = rng.choice(candidates)

        # Decoy: other region, SAME position relative to the start as the target (same pair |d_row|, |d_col|).
        # Then Manhattan, Euclidean and Chebyshev distance are identical -> no geometric shortcut.
        # (v1 allowed Manhattan +-1; the model could often just pick the closer target: 89 % at d=1.)
        target_offset = offset_pair(root, target)
        decoys = [c for c in all_cells if c not in dist and offset_pair(root, c) == target_offset]
        if not decoys:
            continue
        neg_target = rng.choice(decoys)

        # Unique shortest path (it is a tree!) -> neighbor_k as in the superposition repo
        path, cell = [], target
        while cell is not None:
            path.append(cell)
            cell = parent[cell]
        path.reverse()

        layers = {}
        for cell, dc in dist.items():
            layers.setdefault(dc, []).append(cell)

        # Both directions, because passages are undirected
        edges = [[a, b] for a, b in remaining] + [[b, a] for a, b in remaining]
        rng.shuffle(edges)

        return {
            "n": n,
            "edges": edges,
            "root": root,
            "target": target,
            "neg_target": neg_target,
            "dist": d,
            "cut": list(cut),
            "neighbor_k": {str(k): [c] for k, c in enumerate(path)},                  # cells on the path
            "reachable_k": {str(k): sorted(v) for k, v in sorted(layers.items())},   # BFS frontier per distance
            "idx_to_symbol": [str(i) for i in range(N_MAX * N_MAX)],
        }

    raise RuntimeError(f"kein Beispiel gefunden für n={n}, d={d_min}-{d_max}")


def draw(example, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = example["n"]
    open_passages = {tuple(sorted(e)) for e in example["edges"]}
    fig, ax = plt.subplots(figsize=(5, 5))

    # Walls: between grid neighbours without an open passage
    for row in range(n):
        for col in range(n):
            cell = cell_id(row, col)
            if col + 1 < n and tuple(sorted((cell, cell_id(row, col + 1)))) not in open_passages:
                ax.plot([col + 1, col + 1], [row, row + 1], "k", lw=2)
            if row + 1 < n and tuple(sorted((cell, cell_id(row + 1, col)))) not in open_passages:
                ax.plot([col, col + 1], [row + 1, row + 1], "k", lw=2)
    ax.plot([0, n, n, 0, 0], [0, 0, n, n, 0], "k", lw=3)

    a, b = example["cut"]
    (row_a, col_a), (row_b, col_b) = cell_position(a), cell_position(b)
    ax.plot([col_a + .5, col_b + .5], [row_a + .5, row_b + .5], "r--", lw=2, label="geschnittene Kante")

    route = [example["neighbor_k"][str(k)][0] for k in range(len(example["neighbor_k"]))]
    ax.plot([cell_position(c)[1] + .5 for c in route], [cell_position(c)[0] + .5 for c in route],
            "g-", lw=3, alpha=.5, label="Weg")

    for name, cell, color in [("S", example["root"], "blue"), ("Z", example["target"], "green"),
                              ("X", example["neg_target"], "red")]:
        row, col = cell_position(cell)
        ax.text(col + .5, row + .5, name, ha="center", va="center", fontsize=16, color=color, weight="bold")

    ax.set_xlim(-.1, n + .1)
    ax.set_ylim(n + .1, -.1)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, 0), ncol=2)
    ax.set_title(f"{n}x{n}, Entfernung S→Z = {example['dist']}  (X nicht erreichbar)")
    fig.savefig(path, dpi=120, bbox_inches="tight")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=6)
    parser.add_argument("--anzahl", dest="count", type=int, default=1)
    parser.add_argument("--dmin", dest="d_min", type=int, default=1)
    parser.add_argument("--dmax", dest="d_max", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None)
    parser.add_argument("--bild", dest="image", default=None)
    args = parser.parse_args()
    assert args.n <= N_MAX

    rng = random.Random(args.seed)
    examples = [make_example(args.n, args.d_min, args.d_max, rng) for _ in range(args.count)]

    if args.out:
        json.dump(examples, open(args.out, "w"))
        print(f"{len(examples)} Beispiele -> {args.out}")
    if args.image:
        draw(examples[0], args.image)
        print(f"Bild -> {args.image}")
