"""
v6: maze as a GRID instead of an edge list, target = reachable set instead of 1 bit.

Input: one position per cell (n*n positions, row-major). Per cell:
  walls = 4 bits, which sides are open (bit 0 up, 1 right, 2 down, 3 left) -> 16 types
  plus, inside the model: cell embedding (2D position) + row + column embedding, start marker on the start cell.
Target: for every cell "reachable from the start yes/no" (cell_dist >= 0). Never a path or an intermediate step.
For comparison with v5 the target/decoy question is kept (target, decoy, target_dist from generator.make_example).

Data dict (all indices local: row * n + col):
  walls (N, n*n) int8, start (N,), cell_dist (N, n*n) int8 (BFS distance to S, -1 = unreachable),
  target, decoy, target_dist (N,)
The .npz caches keep their original (German) keys, see DISK_KEYS.
"""
import os
import random

import numpy as np

import generator
from generator import cell_position, make_example

DIRECTIONS = [(-1, 0), (0, 1), (1, 0), (0, -1)]   # (d_row, d_col) for bit 0..3: up, right, down, left

# Key in this code -> key in the .npz cache files (unchanged, so existing caches stay valid)
DISK_KEYS = {"walls": "wand", "cell_dist": "dist_feld", "start": "start",
             "target": "ziel", "decoy": "gegen", "target_dist": "dist"}


def to_disk(data):
    return {DISK_KEYS[k]: v for k, v in data.items()}


def from_disk(data):
    code_key = {disk: k for k, disk in DISK_KEYS.items()}
    return {code_key[k]: v for k, v in data.items()}


def set_id_width(n):
    """Cell ids in the generator are row * N_MAX + col. For n <= 8, N_MAX stays 8 (old data bit-identical);
    larger mazes (generalization test) need wider ids."""
    generator.N_MAX = 8 if n <= 8 else 16


def encode(example, n, frame=None, row_offset=0, col_offset=0):
    """frame = grid size. The n x n maze sits at offset (row_offset, col_offset) inside the frame x frame grid;
    cells outside have no open sides and are unreachable. frame = n: no frame."""
    frame = frame or n
    n_max = generator.N_MAX
    open_passages = {(min(a, c), max(a, c)) for a, c in example["edges"]}

    def local(cell):
        row, col = cell_position(cell)
        return (row + row_offset) * frame + (col + col_offset)

    walls = np.zeros(frame * frame, dtype=np.int8)
    for row in range(n):
        for col in range(n):
            cell, bits = row * n_max + col, 0
            for bit, (d_row, d_col) in enumerate(DIRECTIONS):
                row2, col2 = row + d_row, col + d_col
                if 0 <= row2 < n and 0 <= col2 < n:
                    neighbor = row2 * n_max + col2
                    if (min(cell, neighbor), max(cell, neighbor)) in open_passages:
                        bits |= 1 << bit
            walls[(row + row_offset) * frame + (col + col_offset)] = bits

    cell_dist = np.full(frame * frame, -1, dtype=np.int8 if frame <= 8 else np.int16)
    for k, cells in example["reachable_k"].items():
        for cell in cells:
            cell_dist[local(cell)] = int(k)

    return (walls, cell_dist, local(example["root"]), local(example["target"]),
            local(example["neg_target"]), example["dist"])


PARALLEL_FROM, BLOCK_SIZE = 200_000, 50_000


def _generate_block(args):
    return generate(*args)


def generate(n, count, d_min, d_max, seed, variable=False, frame=None):
    grid = frame or n
    set_id_width(n)

    if count > PARALLEL_FROM:
        # Block i gets seed * 1_000_003 + i -> reproducible, independent of the number of cores
        from multiprocessing import Pool
        blocks = [(n, min(BLOCK_SIZE, count - s), d_min, d_max, seed * 1_000_003 + i, variable, frame)
                  for i, s in enumerate(range(0, count, BLOCK_SIZE))]
        with Pool(min(10, os.cpu_count() or 1)) as pool:
            parts = pool.map(_generate_block, blocks)
        return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}

    rng = random.Random(seed)
    walls = np.zeros((count, grid * grid), dtype=np.int8)
    cell_dist = np.zeros((count, grid * grid), dtype=np.int8 if grid <= 8 else np.int16)
    start, target, decoy, target_dist = (np.zeros(count, dtype=np.int64) for _ in range(4))

    for i in range(count):
        example = make_example(n, d_min, d_max, rng, min_fraction=0.45, variable=variable)
        if grid > n:
            row_offset, col_offset = rng.randrange(grid - n + 1), rng.randrange(grid - n + 1)
        else:
            row_offset, col_offset = 0, 0
        walls[i], cell_dist[i], start[i], target[i], decoy[i], target_dist[i] = \
            encode(example, n, grid, row_offset, col_offset)

    return {"walls": walls, "cell_dist": cell_dist, "start": start,
            "target": target, "decoy": decoy, "target_dist": target_dist}


def distances_from(walls, n, source):
    """BFS distance of every cell to `source` through the open sides (wall bits); -1 = unreachable."""
    dist = np.full(n * n, -1, dtype=np.int64)
    dist[source] = 0
    frontier = [int(source)]
    while frontier:
        new_frontier = []
        for cell in frontier:
            row, col = divmod(cell, n)
            for bit, (d_row, d_col) in enumerate(DIRECTIONS):
                if walls[cell] >> bit & 1:
                    neighbor = (row + d_row) * n + (col + d_col)
                    if dist[neighbor] < 0:
                        dist[neighbor] = dist[cell] + 1
                        new_frontier.append(neighbor)
        frontier = new_frontier
    return dist


def load(n, count, d_min, d_max, seed, folder="data", variable=False, frame=None):
    """Loads from the cache or generates. variable=True: reachable set of 4..60 cells (see generator.make_example)."""
    os.makedirs(folder, exist_ok=True)
    suffix = ("_var" if variable else "") + (f"_r{frame}" if frame and frame != n else "")
    path = os.path.join(folder, f"maze{n}_v6_d{d_min}-{d_max}_N{count}_s{seed}{suffix}.npz")

    if os.path.exists(path):
        cached = np.load(path)
        return from_disk({k: cached[k] for k in cached.files})

    print(f"erzeuge {path} ...", flush=True)
    data = generate(n, count, d_min, d_max, seed, variable, frame)
    np.savez_compressed(path, **to_disk(data))
    return data


if __name__ == "__main__":
    # Self-test: recompute reachability from the wall bits
    from collections import deque

    n = 4
    data = generate(n, 300, 1, 6, 0)
    for i in range(300):
        walls, start = data["walls"][i], int(data["start"][i])

        seen, queue = {start: 0}, deque([start])
        while queue:
            u = queue.popleft()
            row, col = divmod(u, n)
            for bit, (d_row, d_col) in enumerate(DIRECTIONS):
                if walls[u] >> bit & 1:
                    v = (row + d_row) * n + col + d_col
                    if v not in seen:
                        seen[v] = seen[u] + 1
                        queue.append(v)

        reference = np.full(n * n, -1)
        for v, k in seen.items():
            reference[v] = k
        assert (reference == data["cell_dist"][i]).all(), i
        assert data["cell_dist"][i][data["target"][i]] == data["target_dist"][i]
        assert data["cell_dist"][i][data["decoy"][i]] == -1

    reachable_fraction = (data["cell_dist"] >= 0).mean()
    print(f"ok: 300/300 konsistent, Anteil erreichbarer Felder {reachable_fraction:.2f}")
