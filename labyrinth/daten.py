"""
Mazes -> token sequences (as NumPy arrays, cached on disk). Used by the edge-list versions v2-v5.

Input sequence (prefix), all examples of one size n have the same length:
  v2-v4:  <bos> a b | c d | ... | y z [Q] target1 target2 [R] start   (3 tokens per edge, both directions)
  v5:     <bos> {a,b} {c,d} ... {y,z} [Q] target1 target2 [R] start   (1 position per edge, every edge once)
The model then appends C thoughts and the token [A] and has to predict the reachable target.

Versions:
  v2: decoy at exactly the same position relative to the start as the target
  v3: + both regions almost the same size (smaller one >= 45 %)
  v4: + RANDOM NAMES: every maze gets its own random mapping cell -> symbol (0..63),
        like the made-up words in ProsQA. The tokens no longer reveal the position in the grid;
        the only source of information are the edges. (v3 still had a geometry leak of ~60 %.)
        The mapping is stored as `perm` (perm[cell] = symbol), for heatmaps.
  v5: + EDGE = ONE POSITION: ids has shape (count, L, 2). Column 0 is the token, column 1 is the second cell
        for edge positions, otherwise -1. The model embeds an edge as E[a] + E[b] + E[[K]]
        (modell.embed). One position then says which two cells are connected; looking up a neighbour is a
        single attention step instead of an induction-head circuit over neighbouring positions.
        Sequence length: 4x4 20 instead of 89 positions, 6x6 40 instead of 209.
"""
import json
import os
import random

import numpy as np

from generator import N_MAX, make_example

TOK = {"|": 64, "[Q]": 65, "[R]": 66, "[A]": 67, "<bos>": 68, "<pause>": 69, "[K]": 70}
VOCAB = 72
VERSION = 5


def prefix_length(n, version=VERSION):
    n_edges = n * n - 2                       # the tree has n²-1 edges, one of them is cut
    if version >= 5:
        return 1 + n_edges + 5
    return 1 + 3 * (2 * n_edges) - 1 + 5      # both directions, "a b" plus separator each


def tokenize(example, rng, perm, version=VERSION):
    """perm[cell] = symbol token. For v<=3 perm is the identity.
    v<=4: list of token ids. v5: list of pairs (token, second cell or -1)."""
    targets = [perm[example["target"]], perm[example["neg_target"]]]
    rng.shuffle(targets)
    question = [TOK["[Q]"], targets[0], targets[1], TOK["[R]"], perm[example["root"]]]

    if version >= 5:
        # Every undirected edge exactly once (the generator stores both directions, shuffled)
        seen, edges = set(), []
        for a, b in example["edges"]:
            key = (min(a, b), max(a, b))
            if key not in seen:
                seen.add(key)
                edges.append([perm[a], perm[b]] if rng.random() < 0.5 else [perm[b], perm[a]])
        return [[TOK["<bos>"], -1]] + edges + [[t, -1] for t in question]

    ids = [TOK["<bos>"]]
    for i, (a, b) in enumerate(example["edges"]):
        if i > 0:
            ids.append(TOK["|"])
        ids += [perm[a], perm[b]]
    return ids + question


PARALLEL_FROM = 200_000   # larger sets are generated in parallel blocks (smaller ones stay bit-identical)
BLOCK_SIZE = 50_000


def _generate_block(args):
    n, count, d_min, d_max, seed, version = args
    return generate(n, count, d_min, d_max, seed, version)[0]


def generate(n, count, d_min, d_max, seed, version=VERSION):
    if count > PARALLEL_FROM:
        # Block i gets seed * 1_000_003 + i -> reproducible, independent of the number of cores
        from multiprocessing import Pool
        blocks = [(n, min(BLOCK_SIZE, count - s), d_min, d_max, seed * 1_000_003 + i, version)
                  for i, s in enumerate(range(0, count, BLOCK_SIZE))]
        with Pool(min(10, os.cpu_count() or 1)) as pool:
            parts = pool.map(_generate_block, blocks)
        return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}, []

    rng = random.Random(seed)
    min_fraction = 0.45 if version >= 3 else 0.3
    L = prefix_length(n, version)
    shape = (count, L, 2) if version >= 5 else (count, L)

    ids = np.zeros(shape, dtype=np.int16)
    perms = np.zeros((count, N_MAX * N_MAX), dtype=np.int16)
    target, neg, dist = (np.zeros(count, dtype=np.int64) for _ in range(3))
    examples = []

    for i in range(count):
        example = make_example(n, d_min, d_max, rng, min_fraction=min_fraction)
        perm = list(range(N_MAX * N_MAX))
        if version >= 4:
            rng.shuffle(perm)

        sequence = tokenize(example, rng, perm, version)
        assert len(sequence) == L, (len(sequence), L)

        ids[i], perms[i] = sequence, perm
        target[i], neg[i], dist[i] = perm[example["target"]], perm[example["neg_target"]], example["dist"]
        example["perm"] = perm
        examples.append(example)

    return {"ids": ids, "target": target, "neg": neg, "dist": dist, "perm": perms}, examples


def cache_name(n, count, d_min, d_max, seed, version=VERSION):
    return f"maze{n}_v{version}_d{d_min}-{d_max}_N{count}_s{seed}"


def load(n, count, d_min, d_max, seed, folder="data", version=VERSION):
    """Loads from the cache or generates. target/neg are symbol tokens. Small sets also as JSON (for analysis)."""
    os.makedirs(folder, exist_ok=True)
    name = cache_name(n, count, d_min, d_max, seed, version)
    path = os.path.join(folder, name + ".npz")

    if os.path.exists(path):
        cached = np.load(path)
        data = {k: cached[k] for k in cached.files}
        if "perm" not in data:  # old caches (v<=3): identity
            data["perm"] = np.tile(np.arange(N_MAX * N_MAX, dtype=np.int16), (len(data["dist"]), 1))
        return data

    print(f"erzeuge {name} ...", flush=True)
    data, examples = generate(n, count, d_min, d_max, seed, version)
    np.savez_compressed(path, **data)
    if count <= 5000:
        json.dump(examples, open(os.path.join(folder, name + ".json"), "w"))
    return data
