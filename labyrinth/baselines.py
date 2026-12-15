"""
Control strategies without a neural network, on the same validation data as the models (edge-list versions).

  tokens  : knows ONLY the tokens of the start and the two targets, not a single edge. For every combination
            it counts in the training data which target was reachable more often (Bayes-optimal estimate).
            Measures how much the names alone reveal (v3: cell number = position -> geometry leak; v4 should be 50 %).
  k-hop   : looks up paths up to length 2k exactly, otherwise guesses (what a shallow model with few steps achieves).

Usage:  python baselines.py --version 4
"""
import argparse
import collections

import numpy as np

from daten import load


def token_column(ids):
    return ids[..., 0] if ids.ndim == 3 else ids     # v5: column 0 = token


def token_baseline(train, val):
    """Per (start, smaller target, larger target): which of the two was reachable more often in training?"""
    counts = collections.defaultdict(lambda: [0, 0])
    train_ids, val_ids = token_column(train["ids"]), token_column(val["ids"])

    # The question is at the end of the prefix: ... [Q] target1 target2 [R] start
    starts, first, second = train_ids[:, -1], train_ids[:, -4], train_ids[:, -3]
    for s, a, b, target in zip(starts, first, second, train["target"]):
        low, high = min(a, b), max(a, b)
        counts[(s, low, high)][int(target == low)] += 1

    starts, first, second = val_ids[:, -1], val_ids[:, -4], val_ids[:, -3]
    results = []
    for s, a, b, target in zip(starts, first, second, val["target"]):
        low, high = min(a, b), max(a, b)
        c = counts.get((s, low, high))
        if c is None or c[0] == c[1]:
            results.append(0.5)
        else:
            results.append(float((c[1] > c[0]) == (target == low)))
    return np.array(results)


def by_distance(results, dist):
    return " ".join(f"d{d}:{results[dist == d].mean():.2f}" for d in np.unique(dist))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", type=int, default=5)
    args = parser.parse_args()
    version = args.version

    for n, d_train, d_test, n_train in [(4, 6, 6, 100000), (6, 8, 10, 200000)]:
        train = load(n, n_train, 1, d_train, 0, version=version)
        val = load(n, 2000, 1, d_test, 123456, version=version)
        print(f"\n== {n}x{n}, Daten v{version}")

        results = token_baseline(train, val)
        print(f"nur Tokens (keine Kanten): {results.mean():.3f} | {by_distance(results, val['dist'])}")

        for k in [1, 2, 3]:
            results = np.where(val["dist"] <= 2 * k, 1.0, 0.5)
            print(f"Wege bis {2 * k} exakt, sonst raten: {results.mean():.3f} | {by_distance(results, val['dist'])}")


if __name__ == "__main__":
    main()
