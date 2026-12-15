"""
v6 controls: is there a shortcut that answers "reachable?" without searching?

1. Overlap train/val (identical mazes with the same start?)
2. Geometry rule: per (|d_row|, |d_col|) to S the most frequent answer in training (best possible rule
   that knows only the position, not the walls)
3. Local wall rule: per (position, own wall bits) the most frequent answer (position + local look of the cell)
4. Exact search over k steps: cells with distance <= k correctly "reachable", all others "unreachable"
   (= what a model achieves that computes exactly k BFS layers and knows nothing else)
5. Z/X with geometry only: by construction Z and X lie at the same offset to S -> should be 0.50

  python kontrollen_raster.py
"""
import numpy as np

from raster import load
from train_raster import DIST_GROUPS


def evaluate(prediction, dist):
    reachable = dist >= 0
    correct = prediction == reachable
    result = {"bal": 0.5 * (correct[reachable].mean() + correct[~reachable].mean())}
    for a, b in DIST_GROUPS:
        in_group = (dist >= a) & (dist <= b)
        result[f"e{a}" if a == b else f"e{a}-{b}"] = correct[in_group].mean()
    result["un"] = correct[~reachable].mean()
    return result


def show(name, result):
    print(f"{name:<38}" + " ".join(f"{k}:{v:.2f}" for k, v in result.items()))


def lookup_table(keys, labels, n_keys):
    """P(reachable) per key, estimated by counting."""
    return np.bincount(keys.ravel(), labels.ravel(), n_keys) / np.maximum(np.bincount(keys.ravel(), None, n_keys), 1)


def main():
    n = 8
    train = load(n, 2000000, 1, 10, seed=0)
    val = load(n, 2000, 1, 10, seed=123456)

    # 1. Overlap
    def maze_key(data, i):
        return data["walls"][i].tobytes() + bytes([data["start"][i]])

    val_keys = {maze_key(val, i) for i in range(len(val["start"]))}
    overlap = set()
    for i in range(len(train["start"])):
        key = maze_key(train, i)
        if key in val_keys:
            overlap.add(key)
    print(f"1. Val-Labyrinthe, die (mit gleichem Start) auch im Training vorkommen: {len(overlap)} von {len(val_keys)}")

    rows, cols = np.divmod(np.arange(n * n), n)

    def offset_to_start(data):
        start_row, start_col = np.divmod(data["start"].astype(np.int64), n)
        return np.abs(rows[None] - start_row[:, None]) * n + np.abs(cols[None] - start_col[:, None])   # (N, 64), 0..63

    # 2. Geometry rule (learned on 200k training mazes)
    subset = {k: v[:200000] for k, v in train.items()}
    offset_train, offset_val = offset_to_start(subset), offset_to_start(val)
    y_train = subset["cell_dist"] >= 0
    p = lookup_table(offset_train, y_train, 64)
    show("2. nur Lage zu S", evaluate(p[offset_val] > 0.5, val["cell_dist"]))

    # 3. Position + own wall bits
    key_train = offset_train * 16 + subset["walls"].astype(np.int64)
    key_val = offset_val * 16 + val["walls"].astype(np.int64)
    p = lookup_table(key_train, y_train, 1024)
    show("3. Lage + eigene Wände", evaluate(p[key_val] > 0.5, val["cell_dist"]))

    # 4. Exact search over k steps
    for k in [2, 4, 8, 12, 16]:
        dist = val["cell_dist"]
        show(f"4. exakte BFS bis {k}, sonst 'nein'", evaluate((dist >= 0) & (dist <= k), dist))

    # 2b. Strongest pure position rule: table (absolute start position, absolute cell position) -> P(reachable)
    abs_train = subset["start"].astype(np.int64)[:, None] * 64 + np.arange(64)[None]
    abs_val = val["start"].astype(np.int64)[:, None] * 64 + np.arange(64)[None]
    p_abs = lookup_table(abs_train, y_train, 4096)
    show("2b. Tabelle Start x Feld (absolut)", evaluate(p_abs[abs_val] > 0.5, val["cell_dist"]))

    # 5. Z/X with geometry only
    i = np.arange(2000)
    start_row, start_col = np.divmod(val["start"].astype(np.int64), n)

    def offset_pair(key):
        cell_row, cell_col = np.divmod(val[key].astype(np.int64), n)
        return np.sort(np.stack([np.abs(cell_row - start_row), np.abs(cell_col - start_col)], 1), 1)

    same_offset = (offset_pair("target") == offset_pair("decoy")).all(1).mean()
    print(f"5. Z und X mit gleichem Abstandspaar zu S: {same_offset:.3f}")
    score_z, score_x = p_abs[abs_val[i, val["target"]]], p_abs[abs_val[i, val["decoy"]]]
    zx = np.where(score_z == score_x, 0.5, (score_z > score_x).astype(float)).mean()
    print(f"   Z/X mit Tabelle Start x Feld (wählt das Feld mit höherem P(erreichbar)): {zx:.3f}")


if __name__ == "__main__":
    main()
