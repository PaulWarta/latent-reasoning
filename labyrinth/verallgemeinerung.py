"""
Generalization test (v6): how does a model do on harder mazes than in training?
  A: larger mazes (e.g. 10x10, 12x12 in a 12x12 grid; training only 8x8)        --labyrinthe 8 10 12
  B: larger reachable sets (training only <= 25 cells, test all sizes 3..61)    groups by set size
Per test set:
  - self-halting (if ponder): halt at the median of the halting distribution, thoughts by set size
  - fixed number of thoughts k (readout at position k): accuracy overall and by distance
Output: table + verallgemeinerung.csv in the run folder.

  python verallgemeinerung.py laeufe/v6/ga_p16b_coconut_v6/letzter.pt --labyrinthe 8 10 12
  python verallgemeinerung.py laeufe/v6/vb_p16b_coconut_v6/letzter.pt
"""
import argparse
import csv
import os

import numpy as np
import torch

from modell_raster import load_grid_model
from raster import load
from train import get_device
from train_raster import halting_distribution, to_torch

DIST_GROUPS = [(1, 1), (2, 2), (3, 4), (5, 8), (9, 16), (17, 32), (33, 64), (65, 200)]
SET_SIZE_GROUPS = [(1, 10), (11, 25), (26, 45), (46, 64), (65, 100), (101, 144)]


def balanced_accuracy(correct, reachable):
    return 0.5 * (correct[reachable].float().mean() + correct[~reachable].float().mean()).item()


def metrics_by_distance(logits, dist):
    """logits: (N, R), dist: (N, R) BFS distance (-1 = unreachable). Groups with < 20 cells are left out."""
    reachable = dist >= 0
    correct = (logits > 0) == reachable
    result = {"bal": balanced_accuracy(correct, reachable),
              "exakt": correct.all(1).float().mean().item()}
    for a, b in DIST_GROUPS:
        in_group = (dist >= a) & (dist <= b)
        if in_group.sum() >= 20:
            result[f"e{a}" if a == b else f"e{a}-{b}"] = correct[in_group].float().mean().item()
    return result


@torch.no_grad()
def predict_all(model, data, n, C, mode, ponder, device, batch_size=250):
    """Logits at all positions (N, C+1, R) and, for ponder models, the halting distribution (N, C+1)."""
    all_logits, all_p = [], []
    for s in range(0, len(data["start"]), batch_size):
        walls, start, _ = to_torch(data, device, slice(s, s + batch_size))
        logits, _ = model(walls, start, n, mode, C)
        all_logits.append(logits.float().cpu())
        if ponder:
            all_p.append(halting_distribution(model.halt(model.last_outputs)).cpu())
    return torch.cat(all_logits), (torch.cat(all_p) if ponder else None)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("ckpt")
    parser.add_argument("--labyrinthe", dest="maze_sizes", type=int, nargs="*",
                        help="Labyrinthgrößen (Standard: wie im Training)")
    parser.add_argument("--anzahl", dest="count", type=int, default=2000)
    parser.add_argument("--k", type=int, nargs="*", default=[0, 2, 4, 8, 16], help="feste Gedankenzahlen")
    args = parser.parse_args()

    device = get_device()
    model, ckpt, cfg = load_grid_model(args.ckpt)
    n, mode, ponder = cfg["n"], cfg["modus"], cfg.get("ponder", False)
    C = 0 if mode == "ohne" else int(ckpt.get("gedanken", 0))
    model.clock.fill_(bool(cfg.get("uhr", True)))
    model.to(device).eval()

    rows = []
    for maze_n in args.maze_sizes or [cfg.get("labyrinth_n", n)]:
        data = load(maze_n, args.count, 1, 3, seed=424242, variable=True, frame=n)   # own test seed
        dist = torch.from_numpy(data["cell_dist"].astype(np.int64))
        set_size = (dist >= 0).sum(1)
        logits, p_halt = predict_all(model, data, n, C, mode, ponder, device)

        print(f"\n=== {os.path.dirname(args.ckpt)} | Labyrinth {maze_n}x{maze_n} im {n}x{n}-Raster | "
              f"{len(dist)} Labyrinthe, erreichbar {set_size.min()}-{set_size.max()} (Median {set_size.median()}), "
              f"Entfernung bis {dist.max()}")

        # Variants: (name, logits (N, R), halting position or None)
        variants = []
        if ponder:
            halt_at = (p_halt.cumsum(1) >= 0.5).float().argmax(1)
            variants.append(("Selbststopp", logits[torch.arange(len(logits)), halt_at], halt_at))
        for k in args.k:
            if k <= C:
                variants.append((f"fest {k}", logits[:, k], None))

        for name, variant_logits, halt_at in variants:
            row = {"labyrinth": maze_n, "variante": name, **metrics_by_distance(variant_logits, dist)}

            for size_a, size_b in SET_SIZE_GROUPS:
                selected = (set_size >= size_a) & (set_size <= size_b)
                if selected.sum() >= 20:
                    correct = (variant_logits[selected] > 0) == (dist[selected] >= 0)
                    row[f"bal_m{size_a}-{size_b}"] = balanced_accuracy(correct, dist[selected] >= 0)
                    if halt_at is not None:
                        row[f"gedanken_m{size_a}-{size_b}"] = halt_at[selected].float().mean().item()
            if halt_at is not None:
                row["gedanken"] = halt_at.float().mean().item()

            rows.append(row)
            print(f"{name:12s} " + " ".join(f"{k}:{v:.2f}" for k, v in row.items()
                                             if k not in ("labyrinth", "variante")))

    path = os.path.join(os.path.dirname(args.ckpt), "verallgemeinerung.csv")
    columns = sorted({k for row in rows for k in row}, key=lambda k: (k not in ("labyrinth", "variante"), k))
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f"-> {path}")


if __name__ == "__main__":
    main()
